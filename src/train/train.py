

### Model training and testing
import os
import pickle
import sys
import time
import matplotlib
import matplotlib.pyplot as plt
import h5py
import numpy as np
import argparse
import torch
from torchvision import datasets, transforms
import torchvision.models as models 
from torch import sigmoid

from lucent.util import set_seed
from lucent.modelzoo import inceptionv1, util
from helper import smoothing_laplacian_loss, sparsity_loss
from neural_model import Model

import sys
import tomllib
import time

import logging
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

#import local functions
from obtain_parameters import obtain_parameters
from output_inv import run_validation_step



def train_model(args, cfg, train_data, train_img, val_data, val_img, learning_rate, smooth_weight, sparse_weight, weight_decay,layer, n_neurons, lr_decay_step, device=None, load_snapshot=False, train_array_id=None):
    # define loss function
    criterion = torch.nn.MSELoss()

    # define plot for loss
    fig = plt.figure()
    axis = fig.add_subplot(111)
    axis.set_xlabel('epoch')
    axis.set_ylabel('loss')
    axis.set_yscale('log')
    plt_line, = axis.plot([], [])

    #define investigation variables
    cum_time = 0.0 #time for iterationgrid_epochs
    cum_loss = 0.0 #total loss amounts

    pretrained_model = inceptionv1(pretrained=True).to(device) #load pretrained model
    net = Model(pretrained_model,layer,n_neurons,device) #best layer from grid search is used to train mapping functions
    
    if load_snapshot:
        net.load_state_dict(torch.load(
            args.snapshot,
            map_location=lambda storage, loc: storage
        ))
        print('Loaded snap ' + args.snapshot)
    else:
        net.initialize()
        net = net.to(device)
        print('Initialized using Xavier')

    if device.type == "cuda": #only for cuda?
        net = torch.nn.DataParallel(net)

    net = net.to(device)
    model_core = net.module if hasattr(net, "module") else net
    print(f"Training on {device}")

    # optimizer and lr scheduler
    if device.type == "cuda":
        optimizer = torch.optim.Adam(
            [model_core.w_s,model_core.w_f],
            lr=learning_rate,
            weight_decay=weight_decay)
    elif device.type == "mps":
        model_core = net.module if hasattr(net, "module") else net
        optimizer = torch.optim.Adam(
            [model_core.w_s, model_core.w_f],
            lr=learning_rate,
            weight_decay=weight_decay
        )
    else:  # CPU
        print("Using CPU for optimization, exit program.")
        exit()

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=lr_decay_step,
        gamma=cfg["lr_decay_gamma"])

    optimizer.step()
    for epoch in range(cfg["nb_epochs"]):
        print("epochs: ", epoch, cfg["nb_epochs"])
        # ------ Data preprocess ------ #

        #1. adjust learning rate based on epoch
        scheduler.step()

        #2. get the inputs & wrap them in tensor
        batch_idx = np.random.choice(np.linspace(0,train_data.shape[0]-1,train_data.shape[0]), 
                                        size=cfg["batch_size"],replace=False).astype('int')
        #3. transfer data on the device
        neural_batch = torch.tensor(train_data[batch_idx,:]).to(device)
        img_batch = train_img[batch_idx,:].to(device)
        print("img_batch, neural_batch: ", img_batch.shape, neural_batch.shape)

        # ------ Start: forward + backward + optimize ------ #
        tic = time.time()

        #1. Reset gradient from previous step
        optimizer.zero_grad()
        #2. Map input batch to training dataset
        outputs = net(img_batch).squeeze()
        #3. Calculate current loss
        loss = criterion(outputs, neural_batch.float()) \
            + smoothing_laplacian_loss(model_core.w_s, device=device, weight=smooth_weight) \
            + sparse_weight * torch.norm(model_core.w_f,1)

        #4. Calculate gradients for Ws and Wf
        loss.backward()
        #5. Update Ws and Wf based on calculated gradients
        optimizer.step()

        #6. accumulate values
        toc = time.time()
        cum_time += toc - tic
        cum_loss += loss.data.cpu()

        #7. output & test
        if epoch % cfg["save_epochs"] == cfg["save_epochs"] - 1:
            print("Running validation step...", epoch, cfg["save_epochs"]-1)
            if not torch.is_tensor(val_data):
                val_data = torch.tensor(val_data)
            val_data = val_data.to(device=device, dtype=torch.float32)
            val_img = val_img.to(device=device, dtype=torch.float32)
            corrs, cum_time, cum_loss = run_validation_step(
                epoch = epoch,
                cfg = cfg,
                net = net,
                val_img_data = val_img, #fixed 40 samples from train_test_data now
                val_neural_data = val_data, #fixed 40 samples from train_test_data now
                criterion = criterion,
                cum_time = cum_time,
                cum_loss = cum_loss,
                plt_line = plt_line,
                axis = axis,
                fig = fig,
                loss_plot_path = args.loss_save_path
            )

    # save final val corr
    output = {'val_corrs':corrs}
    f = open(args.score_path,"wb")
    pickle.dump(output,f)
    f.close()

    # save the weights, we're done!
    if train_array_id is None:
        train_array_id = "all"
    output_path = args.output_path + f"{args.monkey_ID}_{train_array_id}_{args.ROI}_{layer}.pt" #add layer name to file!
    print(f"saving final model to {output_path}")

    if device.type == "cuda":
        torch.save(net.module.state_dict(), output_path)
    elif device.type == "mps":
        torch.save(model_core.state_dict(), output_path)
    else:
        print("training on CPU is not supported.")
