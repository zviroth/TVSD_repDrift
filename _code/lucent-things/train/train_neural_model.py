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



#import local functions
from grid_search import obtain_parameters
from output_inv import run_validation_step


def load_data(data_filename):
    f = open(data_filename,"rb")
    cc = pickle.load(f)

    train_data = cc['train_data']
    val_data = cc['val_data']
    img_data = cc['img_data']
    val_img_data = cc['val_img_data']

    n_neurons = train_data.shape[1]

    return train_data, val_data, img_data, val_img_data, n_neurons



parser = argparse.ArgumentParser(description="Simple argparse example")

# positional argument (required by position)
parser.add_argument("--data_path", type=str, required=True, help="all data")
parser.add_argument("--grid_parameters", type=str, required=False, help="results from Grid search")
parser.add_argument("--snapshot", type=str, required=False, help="snapshots")
parser.add_argument("--loss_save_path", type=str, required=True, help="path to save loss figure")
parser.add_argument("--layer_filename", type=str, required=True)
parser.add_argument("--layers", type=str, required=True, help="layers's name lists")
parser.add_argument("--output_path", type=str, required=True)
parser.add_argument("--config", type=str, required=True)
parser.add_argument("--train", action="store_true", help="enable training")
parser.add_argument("--grid_search", action="store_true")
parser.add_argument("--grid_debug", action="store_true")

args = parser.parse_args()

#get layers' names
with open(args.layers, "r", encoding="utf-8") as f:
    all_layers = [line.strip() for line in f if line.strip()]

#extract each layer name from InceptionV1 layers' configs
layer_dict = {
    "layer3": [n for n in all_layers if n.startswith("mixed3")],
    "layer4": [n for n in all_layers if n.startswith("mixed4")],
    "layer5": [n for n in all_layers if n.startswith("mixed5")],
}

#register layers to be used
layers=layer_dict['layer3']
print("Layer3 name used: ", layer_dict['layer3'])


#load configs - hyperparameters
with open(args.config, "rb") as f:
    cfg = tomllib.load(f)
grid_save_epochs = cfg["grid_epochs"]
lr_decay_step = 3*cfg["save_epochs"]
backbone = cfg["backbone"]

# paths + filenames
current_datetime = time.strftime("%Y-%m-%d_%H_%M_%S", time.gmtime())
loss_plot_path = args.loss_save_path

# load_snapshot = True
if args.snapshot is not None:
    load_snapshot = True
else:
    load_snapshot = False

#check GPU availability
# GPU = torch.cuda.is_available()
# if GPU:
#     torch.cuda.set_device(0)
#check MPS availability here
if torch.backends.mps.is_available():
    device = torch.device("mps")
    GPU = True

# snapshot_pattern = gen_path + monkey_name + '/snapshots/neural_model_{backbone}_{layer}.pt'
# load data
train_data, val_data, img_data, val_img_data, n_neurons = load_data(args.data_path)

# Grid search
(
    learning_rate,
    smooth_weight,
    sparse_weight,
    weight_decay,
    layer,
    train_single_layer,
    val_corrs,
    params
) = obtain_parameters(
        layers=layers,
        learning_rates=cfg["learning_rates"],
        smooth_weights=cfg["smooth_weights"],
        sparse_weights=cfg["sparse_weights"],
        weight_decays=cfg["weight_decays"],
        seed=cfg["seed"],
        inceptionv1=inceptionv1,
        Model=Model,
        n_neurons=n_neurons,
        GPU=GPU,
        lr_decay_step=lr_decay_step,
        lr_decay_gamma=cfg["lr_decay_gamma"],
        batch_size=cfg["batch_size"],
        train_data=train_data,
        img_data=img_data,
        grid_epochs=cfg["grid_epochs"],
        grid_save_epochs=grid_save_epochs,
        smoothing_laplacian_loss=smoothing_laplacian_loss,
        time=time,
        layer=layers,
        grid_filename=args.grid_parameters,
        grid_search=args.grid_search,
        debug=args.grid_debug,
)
    

#set variables for model training
set_seed(cfg["seed"])

exit()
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
cum_time = 0.0 #time for iteration
cum_time_data = 0.0 #time to take loading data
cum_loss = 0.0 #total loss amounts

if GPU:
    val_neural_data = torch.tensor(val_data).cuda()
else:
    val_neural_data = torch.tensor(val_data)

#training
if args.train: # model, wrapped in DataParallel and moved to GPU
    pretrained_model = inceptionv1(pretrained=True) #load pretrained model
    if GPU:
        net = Model(pretrained_model,layer,n_neurons,torch.device("cuda:0" if GPU else "cpu"))
        if load_snapshot:
            net.load_state_dict(torch.load(
                args.snapshot,
                map_location=lambda storage, loc: storage
            ))
            print('Loaded snap ' + args.snapshot)
        else:
            net.initialize()
            print('Initialized using Xavier')
        net = torch.nn.DataParallel(net)
        net = net.cuda()
        print("Training on {} GPU's".format(torch.cuda.device_count()))
    else:
        net = Model(pretrained_model,layer,n_neurons,torch.device("cuda:0" if GPU else "cpu"))
        if load_snapshot:
            net.load_state_dict(torch.load(
                args.snapshot,
                map_location=lambda storage, loc: storage
            ))
            print('Loaded snap ' + args.snapshot)
        else:
            net.initialize()
            print('Initialized using Xavier')
        net = torch.nn.DataParallel(net)
        print("Training on CPU")

    # optimizer and lr scheduler
    optimizer = torch.optim.Adam(
        [net.module.w_s,net.module.w_f],
        lr=learning_rate,
        weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=lr_decay_step,
        gamma=cfg["lr_decay_gamma"])

    optimizer.step()
    for epoch in range(cfg["nb_epochs"]):

        # ------ Data preprocess ------ #

        #1. adjust learning rate based on epoch
        scheduler.step()

        #2. get the inputs & wrap them in tensor
        batch_idx = np.random.choice(np.linspace(0,train_data.shape[0]-1,train_data.shape[0]), 
                                     size=cfg["batch_size"],replace=False).astype('int')
        #3. transfer data on the device
        if GPU:
            neural_batch = torch.tensor(train_data[batch_idx,:]).cuda()
            img_batch = img_data[batch_idx,:].cuda()
        else:
            neural_batch = torch.tensor(train_data[batch_idx,:])
            img_batch = img_data[batch_idx,:]

        # ------ Start: forward + backward + optimize ------ #
        
        tic = time.time()

        #1. Reset gradient from previous step
        optimizer.zero_grad()
        #2. Map input batch to training dataset
        outputs = net(img_batch).squeeze()
        #3. Calculate current loss
        loss = criterion(outputs, neural_batch.float()) + smoothing_laplacian_loss(net.module.w_s, 
                                                                          torch.device("cuda:0" if GPU else "cpu"), 
                                                                          weight=smooth_weight) \
                                                        + sparse_weight * torch.norm(net.module.w_f,1)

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
            corrs, cum_time, cum_loss = run_validation_step(
                epoch = epoch,
                cfg = cfg,
                net = net,
                val_img_data = val_img_data,
                val_neural_data = val_neural_data,
                val_data = val_data,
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
    f = open(args.layer_filename,"wb")
    pickle.dump(output,f)
    f.close()

    # save the weights, we're done!
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    torch.save(net.module.state_dict(), args.output_path)
