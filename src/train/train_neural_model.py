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


def to_float32(x):
        if isinstance(x, np.ndarray):
            return x.astype("float32")
        elif torch.is_tensor(x):
            return x.to(torch.float32)
        else:
            raise ValueError("Input must be a numpy array or a torch tensor.")

def load_data(data_filename, device, monkey_ID, ROI, threshold):
    f = open(data_filename,"rb")
    cc = pickle.load(f)

    #load data
    train_data = to_float32(cc['train_mua'])
    train_img = to_float32(cc['train_img'])

    if cc['train_test_mua'] is not None:
        train_test_data = to_float32(cc['train_test_mua'])
        train_test_img = to_float32(cc['train_test_img'])
    else:
        train_test_data = None
        train_test_img = None

    #retrieve neurons passing given thresholds
    if threshold is not None:
        from dataset.check_signal import get_good_neurons
        train_data, channel_mask = get_good_neurons(train_data, monkey_ID=monkey_ID, ROI=ROI, reliab_threshold=threshold)
        if cc['train_test_mua'] is not None:
            train_test_data, channel_mask = get_good_neurons(train_test_data, monkey_ID=monkey_ID, ROI=ROI, reliab_threshold=threshold)

    n_neurons = train_data.shape[1]

    return train_data, train_test_data, train_img, train_test_img, n_neurons



parser = argparse.ArgumentParser(description="Simple argparse example")

# positional argument (required by position)
parser.add_argument("--ROI", type=str, required=True)
parser.add_argument("--monkey_ID", type=str, required=True)
parser.add_argument("--data_path", type=str, required=True, help="all data")
parser.add_argument("--grid_output", type=str, required=False, help="output path for Grid search")
parser.add_argument("--grid_save_epochs", type=int, required=True, help="grid_save_epochs")
parser.add_argument("--snapshot", type=str, required=False, help="snapshots")
parser.add_argument("--loss_save_path", type=str, required=True, help="path to save loss figure")
parser.add_argument("--score_path", type=str, required=True) #what is this for?
parser.add_argument("--layers_list", type=str, required=True, help="layers's name lists")
parser.add_argument("--output_path", type=str, required=True)
parser.add_argument("--config", type=str, required=True)
parser.add_argument("--layer", type=str, required=True)
parser.add_argument("--train", action="store_true", help="enable training")
parser.add_argument("--use_grid_search", action="store_true")
parser.add_argument("--debug", action="store_true")
parser.add_argument("--use_Optuna", action="store_true")
parser.add_argument("--use_CV", action="store_true")
parser.add_argument("--fixed_layer", type=str, required=False)


args = parser.parse_args()
#get layers' names
if args.fixed_layer is None:
    with open(args.layers_list, "r", encoding="utf-8") as f:
        all_layers = [line.strip() for line in f if line.strip()]

    #extract each layer name from InceptionV1 layers' configs
    layer_dict = {
        "layer3": [n for n in all_layers if n.startswith("mixed3")],
        "layer4": [n for n in all_layers if n.startswith("mixed4")],
        "layer5": [n for n in all_layers if n.startswith("mixed5")],
        "ALL": all_layers
    }

    #register layers to be used
    layers=layer_dict[args.layer]
    print(f"{args.layer} name used: ", layer_dict[args.layer])

#load configs - hyperparameters
with open(args.config, "rb") as f:
    cfg = tomllib.load(f)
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

#check machine availability

if torch.cuda.is_available():
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print(f"Using device: {device}")

# snapshot_pattern = gen_path + monkey_name + '/snapshots/neural_model_{backbone}_{layer}.pt'
# load data
# reliab_threshold = 0.3
reliab_threshold = None
train_data, train_test_data, train_img, train_test_img, n_neurons = load_data(args.data_path, device, args.monkey_ID, args.ROI, reliab_threshold)

if args.fixed_layer is None:
    from check_layers import filter_4d_layers
    model = inceptionv1(pretrained=True)
    layers_4d, rejected = filter_4d_layers(model, layers, train_img[0], device=device)
    print("rejected layers:", rejected)

    layers = layers_4d
else:
    layers = None

# Grid search
(
    learning_rate,
    smooth_weight,
    sparse_weight,
    weight_decay,
    layer,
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
        device=device,
        lr_decay_step=lr_decay_step,
        lr_decay_gamma=cfg["lr_decay_gamma"],
        batch_size=cfg["batch_size"],
        train_data=train_data,
        img_data=train_img,
        grid_epochs=cfg["grid_epochs"], #2, in the config
        grid_save_epochs=args.grid_save_epochs,
        smoothing_laplacian_loss=smoothing_laplacian_loss,
        time=time,
        grid_filename=args.grid_output,
        use_grid_search=args.use_grid_search,
        use_Optuna=args.use_Optuna,
        use_CV=args.use_CV,
        debug=args.debug,
        fixed_layer=args.fixed_layer
)

if args.train is False:
    print("Hyper parameter searching is done. Exiting program here.")

print("selected parameters for training: ", [learning_rate, smooth_weight, sparse_weight, weight_decay,layer])
set_seed(cfg["seed"])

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
cum_time_data = 0.0 #time to take loading data
cum_loss = 0.0 #total loss amounts

val_mua = torch.tensor(train_data[:40]).to(device)
val_img = train_img[:40].to(device)
print("val_mua  and train_test_data shape: ", val_mua.shape, train_data.shape, val_img.shape) #(40, 332) (4450, 332) torch.Size([40, 3, 224, 224])

#training
if args.train: # model, wrapped in DataParallel and moved to 'device'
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
        if device.type == "cuda":
            loss = criterion(outputs, neural_batch.float()) \
                + smoothing_laplacian_loss(model_core.w_s, device=device, weight=smooth_weight) \
                + sparse_weight * torch.norm(model_core.w_f,1)
        elif device.type == "mps":
            loss = criterion(outputs, neural_batch.float()) \
                + smoothing_laplacian_loss(model_core.w_s, device=device, weight=smooth_weight) \
                + sparse_weight * torch.norm(model_core.w_f, 1)
        else:
            print("Using CPU for loss calculation, exit program.")
            exit()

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
            corrs, cum_time, cum_loss = run_validation_step(
                epoch = epoch,
                cfg = cfg,
                net = net,
                val_img_data = val_img, #fixed 40 samples from train_test_data now
                val_neural_data = val_mua, #fixed 40 samples from train_test_data now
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
    output_path = args.output_path + f"{args.monkey_ID}_{args.ROI}_{layer}.pt" #add layer name to file!
    print(f"saving final model to {output_path}")

    if device.type == "cuda":
        torch.save(net.module.state_dict(), output_path)
    elif device.type == "mps":
        torch.save(model_core.state_dict(), output_path)
    else:
        print("training on CPU is not supported.")
