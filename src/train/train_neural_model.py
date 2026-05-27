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




def define_layer(args, example_img, device):
    
    #Option1: freedom layer searching
    if args.layer_block is not None:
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
        layers=layer_dict[args.layer_block]

        #check layers' compatibility
        from utils.check_layers import filter_4d_layers
        model = inceptionv1(pretrained=True)
        layers_4d, rejected = filter_4d_layers(model, layers, example_img, device=device)
        layers = layers_4d
        
        logger.info(f"rejected layers: {rejected}")
        logger.info(f"{args.layer_block} name used: {layer_dict[args.layer_block]}")
        
    #Option2: Using manually defined layer list
    elif args.fixed_layer == "ALL": #to use pre-defined layers list
        layers = ['conv2d1', 'conv2d2', 'mixed3a', 'mixed3b', 'mixed4a', 'mixed4b', 'mixed4c', 'mixed4d', 'mixed4e', 'mixed5a', 'mixed5b']
        #'conv2d1', 'conv2d2', 'mixed3a', 'mixed3b', 'mixed4a', 'mixed4b', 'mixed4c', 'mixed4d', 'mixed4e', 'mixed5a', 'mixed5b'
    #Option3: Using fixed layer -> layers will not be used, so set as None for later conditions
    else:
        layers = None

    return layers


def to_float32(x):
        if isinstance(x, np.ndarray):
            return x.astype("float32")
        elif torch.is_tensor(x):
            return x.to(torch.float32)
        else:
            raise ValueError("Input must be a numpy array or a torch tensor.")

def load_data(data_filename, device, monkey_ID, ROI, threshold, base_path):

    base_dir = os.path.dirname(data_filename)
    roi_list = [ROI]

    all_train_mua = []
    all_masks = []
    train_img = None

    for r in roi_list:
        # Construct path for the specific ROI
        current_path = os.path.join(base_dir, f"data_{monkey_ID}_{r}.pkl")

        logger.info(f"Loading data for Monkey {monkey_ID}, ROI {r} from {current_path}")

        with open(current_path, "rb") as f:
            cc = pickle.load(f)

        # 1. Handle Neural Data (Concatenate across ROIs)
        all_train_mua.append(to_float32(cc['train_mua']))

        # 2. Handle Image Data (Only keep the first one, as they are identical)
        if train_img is None:
            train_img = to_float32(cc['train_img'])

        # 3. Handle Reliability Masks
        if threshold is not None:
            from dataset.check_signal import get_good_neurons
            # Ensure pathing matches your environment (using the hardcoded drive paths from your snippet)
            data_path_mat = f"{base_path}/TVSD/monkey{monkey_ID}/THINGS_normMUA_{monkey_ID}.mat"
            toml_path = f"{base_path}/MUA_analysis/src/train/config/config.toml"
            
            _, channel_mask = get_good_neurons(
                monkey_ID=monkey_ID, 
                ROI=r, 
                reliab_threshold=threshold, 
                data_path=data_path_mat, 
                toml_path=toml_path
            )
            print("[Debug] - channel_mask shape: ", channel_mask.shape, np.sum(channel_mask))
            #(320,) 157
            all_masks.append(channel_mask)

    # Final Concatenation
    train_data = np.concatenate(all_train_mua, axis=1)
    
    n_neurons = train_data.shape[1]
    
    # Concatenate masks if they exist
    combined_mask = np.concatenate(all_masks) if all_masks else None

    logger.info(f"Loaded ROI: {ROI}. Total neurons: {n_neurons} or {np.sum(combined_mask)}")
    #in local run: 320 or 157
    #in google colab: 320 or 221
    
    return train_data, train_img, n_neurons, combined_mask



parser = argparse.ArgumentParser(description="Simple argparse example")

# positional argument (required by position)
parser.add_argument("--ROI", type=str, required=True)
parser.add_argument("--monkey_ID", type=str, required=True)
parser.add_argument("--data_path", type=str, required=True, help="all data")
parser.add_argument("--grid_output", type=str, required=False, help="output path for Grid search")
parser.add_argument("--snapshot", type=str, required=False, help="snapshots")
parser.add_argument("--loss_save_path", type=str, required=True, help="path to save loss figure")
parser.add_argument("--score_path", type=str, required=True) #what is this for?
parser.add_argument("--layers_list", type=str, required=True, help="layers's name lists")
parser.add_argument("--output_path", type=str, required=True)
parser.add_argument("--config", type=str, required=True)
parser.add_argument("--layer_block", type=str, required=False)
parser.add_argument("--train", action="store_true", help="enable training")
parser.add_argument("--use_grid_search", action="store_true")
parser.add_argument("--debug", action="store_true")
parser.add_argument("--use_Optuna", action="store_true")
parser.add_argument("--use_CV", action="store_true")
parser.add_argument("--fixed_layer", type=str, required=False)
parser.add_argument("--reliab_threshold", type=float, default=None)
parser.add_argument("--train_per_array", action="store_true")
parser.add_argument("--train_on_good_neurons", action="store_true")
parser.add_argument("--manual_parameter_json", type=str)
parser.add_argument("--optuna_storage", type=str, required=False, default=None,
                    help="Optuna storage URI or local .db path for resuming studies")

args = parser.parse_args()

#load configs - hyperparameters
with open(args.config, "rb") as f:
    cfg = tomllib.load(f)
# lr_decay_step = 3*cfg["save_epochs"]
lr_decay_step = 333  #hard code 333
backbone = cfg["backbone"]

# paths + filenames
current_datetime = time.strftime("%Y-%m-%d_%H_%M_%S", time.gmtime())
loss_plot_path = args.loss_save_path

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


# load data
base_path = "/content/drive/MyDrive/Yu_folder"
# base_path = "/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis"
#To prevent out of memory, training will be done on each ROI
train_data, train_img, n_neurons, channel_mask = load_data(args.data_path, device, args.monkey_ID, args.ROI, args.reliab_threshold, base_path=base_path)

print(f"[debug] - number of good neurons: {np.sum(channel_mask)}")

#define validation data and train data
val_img = train_img[:40]
train_img = train_img[40:]
val_data = train_data[:40]
train_data = train_data[40:]

if args.train_per_array:
    num_ch_array = 64
    num_of_arrays = train_data.shape[1] // 64
    logger.info(f"Training per array mode is enabled. Each array has {num_ch_array} channels, total {num_of_arrays} arrays")
    
    for array_idx in range(3,num_of_arrays): #run based on local array ID
        #1. define data for current electrode array
        logger.info(f"[Debug]: {array_idx}, original train data shape: {train_data.shape}, val_data shape: {val_data.shape}, {channel_mask.shape}")
        train_data_array = train_data[:, num_ch_array*array_idx : num_ch_array*(array_idx+1)]
        val_data_array = val_data[:, num_ch_array*array_idx : num_ch_array*(array_idx+1)]
        channel_mask_array = channel_mask[num_ch_array*array_idx : num_ch_array*(array_idx+1)] #for one array, id is local within the ROI
        logger.info(f"[Debug]: after ROI slicing train data shape: {train_data_array.shape}, val_data shape: {val_data.shape}, {channel_mask_array.shape}")
        
        #[Optional] use good neurons only for training
        if args.train_on_good_neurons:
            logger.info("Using good neurons only for training in each array.")
            train_data_array = train_data_array[:, channel_mask_array]
            val_data_array = val_data_array[:, channel_mask_array]
            n_neurons = train_data_array.shape[1]
        
        logger.info(f"{n_neurons} neurons: Run training for array {num_ch_array*array_idx} to {num_ch_array*(array_idx+1)}, data shape is {train_data_array.shape}, val_data_array: {val_data_array.shape}")
        logger.info(f"number of good neurons: {np.sum(channel_mask)}, {np.sum(channel_mask_array)}")

        debug = False
        if debug:
            continue

        #2. define using layers. if fix_layer mode, return None as 'layers'
        layers = define_layer(args, example_img=train_img[0], device=device)
        logger.info(f"loaded layers for array {array_idx}: {layers}")

        #3. obtain parameters from grid search
        if args.use_grid_search:
            logger.info(f"Grid Search per-array is enabled: {array_idx}")
            args.grid_output = args.grid_output.replace(".pkl", f"_array{array_idx}.pkl")
        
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
                train_data=train_data_array,
                img_data=train_img,
                grid_epochs=cfg["grid_epochs"], #2, in the config
                grid_save_epochs=cfg["grid_epochs"],
                smoothing_laplacian_loss=smoothing_laplacian_loss,
                time=time,
                grid_filename=args.grid_output,
                use_grid_search=args.use_grid_search, #False when you use already searched parameters
                use_Optuna=args.use_Optuna, #False when you use already searched parameters
                use_CV=args.use_CV,
                debug=args.debug,
                fixed_layer=args.fixed_layer,
                train_array_id = array_idx,
                # channel_mask=channel_mask_array, #to mask all_corrs
                manual_parameter_json=args.manual_parameter_json,
                optuna_storage=args.optuna_storage,
        )

        print("selected parameters for training: ", [learning_rate, smooth_weight, sparse_weight, weight_decay,layer])
        set_seed(cfg["seed"])

        #4. train model using obtained parameters
        if args.train:
            from train import train_model
            train_model(args=args, 
                        cfg=cfg, 
                        train_data=train_data_array, 
                        train_img=train_img, 
                        val_data=val_data_array, 
                        val_img=val_img, 
                        learning_rate=learning_rate, 
                        smooth_weight=smooth_weight, 
                        sparse_weight=sparse_weight, 
                        weight_decay=weight_decay, 
                        layer=layer, 
                        n_neurons=n_neurons, 
                        lr_decay_step=lr_decay_step, 
                        device=device, 
                        load_snapshot=load_snapshot,
                        train_array_id = array_idx, #local array ID
                        )
        else:
            print("Hyper parameter searching is done. Exiting program here.")

else: #train model per ROI
    print("Run training for all neurons in the ROI.")

    #[Optional] use good neurons only for training
    if args.train_on_good_neurons:
        print("Using good neurons only for training in each array.")
        train_data = train_data[:, channel_mask]
        val_data = val_data[:, channel_mask]
        n_neurons = train_data.shape[1]

    #1. define using layers. if fix_layer mode, return None as 'layers'
    layers = define_layer(args, example_img=train_img[0], device=device)

    logger.info(f"debug before training: loaded data: {train_data.shape}, {train_img.shape}, {n_neurons}")
    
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
                grid_save_epochs=cfg["grid_epochs"],
                smoothing_laplacian_loss=smoothing_laplacian_loss,
                time=time,
                grid_filename=args.grid_output,
                use_grid_search=args.use_grid_search,
                use_Optuna=args.use_Optuna,
                use_CV=args.use_CV,
                debug=args.debug,
                fixed_layer=args.fixed_layer,
                train_array_id = None,
                optuna_storage=args.optuna_storage,

        )

    logger.info(f"selected parameters for training: {[learning_rate, smooth_weight, sparse_weight, weight_decay,layer]}")
    set_seed(cfg["seed"])

    if args.train:
        from train import train_model
        train_model(args=args, 
                    cfg=cfg, 
                    train_data=train_data, 
                    train_img=train_img, 
                    val_data=val_data, 
                    val_img=val_img, 
                    learning_rate=learning_rate, 
                    smooth_weight=smooth_weight, 
                    sparse_weight=sparse_weight, 
                    weight_decay=weight_decay, 
                    layer=layer, 
                    n_neurons=n_neurons, 
                    lr_decay_step=lr_decay_step, 
                    device=device, 
                    load_snapshot=load_snapshot,
                    train_array_id=None,
                    )
    else:
        print("Hyper parameter searching is done. Exiting program here.")
