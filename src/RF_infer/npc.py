''### Functions for plotting, storing and fitting MEIs
import torch
import torchvision.models as models 
import torchvision.transforms.functional as F
import torch.nn.functional as nnf
from torchvision import datasets, transforms
import os
from lucent.optvis import render, param, transform, objectives
from lucent.modelzoo import inceptionv1, util, inceptionv1_avgPool

import numpy as np
import pickle
from scipy.io import savemat,loadmat
from pathlib import Path
from os import listdir
from os.path import isfile, join

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import shapely.affinity
import shapely.geometry
from skimage.draw import polygon
from skimage.morphology import convex_hull_image
from skimage.filters import gaussian as smoothing
from PIL import Image  

import math
from tqdm import tqdm

from .helper import gaussian, moments, fitgaussian, load, gabor_patch, occlude_pic
from .neural_model import Model


import logging
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


# def neural_model_loader(mapping_model_path, n_neurons, single_layer = None, device='mps'):
#     if os.path.isdir(mapping_model_path): #if directory is given as parameter_path, run through directory and find the each files
#         mapping_model_paths = os.path.join(mapping_model_path, [f for f in listdir(mapping_model_path) if f.endswith('.pkl')])

#         for mapping_model_path in mapping_model_paths:
#             mapping_model = torch.load(mapping_model_path,map_location=torch.device('cpu'))

    
    
    
    
#     #load models based on the variables
#     print("loading layer: ", layer, n_neurons) #mixed3b 1344
#     pretrained_model = inceptionv1(pretrained=True) #pure Inception V1 model
#     trained_model = Model(pretrained_model,layer,n_neurons,device=device).eval() #Extract certain layer from Inception V1 model

#     #load Inception V1 first and attach model_path, which is trained mapping model between image features and MUA..? I am not sure
#     trained_model.load_state_dict(torch.load(model_path,map_location=torch.device('cpu'))) #first load model on CPU, to prevent error due to loading model first on MPS
#     trained_model = trained_model.to('mps') #then make sure the model is on the MPS

#     return trained_model,n_neurons#,good_neurons

def meta_info_dict_loader(parameter_path, train_score_path, ROI=None):

    parameter_dict = {}
    if os.path.isdir(parameter_path): #if directory is given as parameter_path, run through directory and find the each files
        parameter_paths = [os.path.join(parameter_path, f) for f in listdir(parameter_path) if f.endswith('.pkl')]
        for parameter_path in parameter_paths:
            #get layer name
            layer_name = parameter_path.split('_')[-1].replace('.pkl', '')
            used_roi = parameter_path.split('_')[-2]
            if used_roi != ROI:
                # logger.info(f"[Model's ROI={used_roi}, ROI={ROI}] skipping: {layer_name} from {parameter_path}")
                continue

            logger.info(f"[Model's ROI={used_roi}, ROI={ROI}] loading meta data: {layer_name} from {parameter_path}")

            #load parameters
            f = open(parameter_path,"rb") #load pre-found grid
            cc = pickle.load(f)
            parameter_dict[layer_name] = {'val_corrs': cc['val_corrs'], 'params': cc['params']}

    else: #if single file is given as parameter_path
        logger.info('===========Parameters are loaded===========')
        layer_name = parameter_path.split('_')[-1].replace('.pkl', '')
        logger.info(f"Processing layer: {layer_name} from {parameter_path}")
        f = open(parameter_path,"rb") #load pre-found grid
        cc = pickle.load(f)
        parameter_dict[layer_name] = {'val_corrs': cc['val_corrs'], 'params': cc['params']}

    logger.info(f"Loaded layers: {list(parameter_dict.keys())}")

    return parameter_dict

def compute_val_corrs(data_path,monkey_ID,trained_model, ROI, device=None, threshold = None, mode="val_mua", array_id=None):

    #1. load preprocessed data
    f = open(data_path,"rb")
    cc = pickle.load(f)

    #2. load validation data deoending on the given mode variable
    if mode=='val_mua':
        #img
        train_img = cc['train_img']
        val_img_data = train_img[:40].to(device=device, dtype=torch.float32)  #get validation images only
        #mua
        train_data = cc['train_mua']
        val_data = train_data[:40]  #get validation MUA data only
    elif mode=='test_mua':
        #img
        # test_img = cc['test_img'][:1]
        test_img = cc['test_img']
        val_img_data = test_img.to(device=device, dtype=torch.float32)
        #mua
        val_data = cc['test_mua']  #load MUA data
        # val_data = np.mean(val_data, axis=0, keepdims=True)
        logger.info(f"Loaded test data - img shape: {val_img_data.shape}, mua shape: {val_data.shape}")
        #torch.Size([100, 3, 224, 224]), mua shape: (100, 320) -> 100 images are already averaged across 30 repetition
    else:
        logger.error(f"mode {mode} is not supported")
        exit()

    #3. infer MUA with trained model for given validation image
    with torch.no_grad():
        val_outputs = trained_model(val_img_data).squeeze()

    #4. retrieve all mean reliability and meeting electrodes mask passing given threshold
    from train.dataset.check_signal import get_good_neurons
    # base_path = "/content/drive/MyDrive/Yu_folder"
    base_path = "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis"
    mean_reliab, channel_mask = get_good_neurons(monkey_ID=monkey_ID, ROI=ROI, reliab_threshold=threshold, data_path=f"{base_path}/TVSD/monkey{monkey_ID}/THINGS_normMUA_{monkey_ID}.mat", toml_path=f"{base_path}/MUA_analysis/src/train/config/config.toml")
    logger.info(f"example data: {mean_reliab[:10]}, channel_mask: {channel_mask.shape}, threshold: {threshold}")

    #debug
    # for i in range(0,5):
    #     dummy_mask = channel_mask[64*(i):64*(i+1)]
    #     logger.info(f"array {i} - {64*(i), 64*(i+1)}: {np.sum(dummy_mask)} neurons in mask")

    #[Optional] slice the data based on given arrayID
    logger.info(f"[debug: araryID-{array_id}] - mean_reliab, channel_mask: {mean_reliab.shape, channel_mask.shape, val_img_data.shape, val_outputs.shape}")
    #((320,), (320,), torch.Size([40, 3, 224, 224]), torch.Size([40, 44]))
    if array_id is not None:
        mean_reliab = mean_reliab[64*(array_id):64*(array_id+1)]
        channel_mask = channel_mask[64*(array_id):64*(array_id+1)]
        val_data = val_data[:, 64*(array_id):64*(array_id+1)]
        logger.info(f"sliced val data: {val_data.shape, array_id}") #(40, 64)
        val_data = val_data[:,channel_mask] #remove bad electrode which did not pass reliable thresholds(=0.3)

    # val_outputs = val_outputs.unsqueeze(0)
    logger.info(f"[debug: araryID-{array_id}] - mean_reliab, channel_mask: {mean_reliab.shape, channel_mask.shape, val_img_data.shape, val_outputs.shape, val_data.shape}")
    #mean_reliab, channel_mask: ((64,), (64,), torch.Size([1, 3, 224, 224]), torch.Size([1, 44]), (1, 44))

    #5. calculate correlation between ground truth of each neuron and inferred MUA for all neurons for each give ROI data
    all_corrs = []
    goods = []
    all_neurons = []
    for n in range(val_outputs.shape[1]):
        all_neurons.append(n)
        val_corr = np.corrcoef(val_outputs[:,n].cpu().detach().numpy(),val_data[:,n])[1,0]
        all_corrs.append(val_corr)
        if val_corr > 0:
            goods.append(n)

    # print("val_corr: ", val_corr)
    # exit()

    logger.info(f"debug: {np.array(goods).shape, val_img_data.shape, val_data.shape, val_outputs.shape, mean_reliab.shape, channel_mask.shape, np.array(all_corrs).shape}")
    #IR-01array: (34,) torch.Size([40, 3, 224, 224]) (40, 64) torch.Size([40, 48]) (64,) (64,) (48,)
    #V1: debug:  (497,) torch.Size([40, 3, 224, 224]) (40, 512) torch.Size([40, 512]) (512,) (512,) (512,)
    #V4: debug:  (166,) torch.Size([40, 3, 224, 224]) (40, 192) torch.Size([40, 192]) (192,) (192,) (192,)
    #IT: debug:  (272,) torch.Size([40, 3, 224, 224]) (40, 320) torch.Size([40, 320]) (320,) (320,) (320,)

    
    return {"all_neurons": all_neurons, "all_corrs": all_corrs, "mean_reliab": mean_reliab, "channel_mask": channel_mask, "goods": goods}

def infer_RF(trained_model, n_neurons, device=None):

    all_rfs = []
    all_neurons = []
    goods = []
    bads = []

    for n in range(n_neurons):
        trained_model_rf = np.abs(np.reshape(trained_model.w_s[n].squeeze().detach().cpu().numpy(),
                          [np.sqrt(trained_model.w_s.shape[2]).astype('int'),np.sqrt(trained_model.w_s.shape[2]).astype('int')]))
        #1. save index for all neurons
        all_neurons.append(n)
        trained_model_rf_norm = (trained_model_rf+np.abs(trained_model_rf.min()))/(np.abs(trained_model_rf.max())+np.abs(trained_model_rf.min()))
        all_rfs.append(trained_model_rf_norm)

    return np.array(all_rfs)


def normalize_state_dict(ckpt: dict) -> dict:
    # checkpoint dict 形式を吸収
    if isinstance(ckpt, dict) and "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        sd = ckpt["state_dict"]
    else:
        sd = ckpt

    out = {}
    for k, v in sd.items():
        if k.startswith("module."):
            k = k[len("module."):]
        if k == "ws":  # 旧名があれば救済
            k = "w_s"
        if k == "wf":
            k = "w_f"
        out[k] = v
    return out


def good_neurons(mapping_model_path,data_path,monkey_ID, ROI, device=None, threshold = 0.3):

    results = {}
    meta_results = {}

    if os.path.isdir(mapping_model_path): #if directory is given as parameter_path, run through directory and find the each files
        logger.info('===========Loading multiple trained mapping models===========')
        #0. get model paths corresponding to each arrayID
        mapping_model_paths = [os.path.join(mapping_model_path, f) for f in listdir(mapping_model_path) if f.endswith('.pt')]

        for mapping_model_path in mapping_model_paths:
            #1. extract InceptionV1 layer -> each array will have only one Inception layer
            layer_name = mapping_model_path.split('_')[-1].replace('.pt', '')
            used_roi = mapping_model_path.split('_')[-2]
            array_id = int(mapping_model_path.split('_')[-3]) #Note that array_id is local

            logger.info(f"original extraceted array ID - {int(mapping_model_path.split('_')[-3])}, fixed - {array_id}")

            if used_roi != ROI: #make sure set ROI and used ROI are the same
                continue

            logger.info(f"[Model's ROI={used_roi}, ROI={ROI}] Processing layer: {layer_name} from {mapping_model_path}")
            
            #2. load trained linear mapping model
            mapping_model = torch.load(mapping_model_path,map_location=torch.device('cpu'))
            mapping_model = normalize_state_dict(mapping_model)
            sd = mapping_model["state_dict"] if isinstance(mapping_model, dict) and "state_dict" in mapping_model else mapping_model
            n_neurons = mapping_model['w_s'].shape[0] #should be the same number as one array good electrodes -> around 50
            logger.info(f"n_neurons: {n_neurons}")

            #3. load InceptionV1 model
            InceptionV1 = inceptionv1(pretrained=True) #pure Inception V1 model
            trained_model = Model(InceptionV1,layer_name,n_neurons,device=device).eval() #Extract certain layer from Inception V1 model

            #4. combine InceptionV1 and trained mapping model to connect between image features and MUA signal
            trained_model.load_state_dict(mapping_model) #first load model on CPU, to prevent error due to loading model first on MPS
            trained_model = trained_model.to(device) #then make sure the model is on the MPS

            #5. calculate validation correlations based on validation data, comparing the model's output and GT of MUA
            #[Option] if array_ID is given, compute_val_corrs will use only set array to calculate val corrs
            #The combination of giving arrayID and ROI=None -> return the val corrs for one array
            key = f"{layer_name}_array{array_id}"
            meta_results[key] = compute_val_corrs(data_path,monkey_ID, trained_model, ROI=ROI, device=device, threshold = threshold, mode="test_mua", array_id=array_id)
    
            #6. infer RF for all neurons using loaded neural model, check the quality depending on the val corrs, which indicate how much the model could infer the MUA well on small validation dataset
            results[key] = infer_RF(trained_model,n_neurons,device=device) #give inferred all_rfs

    else: #if single trained mapping model is given
        logger.info('===========Loading single trained mapping model===========')
        layer_name = mapping_model_path.split('_')[-1].replace('.pt', '')

        #1. extract InceptionV1 layer
        layer_name = mapping_model_path.split('_')[-1].replace('.pt', '')
        used_roi = mapping_model_path.split('_')[-2]
        array_id = mapping_model_path.split('_')[-3] #here should be ALL

        #2. load trained linear mapping model
        mapping_model = torch.load(mapping_model_path,map_location=torch.device('cpu'))
        n_neurons = mapping_model['w_s'].shape[0]
        logger.info(f"Processing layer: {layer_name} from {mapping_model_path}, n_neurons: {n_neurons}")

        #3. load InceptionV1 model
        InceptionV1 = inceptionv1(pretrained=True) #pure Inception V1 model
        trained_model = Model(InceptionV1,layer_name,n_neurons,device=device).eval() #Extract certain layer from Inception V1 model

        #4. combine InceptionV1 and trained mapping model to connect between image features and MUA signal
        trained_model.load_state_dict(mapping_model) #first load model on CPU, to prevent error due to loading model first on MPS
        trained_model = trained_model.to(device) #then make sure the model is on the MPS

        #5. calculate validation correlations based on validation data, comparing the model's output and GT of MUA
        #Here ROI is given, no arrayID -> return val corrs for entire ROI electrodes
        key = f"{layer_name}_array{array_id}"
        meta_results[key] = compute_val_corrs(data_path,monkey_ID, trained_model, ROI, device=device, threshold = threshold, mode="val_mua", array_id=None)

        #6. infer RF for all neurons using loaded neural model, check the quality depending on the val corrs, which indicate how much the model could infer the MUA well on small validation dataset
        results[key] = infer_RF(trained_model,n_neurons,device=device) #give inferred all_rfs

    return results, meta_results

# def gaussian_RFs(RF_save_path,all_good_rfs,goods,corrs,all_corrs,pixperdeg,stim_size,mask_size,trained_model,name,roi,shift_x=0,shift_y=0):
def gaussian_RFs(RF_save_path,all_rfs,all_neurons,corrs,pixperdeg,stim_size,mask_size,trained_model,name,roi,shift_x=0,shift_y=0, meta_results=None, key=None):
    centrex = []
    centrey = []
    centres_raw_Ws_x = []  # raw gaussian center in Ws map coords
    centres_raw_Ws_y = []
    centrex_Ws = []
    centrey_Ws = []
    x_rads = []
    y_rads = []
    szx = []
    szy = []
    szdeg = []
    masks = []
    sparsity = []
    # all_feats = []

    # print("Spatial weights size: ", trained_model.w_s.shape, all_rfs.shape) #torch.Size([192, 1, 196, 1]) (180, 14, 14)
    pixperdeg_reduced = all_rfs[0].shape[0]/all_rfs*pixperdeg

    #calculate the scale between RF dots and actual image pixels
    scaling_f = stim_size/all_rfs[0].shape[0]

    #define mask to convert actuall image resolution to RF image resolution
    scaling_mask = mask_size/all_rfs[0].shape[0]

    #define mask to convert vision degree into the actual space
    pixperdeg_reduced_mask = all_rfs[0].shape[0]/mask_size*pixperdeg

    #calculate the center of vision, just assume the center of stimulus
    fovea_x = stim_size/2 - shift_x
    fovea_y = stim_size/2 - shift_y

    #calculate the center of vision in Ws coordinate space
    fovea_x_Ws = all_rfs[0].shape[0]/2 - shift_x
    fovea_y_Ws = all_rfs[0].shape[0]/2 - shift_y

    #get common color range across neurons
    global_vmax = np.max([np.max(np.abs(rf)) for rf in all_rfs])

    logger.info(f"Estimate {len(all_neurons)} neurons' RF fields")

    for n in range(len(all_neurons)): #estimate RF for each good neurons

        # fit 2d Gaussian to W_s
        data = all_rfs[n]
        params = fitgaussian(data)
        fit = gaussian(*params)
        (height, y, x, width_y, width_x) = params # x and y are shifted in img coords
        # print("height, y, x, width_y, width_x: ", height, y, x, width_y, width_x, data.shape)

        #add new heatmap
        show = np.abs(data)
        fig, ax = plt.subplots(figsize=(4, 4))
        im = ax.imshow(show, cmap="viridis", interpolation="nearest")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("|W_s| (higher = stronger RF contribution)")

        # --- save raw gaussian center in Ws coords ---
        centres_raw_Ws_x.append(float(x))
        centres_raw_Ws_y.append(float(y))

        # RF center in image size coordination, shifted with fovea position
        cx = x * scaling_f - fovea_x
        cy = fovea_y - y * scaling_f

        # RF center in spatial map Ws coordination, shifted with fovea position
        cx_Ws = x - fovea_x_Ws
        cy_Ws = fovea_y_Ws - y

        # RF center in degree coordination
        x_deg = cx / pixperdeg
        y_deg = cy / pixperdeg
        x_rad = np.deg2rad(x_deg)
        y_rad = np.deg2rad(y_deg)

        # proparties for gaussian circles
        sx = 2 * 1.65 * width_x * scaling_f
        sy = 2 * 1.65 * width_y * scaling_f

        # plot gaussian circles in red
        circle = Ellipse((x, y), 2*1.65*width_x, 2*1.65*width_y, edgecolor='r', facecolor='None', clip_on=False)
        ax.add_patch(circle)

        #make plot visible for Gaussian fitted circle
        pad = 1.0 
        w = 2 * 1.65 * width_x
        h = 2 * 1.65 * width_y
        xmin = x - w/2 - pad
        xmax = x + w/2 + pad
        ymin = y - h/2 - pad
        ymax = y + h/2 + pad
        ax.set_xlim(min(-0.5, xmin), max(show.shape[1]-0.5, xmax))
        ax.set_ylim(max(show.shape[0]-0.5, ymax), min(-0.5, ymin))

        #save calculated center of neurons' RF
        centrex.append(cx)
        centrey.append(cy)
        centrex_Ws.append(cx_Ws)
        centrey_Ws.append(cy_Ws)
        szx.append(sx)
        szy.append(sy)
        x_rads.append(x_rad)
        y_rads.append(y_rad)

        #calculate the size of RF based on degree
        szdeg.append(np.mean((2*1.65*width_x/pixperdeg_reduced,2*1.65*width_y/pixperdeg_reduced)))

        # create binary mask summing up the estimated 2d Gaussians (95% CI) -> might be useful for further analysis!
        mask = np.zeros(shape=(mask_size,mask_size), dtype="bool")
        #convert x and y(center of image?) into the RF resolution
        circ = shapely.geometry.Point((x*scaling_mask,y*scaling_mask)).buffer(1)
        #scale the circule
        ell  = shapely.affinity.scale(circ, 1.65*width_x*scaling_mask+pixperdeg_reduced_mask, 1.65*width_y*scaling_mask+pixperdeg_reduced_mask)
        #extract the edge of defined RF circle
        ell_coords = np.array(list(ell.exterior.coords))
        #retrieve the coordinate of extraced RF circle edge
        cc, rr = polygon(ell_coords[:,0], ell_coords[:,1], mask.shape)

        mask[rr,cc] = True
        masks.append(mask)
        
        #calculate the sparcity of W_s
        # feats = trained_model.w_f[0,all_neurons[n]].squeeze().detach().cpu().numpy()
        # chn_spars = (1 - (((np.sum(np.abs(feats)) / len(feats)) ** 2) / (np.sum(np.abs(feats) ** 2) / len(feats)))) / (1 - (1 / len(feats)))
        # sparsity.append(chn_spars)
        # all_feats.append(feats)
        # plt.show()

    plt.close('all')

    # save all variables
    os.makedirs(RF_save_path, exist_ok=True)
    save_dict = {
        "meta": {
            "name": name,
            "roi": roi,
            "stim_size": stim_size,
            "mask_size": mask_size,
            "pixperdeg": pixperdeg,
            "shift_x": shift_x,
            "shift_y": shift_y,
            "Ws_map_size": int(all_rfs[0].shape[0]),
            "scaling_f": float(scaling_f),
            "scaling_mask": float(scaling_mask),
            "fovea_img_px": (float(fovea_x), float(fovea_y)),
            "fovea_Ws_px": (float(fovea_x_Ws), float(fovea_y_Ws)),
            "mean_reliab": meta_results["mean_reliab"],
            "channel_mask": meta_results["channel_mask"],
            "goods": meta_results["goods"],
        },
        "neurons": {
            "all_neurons": [int(n) for n in all_neurons],
            "corrs": [float(c) for c in corrs],
            # Raw gaussian fit centers (Ws map pixel coordinates, origin = top-left of Ws map)
            "center_Ws_raw_px": {
                "x": centres_raw_Ws_x,
                "y": centres_raw_Ws_y,
            },
            # Fovea-centered coords in Ws map pixels (right/up)
            "center_Ws_fovea_px": {
                "x": centrex_Ws,
                "y": centrey_Ws,
            },
            # Fovea-centered coords in *stimulus/image* pixels (right/up)
            "center_img_fovea_px": {
                "x": centrex,
                "y": centrey,
            },
            "center_img_radian": {
                "x": x_rads,
                "y": y_rads,
            },
            # Optional: RF size summaries
            "rf_size_img_px": {
                "sx": szx,
                "sy": szy,
            },
            "rf_size_deg_mean": szdeg,
            "sparsity": sparsity,
        }
    }

    
    out_path = os.path.join(RF_save_path, f"RF_centers_{name}_{roi}_{key}.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(save_dict, f)

    logger.info(f"[Saved] RF centers dict -> {out_path}")


    # from .plot_RF import plot_all_RF
    # plot_all_RF(cx=centrex_Ws, cy=centrey_Ws)

    # masks = np.array(masks)
    # centrex = np.array(centrex)
    # centrey = np.array(centrey)
    # szx = np.array(szx)
    # szy = np.array(szy)
    # szdeg = np.array(szdeg)
    # sparsity = np.array(sparsity)
    # all_feats = np.array(all_feats)

    #  # plot:
    # labels = ['Sparsity index','Frequency (neurons)','']
    # c = '#3399ff'
    # xline = [np.nanmedian(sparsity)] #display median of sparcity
    # fig1, ax = plt.subplots()
    # ax.hist(sparsity,bins=10,color=c)
    # if len(xline) != 0:
    #     plt.axvline(xline[0], color='k', linestyle='dashed')
    # if len(labels) != 0:
    #     ax.set_xlabel(labels[0])
    #     ax.set_ylabel(labels[1])
    #     ax.set_title(labels[2])
    # ax.set_xlim([0,1])
    # ax.spines['top'].set_visible(False)
    # ax.spines['right'].set_visible(False)
    # ax.set_title('Feature sparsness:')
    # plt.show()
    
    # all_corrs = np.moveaxis(all_corrs,0,-1)
    
    # output = {'used_neurons':used_neurons,
    #          'all_rfs':all_rfs,
    #          'cross_val_corr':corrs,
    #         #  'layers_cross_val_corr':all_corrs,
    #          'centrex':centrex,
    #          'centrey':centrey,
    #          'szx':szx,
    #          'szy':szy,
    #          'szdeg':szdeg,
    #          'all_feats':all_feats,
    #          'sparsity':sparsity}
    
    # savemat(RF_save_path, output) #save .mat file in set output paths

def generate_MEIS(gen_path,trained_model,name,goods=None,roi='',sign=1,batch_n=1):
    if sign == 1:
        sign_label = 'MEIs/'
    elif sign == -1:
        sign_label = 'MIIs/'
    else:
        raise Exception('The variable sign must be either 1 (for MEIs) or -1 (for MIIs)')
        
    Path(gen_path + sign_label + name + roi + '_fft_decorr_lr_1e-2_l2_1e-3/').mkdir(parents=True, exist_ok=True)

    if goods is None:
        goods = np.linspace(0, trained_model.n_neurons-1, trained_model.n_neurons).astype(int)
        
    # device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device("mps" if torch.cuda.is_available() else "cpu")
    
    trained_model.to(device).eval()
    all_transforms = [
        #transform.pad(2),
        transform.jitter(8),
        transform.random_scale([n/1000. for n in range(975, 1050)]),
        transform.random_rotate(list(range(-5,5))),
        transform.jitter(4)
       #transforms.Grayscale(3),
    ]
    batch_param_f = lambda: param.image(128, batch=batch_n, fft=True, decorrelate=True)
    cppn_opt = lambda params: torch.optim.Adam(params, 1e-2, weight_decay=1e-3)

    for chn in range(len(goods)):
        obj = objectives.channel("output", int(goods[chn]))*sign
        _ = render.render_vis(trained_model, obj, batch_param_f, cppn_opt, transforms=all_transforms, 
                              show_inline=True, thresholds=(50,))
        for n in range(_[0].shape[0]):
            filename = gen_path + sign_label + name + roi + '_fft_decorr_lr_1e-2_l2_1e-3/' + str(goods[chn]) + '_' + str(n) + '.bmp'
            temp = _[0][n]#*np.repeat(np.expand_dims(masks[chn],-1),3,axis=-1)+np.repeat((1-np.expand_dims(masks[chn],-1))*.5,3,axis=-1)
            temp_pic = Image.fromarray(np.uint8((temp)*255))
            temp_pic = temp_pic.resize((500,500),Image.BILINEAR)
            temp_pic.save(filename)

def generate_surround_MEIS(gen_path,trained_model,name,goods=None,roi=''):
    Path(gen_path + 'surrMEIs/' + name + roi + '_fft_decorr_lr_1e-2_l2_1e-3/').mkdir(parents=True, exist_ok=True)

    if goods is None:
        goods = np.linspace(0, trained_model.n_neurons-1, trained_model.n_neurons).astype(int)
        
    # device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device("mps" if torch.cuda.is_available() else "cpu")

    trained_model.to(device).eval()
    all_transforms = [
        transform.pad(2),
        transform.jitter(4),
        transform.random_scale([n/1000. for n in range(975, 1050)]),
        transform.random_rotate(list(range(-5,5))),
        transforms.Grayscale(3),
    ]
    batch_param_f = lambda: param.image(128, batch=1, fft=True, decorrelate=True)
    cppn_opt = lambda params: torch.optim.Adam(params, 1e-2, weight_decay=1e-3)

    for chn in range(len(goods)):
        obj = objectives.channel("output", int(goods[chn]))
        mei = render.render_vis(trained_model, obj, batch_param_f, cppn_opt, transforms=all_transforms, 
                              show_inline=True, thresholds=(50,))

        mask = trained_model.w_s[chn].squeeze()
        mask = torch.reshape(mask,(np.sqrt(mask.shape[0]).astype('int'),np.sqrt(mask.shape[0]).astype('int')))
        mask = np.abs(nnf.interpolate(mask[None,None,:],mei[0].shape[1]).squeeze().cpu().detach().numpy())
        mask = smoothing(mask>(np.std(mask)*3),1)
        mask = np.repeat(mask[:,:,np.newaxis],3,2)
   
        all_transforms = [
            occlude_pic(mei[0], mask,device),
            transform.pad(2),
            transform.jitter(4),
            transform.random_scale([n/1000. for n in range(975, 1050)]),
            transform.random_rotate(list(range(-5,5))),
            transforms.Grayscale(3),
        ]
    
        for i in range(2):
            if i:
                obj = objectives.channel("output", int(goods[chn]))
                filename = gen_path + 'surrMEIs/' + name + roi + '_fft_decorr_lr_1e-2_l2_1e-3/' + str(goods[chn]) + '_positive_Surround.bmp'
            else:
                obj = -objectives.channel("output", int(goods[chn]))
                filename = gen_path + 'surrMEIs/' + name + roi + '_fft_decorr_lr_1e-2_l2_1e-3/' + str(goods[chn]) + '_negative_Surround.bmp'


            _ = render.render_vis(trained_model, obj, batch_param_f, cppn_opt, transforms=all_transforms, 
                              show_inline=True, thresholds=(50,))
            temp = _[0][0]
            temp_pic = Image.fromarray(np.uint8((temp)*255))
            temp_pic = temp_pic.resize((500,500),Image.BILINEAR)
            temp_pic.save(filename)
                       
def ori_tuning(gen_path,stim_size,wavelengths,orientations,phases,contrasts,trained_model,name,goods,roi):
    # load data:
    data_path = gen_path + name + roi + '_good_rfs' + '.mat'
    data_dict = {}
    f = loadmat(data_path)
    for k, v in f.items():
        data_dict[k] = np.array(v)
    centrex = data_dict['centrex'].astype(int)[0]
    centrey = data_dict['centrey'].astype(int)[0]

    # define transforms:
    #transform = transforms.Compose([transforms.ToPILImage(),
    #                            transforms.Resize([224,224]),
    #                            transforms.ToTensor(),
    #                            transforms.Normalize(mean=[0.485, 0.456, 0.406],
    #                            std=[0.229, 0.224, 0.225])])
    
    transform = transforms.Compose([transforms.ToPILImage(),
                                transforms.Resize([224,224]),
                                transforms.ToTensor()])
    # RF center:
    px_x = np.median(centrex)
    px_y = np.median(centrey)

    # iterate gabors:
    stimuli = []
    all_params = []
    for w in range(len(wavelengths)):
        for o in range(len(orientations)):
            for p in range(len(phases)):
                for c in range(len(contrasts)):
                    
                    min_b = 0.5 - contrasts[c]/2
                    max_b = 0.5 + contrasts[c]/2

                    # create stimulus:
                    stimulus = gabor_patch([stim_size,stim_size], pos_yx = [px_y,px_x], 
                                           radius = stim_size, wavelength = wavelengths[w], 
                                           orientation = orientations[o], phase = phases[p],
                                           min_brightness = min_b, max_brightness = max_b)
                    stimuli.append(stimulus)
                    all_params.append([wavelengths[w],orientations[o],phases[p],contrasts[c]])

    all_params = np.array(all_params)

    # get response:
    stimuli = np.array(stimuli).squeeze()
    all_resps_tot = []
    for s in range(stimuli.shape[0]):
        temp = transform(np.moveaxis(stimuli[s]*255,0,-1).squeeze().astype(np.uint8))#.to('cpu')
        all_resps_tot.append(trained_model(temp[None,:,:,:]).squeeze()[goods].detach().numpy())

    all_resps_tot = np.array(all_resps_tot)

    OI_sel = []
    BEST_params = []
    TUN_curves = []
    SFS_curves = []
    CNTR_curves = []
    for n in range(len(goods)):
        # reshape the overall response:
        all_resps = all_resps_tot[:,n].reshape(len(wavelengths),len(orientations),len(phases),len(contrasts))

        # compute the orientation index OI:
        norm_resp = (all_resps - np.min(all_resps)) / (np.max(all_resps) - np.min(all_resps))
        max_idx = np.where(norm_resp == np.max(norm_resp))
        if len(max_idx)>1:
            max_idx = np.array(max_idx)
            max_idx = max_idx[:,-1]

        ortho_idx = np.where((180 * orientations / math.pi) == (180 * orientations / math.pi)[max_idx[1]] + 90)
        if np.array(ortho_idx).size == 0: 
            ortho_idx = np.where((180 * orientations / math.pi) == (180 * orientations / math.pi)[max_idx[1]] - 90)
        chn_sel = (norm_resp.max() - norm_resp[max_idx[0],ortho_idx,max_idx[2],max_idx[3]]) / (norm_resp.max() + norm_resp[max_idx[0],ortho_idx,max_idx[2],max_idx[3]])
        OI_sel.append(np.squeeze(chn_sel))
        
        # find best parameters (= max response)
        #print(np.where(all_resps_tot == np.max(all_resps))[0][0])
        par_max = all_params[np.int(np.where(all_resps_tot == np.max(all_resps))[0][0]),:]
        BEST_params.append(par_max)
        
        # output all tuning curve
        ori_curve = np.squeeze(norm_resp[max_idx[0],:,max_idx[2],max_idx[3]])
        TUN_curves.append(ori_curve)
        
        #sf_curve = np.squeeze(norm_resp[:,max_idx[1],max_idx[2],max_idx[3]])
        sf_curve = np.squeeze(all_resps[:,max_idx[1],max_idx[2],max_idx[3]])
        SFS_curves.append(sf_curve)
        
        con_curve = np.mean(norm_resp,axis=(0,1,2))
        CNTR_curves.append(con_curve)

    OI_sel = np.array(OI_sel)
    BEST_params = np.array(BEST_params)
    TUN_curves = np.array(TUN_curves)
    CNTR_curves = np.array(CNTR_curves)

    # plot:
    labels = ['Orientation selectivity index','Frequency (neurons)','']
    c = '#3399ff'
    xline = [np.nanmedian(OI_sel)]
    fig1, ax = plt.subplots()
    ax.hist(OI_sel,bins=10,color=c)
    if len(xline) != 0:
        plt.axvline(xline[0], color='k', linestyle='dashed')
    if len(labels) != 0:
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
        ax.set_title(labels[2])
    ax.set_xlim([0,1])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_title('Orientation tuning:')
    plt.show()
    
    output = {'goods':goods,
              'OI_sel':OI_sel,
              'SFS_curves':SFS_curves,
              'TUN_curves':TUN_curves,
              'CNTR_curves':CNTR_curves,
              'BEST_params':BEST_params}
    savemat(gen_path + name + roi + '_ori_sel' + '.mat', output)
    
def size_tuning(gen_path,stim_size,radii,trained_model,name,goods,roi):
    # load data:
    data_path = gen_path + name + roi + '_good_rfs' + '.mat'
    data_dict = {}
    f = loadmat(data_path)
    for k, v in f.items():
        data_dict[k] = np.array(v)
    centrex = data_dict['centrex'].astype(int)[0]
    centrey = data_dict['centrey'].astype(int)[0]

    radii_f = radii.astype(int)

    data_path = gen_path + name + roi + '_ori_sel' + '.mat'
    data_dict = {}
    f = loadmat(data_path)
    for k, v in f.items():
        data_dict[k] = np.array(v)
    BEST_params = data_dict['BEST_params']

    # define transforms:
    transform = transforms.Compose([transforms.ToPILImage(),
                                transforms.Resize([224,224]),
                                transforms.ToTensor(),
                                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                std=[0.229, 0.224, 0.225])])
    
    SSI_sel = []
    BEST_size = []
    S_TUN_curves = []
    for n in tqdm(range(len(goods)), disable=False):
         # RF center:
        px_x = centrex[n]
        px_y = centrey[n]
        params = BEST_params[n,:]

        # iterate gabors:
        stimuli = []
        for r in range(len(radii_f)):
            # create stimulus:
            stimulus = gabor_patch([stim_size,stim_size], pos_yx = [px_y,px_x], 
                                   radius = radii_f[r], wavelength = params[0], 
                                   orientation = params[1], phase = params[2])
            stimuli.append(stimulus)

        # get response:
        stimuli = np.array(stimuli).squeeze()
        all_resps = []
        for s in range(stimuli.shape[0]):
            temp = transform(np.moveaxis(stimuli[s]*255,0,-1).squeeze().astype(np.uint8))#.to('cpu')
            all_resps.append(trained_model(temp[None,:,:,:]).squeeze()[goods[n]].detach().numpy())

        all_resps = np.array(all_resps)

        # find best size (= max response)
        index = np.where(all_resps == np.max(all_resps))[0]
        if len(index) > 1:
            index = index[0]
        rad_max = radii[np.int(index)]
        BEST_size.append(rad_max)
        

        # compute the surround suppression index SS:
        norm_resp = (all_resps - np.min(all_resps)) / (np.max(all_resps) - np.min(all_resps))
        max_resp = norm_resp[np.int(index)]
        fin_resp = norm_resp[-1]
        if max_resp == fin_resp:
            chn_sel = 0
        else:
            chn_sel = (max_resp - fin_resp) / (max_resp + fin_resp) 
        SSI_sel.append(np.squeeze(chn_sel))
        S_TUN_curves.append(norm_resp)

    SSI_sel = np.array(SSI_sel)
    BEST_size = np.array(BEST_size)
    S_TUN_curves = np.array(S_TUN_curves)

    # plot:
    labels = ['Surround suppression index','Frequency (neurons)','']
    c = '#3399ff'
    xline = [np.nanmedian(SSI_sel)]
    fig1, ax = plt.subplots()
    ax.hist(SSI_sel,bins=10,color=c)
    if len(xline) != 0:
        plt.axvline(xline[0], color='k', linestyle='dashed')
    if len(labels) != 0:
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
        ax.set_title(labels[2])
    ax.set_xlim([0,1])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_title('Surround suppression:')
    plt.show()
    
    output = {'goods':goods,
              'SSI_sel':SSI_sel,
              'S_TUN_curves':S_TUN_curves,
              'BEST_size':BEST_size}
    savemat(gen_path + name + roi + '_size_sel' + '.mat', output)

def get_full_resps(gen_path,trained_model,goods,name,roi,folder):
    # trained_model.to('cpu').eval()
    trained_model.to('mps').eval()
    trained_model.w_s = torch.nn.Parameter(torch.ones(trained_model.w_s.shape),requires_grad=False)
    transform = transforms.Compose([transforms.Resize([224,224]),
                            transforms.ToTensor(),
                            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])])
    dataset = datasets.ImageFolder(folder, transform=transform)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=len(dataset.imgs), shuffle=False)
    img_data, junk = next(iter(dataloader))
    resps = trained_model(img_data).squeeze().detach().numpy()[:,goods]
                
    output = {'goods':goods,
             'responses':resps}
    savemat(gen_path + name + roi + '_responses' + '.mat', output)
    return resps, img_data


def output(gen_path,name,roi,goods,good_neurons,resps=False):
    # the output must be re-arranged in the same format as the input files
    # but we applied two selections (one for reliability and one for val-corr)
    max_n = len(good_neurons)
    tot = np.array(np.where(good_neurons.squeeze()==1)).squeeze()
    goods_ok = tot[goods]
    
    data_dict = {}
    
    data_path = gen_path + name + roi + '_good_rfs' + '.mat'
    f = loadmat(data_path)
    for k, v in f.items():
        if k[0] != '_':
            temp = np.array(v).squeeze()
            #idx = np.array(np.where(np.array(temp.shape) == np.array(goods.shape[0]))).squeeze().astype(int)
            ts = np.array(temp.shape)
            ts[0] = max_n
            temp_r = np.empty(ts)
            temp_r.fill(np.nan)
            if np.array(temp.shape[0]) == np.array(goods.shape[0]):
                temp_r[goods_ok] = temp
            else:
                temp_r[tot] = temp
            data_dict[k] = temp_r
    
    data_path = gen_path + name + roi + '_ori_sel' + '.mat'
    f = loadmat(data_path)
    for k, v in f.items():
        if k[0] != '_':
            temp = np.array(v).squeeze()
            #idx = np.array(np.where(np.array(temp.shape) == np.array(goods.shape[0]))).squeeze().astype(int)
            ts = np.array(temp.shape)
            ts[0] = max_n
            temp_r = np.empty(ts)
            temp_r.fill(np.nan)
            if np.array(temp.shape[0]) == np.array(goods.shape[0]):
                temp_r[goods_ok] = temp
            else:
                temp_r[tot] = temp
            data_dict[k] = temp_r
            
    data_path = gen_path + name + roi + '_size_sel' + '.mat'
    f = loadmat(data_path)
    for k, v in f.items():
        if k[0] != '_':
            temp = np.array(v).squeeze()
            #idx = np.array(np.where(np.array(temp.shape) == np.array(goods.shape[0]))).squeeze().astype(int)
            ts = np.array(temp.shape)
            ts[0] = max_n
            temp_r = np.empty(ts)
            temp_r.fill(np.nan)
            if np.array(temp.shape[0]) == np.array(goods.shape[0]):
                temp_r[goods_ok] = temp
            else:
                temp_r[tot] = temp
            data_dict[k] = temp_r
    
    data_dict['good_chns'] = good_neurons
    if resps:
        data_path = gen_path + name + roi + '_responses' + '.mat'
        f = loadmat(data_path)
        for k, v in f.items():
            if k[0] != '_':
                temp = np.transpose(np.array(v).squeeze())
                ts = np.array(temp.shape)
                ts[0] = max_n
                temp_r = np.empty(ts)
                temp_r.fill(np.nan)
                if np.array(temp.shape[0]) == np.array(goods.shape[0]):
                    temp_r[goods_ok] = temp
                else:
                    temp_r[tot] = temp
                data_dict[k] = temp_r
    
    savemat(gen_path + name + roi + '_OUTPUT' + '.mat', data_dict)
    ''