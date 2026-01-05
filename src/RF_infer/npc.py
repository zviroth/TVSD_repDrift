### Functions for plotting, storing and fitting MEIs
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

def load_trained_model(train_score_path, model_path, name,roi,layer = None, device='mps'):
   
    # if layer is None:
    #     data_filename = gen_path + name + '/snapshots/grid_search_array'+ roi + '.pkl'
    #     f = open(data_filename,"rb")
    #     cc = pickle.load(f)
    #     val_corrs = cc['val_corrs']
    #     params = cc['params']
    #     val_corrs = np.array(val_corrs)
    #     layer = params[np.where(val_corrs==val_corrs.max())[0][0].astype('int')][0]
    
    n_neurons = 0
    
    #define variables based on the model train history
    if isfile(train_score_path):
        f = open(train_score_path,"rb")
        cc = pickle.load(f)
        val_corrs = np.array(cc['val_corrs'])
        n_neurons = len(val_corrs)
        print(f"retrieved parameters: n_neurons = {n_neurons}, layer = {layer}, val_corrs = {val_corrs.shape}")
        # n_neurons = 1344, layer = mixed3b, val_corrs = (1344,)
                
    # if n_neurons == 0:
    #     data_filename = gen_path + name + '/data_THINGS_array'+ roi +'_v1.pkl'
    #     f = open(data_filename,"rb")
    #     cc = pickle.load(f)
    #     val_data = cc['val_data']
    #     n_neurons = val_data.shape[1]

    #load models based on the variables
    print("loading layer: ", layer, n_neurons) #mixed3b 1344
    pretrained_model = inceptionv1(pretrained=True) #pure Inception V1 model
    trained_model = Model(pretrained_model,layer,n_neurons,device=device).eval() #Extract certain layer from Inception V1 model

    trained_model.load_state_dict(torch.load(model_path,map_location=torch.device('cpu'))) #first load model on CPU, to prevent error due to loading model first on MPS
    trained_model = trained_model.to('mps') #then make sure the model is on the MPS

    return trained_model,n_neurons#,good_neurons

def plot_layer_corrs(parameter_path,name,layers,roi,single=False):

    print('===========Parameters are loaded===========')
    f = open(parameter_path,"rb") #load pre-found grid
    cc = pickle.load(f)
    val_corrs = cc['val_corrs']
    params = cc['params']

    # get the index of max val_corrs and retrieve corresponding params
    best_idx = int(np.nanargmax(val_corrs))  # index of best validation corr (ignores NaNs)
    best_corr = float(val_corrs[best_idx])
    best_params = params[best_idx]

    # saved as [layer, learning_rate, smooth_weight, sparse_weight, weight_decay]
    best_layer = best_params[0]
    learning_rate = best_params[1]
    smooth_weight = best_params[2]
    sparse_weight = best_params[3]
    weight_decay = best_params[4]

    print("best_corr:", best_corr)
    print("best_layer:", best_layer)
    print("best_params:", best_params)

    return best_corr, best_layer

def compute_val_corrs(data_filename,monkey_ID,trained_model, ROI, device='mps', threshold = None):

    #1. load preprocessed data
    f = open(data_filename,"rb")
    cc = pickle.load(f)

    #2. load validation image data
    # val_img_data = cc['val_img'].to(device=device, dtype=torch.float32)
    # val_img_data = cc['train_test_img'].to(device=device, dtype=torch.float32)
    train_img = cc['train_img']
    val_img_data = train_img[:40].to(device=device, dtype=torch.float32)  #get validation images only

    #3. infer MUA with trained model for given validation image
    with torch.no_grad():
        val_outputs = trained_model(val_img_data).squeeze()

    #4.1 load validation MUA data
    # val_data = cc['val_mua']
    # val_data = cc['train_test_mua']  #load MUA data
    train_data = cc['train_mua']  #load MUA data
    val_data = train_data[:40]  #get validation MUA data only

    #4.2 use only good neurons passing given threshold [Optional]
    if threshold is not None:
        #retrieve reliability thresholding map
        from train.dataset.check_signal import get_good_neurons
        print("val_data: ", val_data.shape)
        reliab_val_data, mean_reliab, channel_mask = get_good_neurons(val_data, monkey_ID=monkey_ID, ROI=ROI, reliab_threshold=threshold)
        reliab_val_outputs = val_outputs[:,channel_mask]
    else:
        mean_reliab, channel_mask = None, None

    #5. calculate correlation between ground truth of each neuron and infered MUA
    corrs = []
    for n in range(val_outputs.shape[1]):
        corrs.append(np.corrcoef(val_outputs[:,n].cpu().detach().numpy(),val_data[:,n])[1,0])
    if threshold is not None:
        reliab_corrs = []
        for n in range(reliab_val_outputs.shape[1]):
            reliab_corrs.append(np.corrcoef(reliab_val_outputs[:,n].cpu().detach().numpy(),reliab_val_data[:,n])[1,0])
    else:
        reliab_corrs = None

    return corrs, reliab_corrs, mean_reliab, channel_mask

def good_neurons(trained_model,n_neurons,corrs,make_plots=True, mode="corrs_threshold"):
    all_good_rfs = []
    all_neurons = []
    goods = []
    bads = []
    for n in range(n_neurons):
        trained_model_rf = np.abs(np.reshape(trained_model.w_s[n].squeeze().detach().cpu().numpy(),
                          [np.sqrt(trained_model.w_s.shape[2]).astype('int'),np.sqrt(trained_model.w_s.shape[2]).astype('int')]))
        if mode=="corrs_threshold" and corrs[n] > 0.0:
            goods.append(n)
            trained_model_rf_norm = (trained_model_rf+np.abs(trained_model_rf.min()))/(np.abs(trained_model_rf.max())+np.abs(trained_model_rf.min()))
            all_good_rfs.append(trained_model_rf_norm)
            if make_plots:
                plt.imshow(trained_model_rf, cmap='seismic')
                plt.colorbar()
                plt.show()
                plt.plot(trained_model.w_f[0,n].squeeze().detach().cpu().numpy())
                plt.show()
        elif mode=="corrs_threshold" and corrs[n] <= 0.0:
            bads.append(n)
        elif mode=="ALL":
            if corrs[n] > 0.0: #save good neurons' index for post-process
                goods.append(n)
            all_neurons.append(n)
            trained_model_rf_norm = (trained_model_rf+np.abs(trained_model_rf.min()))/(np.abs(trained_model_rf.max())+np.abs(trained_model_rf.min()))
            all_good_rfs.append(trained_model_rf_norm)
        else:
            print("The mode is not implemented!")
            exit()

    goods = np.array(goods)
    bads = np.array(bads)
    all_good_rfs = np.array(all_good_rfs)

    return goods, bads, all_good_rfs, all_neurons #if mode!="ALL", this is None

# def gaussian_RFs(RF_save_path,all_good_rfs,goods,corrs,all_corrs,pixperdeg,stim_size,mask_size,trained_model,name,roi,shift_x=0,shift_y=0):
def gaussian_RFs(RF_save_path,all_good_rfs,used_neurons,all_neurons,corrs,pixperdeg,stim_size,mask_size,trained_model,name,roi,shift_x=0,shift_y=0, ch_info=None):
    centrex = []
    centrey = []
    centres_raw_Ws_x = []  # raw gaussian center in Ws map coords
    centres_raw_Ws_y = []
    centrex_Ws = []
    centrey_Ws = []
    szx = []
    szy = []
    szdeg = []
    masks = []
    sparsity = []
    all_feats = []

    print("Spatial weights size: ", trained_model.w_s.shape, all_good_rfs.shape) #torch.Size([192, 1, 196, 1]) (180, 14, 14)
    pixperdeg_reduced = all_good_rfs[0].shape[0]/all_good_rfs*pixperdeg

    #calculate the scale between RF dots and actual image pixels
    scaling_f = stim_size/all_good_rfs[0].shape[0]

    #define mask to convert actuall image resolution to RF image resolution
    scaling_mask = mask_size/all_good_rfs[0].shape[0]

    #define mask to convert vision degree into the actual space
    pixperdeg_reduced_mask = all_good_rfs[0].shape[0]/mask_size*pixperdeg

    #calculate the center of vision, just assume the center of stimulus
    fovea_x = stim_size/2 - shift_x
    fovea_y = stim_size/2 - shift_y

    #calculate the center of vision in Ws coordinate space
    print("all_good_rfs[0].shape[0]: ", all_good_rfs[0].shape[0])
    fovea_x_Ws = all_good_rfs[0].shape[0]/2 - shift_x
    fovea_y_Ws = all_good_rfs[0].shape[0]/2 - shift_y

    #get common color range across neurons
    global_vmax = np.max([np.max(np.abs(rf)) for rf in all_good_rfs])

    print(f"Estimate {len(used_neurons)} neurons' RF fields")
    print("stim_size:", stim_size, "scaling_f:", scaling_f)

    for n in range(len(used_neurons)): #estimate RF for each good neurons

        # fit 2d Gaussian to W_s
        data = all_good_rfs[n]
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

        # save calculated center of neurons' RF
        cx = x * scaling_f - fovea_x
        cy = fovea_y - y * scaling_f

        cx_Ws = x - fovea_x_Ws
        cy_Ws = fovea_y_Ws - y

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

        #calculate the size of RF
        szx.append(2*1.65*width_x*scaling_f)
        szy.append(2*1.65*width_y*scaling_f)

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
        feats = trained_model.w_f[0,used_neurons[n]].squeeze().detach().cpu().numpy()
        chn_spars = (1 - (((np.sum(np.abs(feats)) / len(feats)) ** 2) / (np.sum(np.abs(feats) ** 2) / len(feats)))) / (1 - (1 / len(feats)))
        sparsity.append(chn_spars)
        all_feats.append(feats)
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
            "Ws_map_size": int(all_good_rfs[0].shape[0]),
            "scaling_f": float(scaling_f),
            "scaling_mask": float(scaling_mask),
            "fovea_img_px": (float(fovea_x), float(fovea_y)),
            "fovea_Ws_px": (float(fovea_x_Ws), float(fovea_y_Ws)),
            "reliab_corrs": ch_info[0],
            "mean_reliab": ch_info[1],
            "channel_mask": ch_info[2],
            "goods": ch_info[3],
        },
        "neurons": {
            "used_neurons": [int(g) for g in used_neurons],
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
            # Optional: RF size summaries
            "rf_size_img_px": {
                "sx": szx,
                "sy": szy,
            },
            "rf_size_deg_mean": szdeg,
            "sparsity": sparsity,
        }
    }

    
    out_path = os.path.join(RF_save_path, f"RF_centers_{name}_{roi}.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(save_dict, f)

    print(f"[Saved] RF centers dict -> {out_path}")

    exit()


    from .plot_RF import plot_all_RF
    plot_all_RF(cx=centrex_Ws, cy=centrey_Ws)

    masks = np.array(masks)
    centrex = np.array(centrex)
    centrey = np.array(centrey)
    szx = np.array(szx)
    szy = np.array(szy)
    szdeg = np.array(szdeg)
    sparsity = np.array(sparsity)
    all_feats = np.array(all_feats)

     # plot:
    labels = ['Sparsity index','Frequency (neurons)','']
    c = '#3399ff'
    xline = [np.nanmedian(sparsity)] #display median of sparcity
    fig1, ax = plt.subplots()
    ax.hist(sparsity,bins=10,color=c)
    if len(xline) != 0:
        plt.axvline(xline[0], color='k', linestyle='dashed')
    if len(labels) != 0:
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
        ax.set_title(labels[2])
    ax.set_xlim([0,1])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_title('Feature sparsness:')
    plt.show()
    
    # all_corrs = np.moveaxis(all_corrs,0,-1)
    
    output = {'used_neurons':used_neurons,
             'all_good_rfs':all_good_rfs,
             'cross_val_corr':corrs,
            #  'layers_cross_val_corr':all_corrs,
             'centrex':centrex,
             'centrey':centrey,
             'szx':szx,
             'szy':szy,
             'szdeg':szdeg,
             'all_feats':all_feats,
             'sparsity':sparsity}
    
    # savemat(RF_save_path, output) #save .mat file in set output paths

    return masks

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
    