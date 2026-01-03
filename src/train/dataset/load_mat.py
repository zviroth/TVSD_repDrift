import h5py
import numpy as np
import scipy.io as sio

from scipy.io import loadmat

import torch
from torchvision import datasets, transforms
import os

def retrieve_exp_imgs(exp_img_dict, imgs_path=None, transform=None):

    #create (transformed Tensor, class idx), .sample return path and class idx
    dataset = datasets.ImageFolder(imgs_path, transform=transform)

    #retrieve paths from THINGS directory
    all_img_path = {path: idx for idx, (path, _) in enumerate(dataset.samples)}
    # print("sample path: ", list(all_img_path.keys())[0:5])

    #retrieve paths for use, not all
    exp_img_path = list(exp_img_dict.values())

    #retieve image paths only matching with experiment images
    subset_indices = [all_img_path[p] for p in exp_img_path] #retrieve images for only given index

    #load image data
    subset_dataset = torch.utils.data.Subset(dataset, subset_indices)
    dataloader = torch.utils.data.DataLoader(
        subset_dataset,
        batch_size=len(subset_dataset),
        shuffle=False
    )

    #define train image data, batch size is full size, but just to load data
    extracted_imgs, labels = next(iter(dataloader))
        
    return extracted_imgs, labels

def load_mat_file(file_path, mode=None, data_type=None, THINGS_PATH=None):

    if mode=='hdf5storage':
        import hdf5storage
        print("file_path: ", file_path)
        mat = hdf5storage.loadmat(file_path, simplify_cells=True)

        train_image_ids = {}
        for index in range(0, len(mat[data_type][0])):
            rel = THINGS_PATH + '/' + mat[data_type][0, index][1][0][0]
            train_image_ids[index] = rel.replace("\\", "/")

        return train_image_ids
    
    with h5py.File(file_path, "r") as f:
        print("Loaded with h5py. Keys:", list(f.keys()))
        data_dict = {k: np.array(v) for k, v in f.items()}
    
    return data_dict


# with h5py.File(file_path, "r") as f:
#         print(list(f.keys()))   # show variables
#         data_dict = {k: np.array(v) for k, v in f.items()}
#         print(data_dict.keys()) #(22248, 1024)
        # Replace 'MUA' with correct dataset name
        # dset = f['ALLMAT'][:]      
        # print(dset.shape) #for ALLMAT
        # [6, 25248(1,854 categories × 12 images per category + 3,000 test images)]
        # 6: [#trial_idx #train_idx #test_idx #rep #count #correct #day]

        # dset = f['ALLMUA'][:]      
        
        #for ALLMAT
        # [#electrode #trial_idx #time-points] -> (300, 25248, 1024)

    # if map_path:
    #     map_data = loadmat(map_path)
    
    #     # Show available variables
    #     print("Variables in file:", map_data['mapping'])

# Load the .mat file
# file_path = "/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/TVSD/monkeyF/THINGS_normMUA.mat"
# map_path = "/Volumes/My Passport/monkey F tvsd/1024chns_mapping_20220105.mat"

# load_mat_file(file_path, map_path)