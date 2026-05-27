import h5py
import numpy as np
import scipy.io as sio

from scipy.io import loadmat

import torch
from torchvision import datasets, transforms
import os
import importlib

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

    if mode == 'hdf5storage':
        print("file_path: ", file_path)
        try:
            hdf5storage = importlib.import_module("hdf5storage")
            mat = hdf5storage.loadmat(file_path, simplify_cells=True)
        except ModuleNotFoundError:
            print("hdf5storage not installed; falling back to scipy.io.loadmat")
            mat = loadmat(file_path, simplify_cells=True)

        train_image_ids = {}
        for index in range(0, len(mat[data_type][0])):
            rel = THINGS_PATH + '/' + mat[data_type][0, index][1][0][0]
            train_image_ids[index] = rel.replace("\\", "/")

        return train_image_ids

    try:
        with h5py.File(file_path, "r") as f:
            print("Loaded with h5py. Keys:", list(f.keys()))
            data_dict = {k: np.array(v) for k, v in f.items()}
        return data_dict
    except OSError:
        print("h5py could not open file; falling back to scipy.io.loadmat")
        return loadmat(file_path, simplify_cells=True)