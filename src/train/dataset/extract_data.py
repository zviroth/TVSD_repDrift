import os
import h5py
import pickle
import numpy as np

import torch
from torchvision import datasets, transforms
import sys
import toml

from load_mat import load_mat_file, retrieve_exp_imgs

#retrieve settings
toml_path = '_code/lucent-things/train/dataset/monkeyF_map.toml'
base_path = '/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis'
cfg = toml.load(toml_path)
ROI = 'V1'
THINGS_path = base_path + '/TVSD/THINGS/object_images'
output_path = f'{base_path}/Data/monkeyF/v1/data_{ROI}.pkl'

#load all normalized data
data = load_mat_file('/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/TVSD/monkeyF/THINGS_normMUA.mat')
print(data.keys())

#extract training data from specific ROI
index_start, index_end = cfg["map"][ROI]
train_mua = data['train_MUA'][:, index_start-1:index_end]
n_neurons = train_mua.shape[1]
print(f"{ROI} data shape: {train_mua.shape}")

#extract test data from specific ROI
index_start, index_end = cfg["map"][ROI]
test_mua = data['test_MUA'][:, index_start-1:index_end]
n_neurons = train_mua.shape[1]
print(f"{ROI} data shape: {test_mua.shape}") #already sorted to match "things_imgs.mat"

#retrieve image ID corresponding to the data
imgs_path = '/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/TVSD/THINGS/object_images'
image_ids = load_mat_file('/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/TVSD/monkeyF/_logs/things_imgs.mat', mode='hdf5storage', data_type='train_imgs', base_path=THINGS_path)
test_image_ids = load_mat_file('/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/TVSD/monkeyF/_logs/things_imgs.mat', mode='hdf5storage', data_type='test_imgs', base_path=THINGS_path)

#simply split data into train and val for image
val_image_ids  = {k: v for k, v in image_ids.items() if k < 40}
train_image_ids  = {k: v for k, v in image_ids.items() if k >= 40}

print(len(train_image_ids))
print(test_image_ids[0])

#load validation data
val_mua = train_mua[:40] #simply split data into train and val for MUA
train_mua = train_mua[40:]
val_imgs_path = '/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/TVSD/THINGS/val' #dummy, task: neet to implement!

#pre-process for image dataset
transform = transforms.Compose([transforms.Resize(224), #resize
                                transforms.ToTensor(), #change data type
                                transforms.Normalize(mean=[0.485, 0.456, 0.406], #normalize
                                std=[0.229, 0.224, 0.225])]) #standardize for Inception/ResNet?

#retrieve image paths actually shown in the experiment
import time
start = time.time()
train_img, train_labels = retrieve_exp_imgs(exp_img_dict=train_image_ids, imgs_path=imgs_path, transform=transform) #dummy
val_img, val_labels = retrieve_exp_imgs(exp_img_dict=val_image_ids, imgs_path=imgs_path, transform=transform)
test_img, test_labels = retrieve_exp_imgs(exp_img_dict=test_image_ids, imgs_path=imgs_path, transform=transform)
print("image retrieval time: ", time.time() - start)

print("data retrival results: ", train_mua.shape, train_img.shape, test_mua.shape, test_img.shape, val_mua.shape, val_img.shape) #torch.Size([100, 3, 224, 224]) torch.Size([100])
output = {'train_img':train_img, 'val_img':val_img, 'test_img':train_img,
          'train_mua':train_mua, 'val_mua':val_mua, 'test_mua':test_mua}


f = open(output_path,"wb")
pickle.dump(output,f,protocol=4)
f.close()






# #extract each data from loaded data
# train_data = data_dict['train_MUA'].squeeze() #squeeze is necessary?
# test_data = data_dict['test_MUA'].squeeze()


# roi_data = data_dict['data'].squeeze()
# #train_idx = data_dict['train'].squeeze()-1
# #val_idx = data_dict['test'].squeeze()-1
# val_data = roi_data[:40]
# train_data = roi_data[40:]
# #val_data = data_dict['test_MUA'].squeeze()
# #train_data = data_dict['train_MUA'].squeeze()
# n_neurons = train_data.shape[1]
# del data_dict

# transform = transforms.Compose([transforms.Resize(224), #resize
#                                 transforms.ToTensor(), #change data type
#                                 transforms.Normalize(mean=[0.485, 0.456, 0.406], #normalize
#                                 std=[0.229, 0.224, 0.225])]) #standardize for Inception/ResNet?
# dataset = datasets.ImageFolder(imgs_path, transform=transform)
# dataset_val = datasets.ImageFolder(val_imgs_path, transform=transform)

# debug = 0
# if debug: #load small batch

#     #templete for debugging
#     idxs_path = '/run/user/1000/gvfs/smb-share:server=vs03.herseninstituut.knaw.nl,share=vs03-vandc-3/THINGS/Passive_Fixation/monkeyF/THINGS_normMUA.mat'
#     data_dict = {}
#     f = h5py.File(idxs_path,'r')
#     for k, v in f.items():
#         data_dict[k] = np.array(v)
#     idx_temp = data_dict['train_idx'].astype(int).squeeze() - 1
#     temp_subset = torch.utils.data.Subset(dataset, idx_temp)
#     dataloader = torch.utils.data.DataLoader(temp_subset, batch_size=train_data.shape[0], shuffle=False)
# else: #load all dataset
#     dataloader = torch.utils.data.DataLoader(dataset, batch_size=train_data.shape[0], shuffle=False)
    
# img_data, junk = next(iter(dataloader))

# val_dataloader = torch.utils.data.DataLoader(dataset_val, batch_size=val_data.shape[0], shuffle=False)
# val_img_data, junk = next(iter(val_dataloader))

# output = {'img_data':img_data, 'val_img_data':val_img_data,
#           'train_data':train_data, 'val_data':val_data}
 
# f = open(filename,"wb")
# pickle.dump(output,f,protocol=4)
# f.close()