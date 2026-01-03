import os
import h5py
import pickle
import numpy as np

import torch
from torchvision import datasets, transforms
import sys
import toml
import random
from load_mat import load_mat_file, retrieve_exp_imgs

def split_test_train(image_ids, train_mua, test_percent = 0.2, seed = 42):

    # --- 1) split indices (keys) with shuffle ---
    keys = list(image_ids.keys())
    random.Random(seed).shuffle(keys)

    n_total = len(keys)
    n_test = round(n_total * test_percent)

    test_idx  = keys[:n_test]
    train_idx = keys[n_test:]   # remainder

    # --- 2) split image_ids dict using the same indices ---
    test_image_ids  = {k: image_ids[k] for k in test_idx}
    train_image_ids = {k: image_ids[k] for k in train_idx}

    test_mua  = train_mua[test_idx]    # advanced indexing
    train_mua = train_mua[train_idx]

    print("data length: ", len(test_image_ids), len(train_image_ids), test_mua.shape, train_mua.shape)

    return test_image_ids, train_image_ids, test_mua, train_mua

#retrieve settings
toml_path = "/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/MUA_analysis/src/train/config/config.toml"
base_path = '/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis'
ROI = 'IT'
MONKEY_ID = 'F'


cfg = toml.load(toml_path)
THINGS_path = base_path + '/TVSD/THINGS/object_images'
output_path = f'{base_path}/Data/processed_data/data_{MONKEY_ID}_{ROI}.pkl'

#load all normalized data
data = load_mat_file('/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/TVSD/monkeyF/THINGS_normMUA.mat')
print(data.keys())

#extract training data from specific ROI
index_start, index_end = cfg["map"][ROI]
print(f"data of ROI:{ROI} are from {index_start} to {index_end}")
train_mua = data['train_MUA'][:, index_start-1:index_end]
n_neurons = train_mua.shape[1]
print(f"{ROI} train data shape: {train_mua.shape}")

#extract test data from specific ROI
index_start, index_end = cfg["map"][ROI]
test_mua = data['test_MUA'][:, index_start-1:index_end]
n_neurons = train_mua.shape[1]
print(f"{ROI} test data shape: {test_mua.shape}. as averaged and normalized response to each test stimulus, the length of data should be 100") #already sorted to match "things_imgs.mat", (100, 512)

#retrieve image ID corresponding to the data
imgs_path = '/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/TVSD/THINGS/object_images'
image_ids = load_mat_file('/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/TVSD/monkeyF/_logs/things_imgs.mat', mode='hdf5storage', data_type='train_imgs', base_path=THINGS_path)
#define test data fro train data, and train data
train_test_image_ids, train_image_ids, train_test_mua, train_mua = split_test_train(image_ids, train_mua, test_percent = 0.2, seed = 42)
#define test data(repetitive images)
test_image_ids = load_mat_file('/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/TVSD/monkeyF/_logs/things_imgs.mat', mode='hdf5storage', data_type='test_imgs', base_path=THINGS_path)


#pre-process for image dataset
transform = transforms.Compose([transforms.Resize(224), #resize
                                transforms.ToTensor(), #change data type
                                transforms.Normalize(mean=[0.485, 0.456, 0.406], #normalize
                                std=[0.229, 0.224, 0.225])]) #standardize for Inception/ResNet?

#retrieve image paths actually shown in the experiment
import time
start = time.time()
train_img, train_labels = retrieve_exp_imgs(exp_img_dict=train_image_ids, imgs_path=imgs_path, transform=transform) #dummy
train_test_img, train_test_labels = retrieve_exp_imgs(exp_img_dict=train_test_image_ids, imgs_path=imgs_path, transform=transform)
test_img, test_labels = retrieve_exp_imgs(exp_img_dict=test_image_ids, imgs_path=imgs_path, transform=transform)
print("image retrieval time: ", time.time() - start)
print("test_labels: ", train_test_img.shape, train_test_labels.shape, train_test_mua.shape)
print("test_labels: ", test_img.shape, test_labels.shape, test_mua.shape)

print("data retrival results: ", train_mua.shape, train_img.shape, test_mua.shape, test_img.shape, train_test_mua.shape, train_test_img.shape) #torch.Size([100, 3, 224, 224]) torch.Size([100])
output = {'train_img':train_img, 'train_test_img':train_test_img, 'test_img':test_img,
          'train_mua':train_mua, 'train_test_mua':train_test_mua, 'test_mua':test_mua,
          'train_labels':train_labels, 'train_test_labels':train_test_labels, 'test_labels':test_labels}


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