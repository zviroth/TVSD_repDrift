import pickle
import numpy as np

PKL_PATH = "/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/processed_data/data_N_V4.pkl"  # <- put your .pkl path here

with open(PKL_PATH, "rb") as f:
    data = pickle.load(f)

for k, v in data.items():
    a = np.asarray(v)  # convert to numpy
    print(k, a.shape)






