import pickle

with open("/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/RF_estimation/Jan_3rd_1515/RF_centers_['F']_['IT'].pkl", "rb") as f:
    data = pickle.load(f)

print(data['neurons'].keys())