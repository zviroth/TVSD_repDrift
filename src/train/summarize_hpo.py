import pickle, glob, numpy as np

path = "/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/grid_results/"
files = sorted(glob.glob(path + "params_F_*_mixed*.pkl"))
print(f"Found {len(files)} files: {files}")
summary = {}

for f_name in files:
    with open(f_name, "rb") as f:
        data = pickle.load(f)
        for k, v in data.items():
            # If key doesn't exist, start a list; then append the array
            summary.setdefault(k, []).append(v)

# Convert lists of arrays back into single concatenated numpy arrays
for k in summary:
    summary[k] = np.concatenate(summary[k], axis=0)
    print(f"{k} final shape: {summary[k].shape}")

# Print the stored values
with open(path + "params_F_ALL_summary.pkl", "rb") as f:
    loaded_summary = pickle.load(f)
    for k, v in loaded_summary.items():
        print(f"{k}: shape={v.shape}, dtype={v.dtype}")
        print(f"  Sample values: {v}")