import pickle
import numpy as np
import json

# Load the pickle file
# with open("/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/Mar_28th_0115/training/grid_results/params_F_IT_array0_mixed4a.pkl", "rb") as f:
#     data = pickle.load(f)
with open("/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/Mar_28th_2347/training/grid_results/params_F_IT_mixed4b.pkl", "rb") as f:
    data = pickle.load(f)

print(f"Data keys: {data.keys()}, Lengths - Params: {len(data['params'])}, Val_Corrs: {len(data['val_corrs'])}, All_Corrs: {len(data['all_corrs'])}")
print(f"Data types - params: {type(data['params'])}, val_corrs: {type(data['val_corrs'])}, all_corrs: {type(data['all_corrs'])}")
for key, value in data.items():
    print(f"{key}: {type(value)}, shape: {np.array(value).shape if hasattr(value, '__len__') else 'N/A'}")
"""
Data keys: dict_keys(['val_corrs', 'params', 'all_corrs']), Lengths - Params: 528, Val_Corrs: 528, All_Corrs: 528
Data types - params: <class 'list'>, val_corrs: <class 'numpy.ndarray'>, all_corrs: <class 'list'>
val_corrs: <class 'numpy.ndarray'>, shape: (528,)
params: <class 'list'>, shape: (528, 5)
all_corrs: <class 'list'>, shape: (528, 320)
"""


# Extract data
params = data['params']  # 528 parameter combinations
val_corrs = data['val_corrs']  # Shape: (528,)
all_corrs = data['all_corrs']  # Shape: (528, 320)

# Slice all_corrs into 64-electrode arrays (320 / 64 = 5 arrays per parameter)
num_params = len(params)
num_electrodes = 44
num_arrays = 1

# Reshape: (528, 320) -> (528, 5, 64)
all_corrs_reshaped = np.array(all_corrs).reshape(num_params, num_arrays, num_electrodes)

# For each of the 5 arrays, find top 10 parameters
for array_idx in range(num_arrays):
    # Average correlation across 64 electrodes for this array
    array_avg = np.mean(all_corrs_reshaped[:, array_idx, :], axis=1)  # Shape: (528,)
    
    # Get top 10 indices
    top_10_indices = np.argsort(array_avg)[-30:][::-1]
    
    print(f"\n{'='*60}")
    print(f"Top 10 parameters for Array {array_idx + 1}:")
    print(f"{'='*60}")
    
    for rank, idx in enumerate(top_10_indices, 1):
        print(f"Rank {rank}: Param index {idx}, Score: {array_avg[idx]:.4f}, Params: {params[idx]}")
    
    results = {
        f"array_{array_idx + 1}": [
            {
                "rank": rank,
                "param_index": int(idx),
                "score": float(array_avg[idx]),
                "layer": params[idx][0],
                "learning_rate": params[idx][1],
                "smooth_weight": params[idx][2],
                "sparse_weight": params[idx][3],
                "weight_decay": params[idx][4]
            }
            for rank, idx in enumerate(top_10_indices, 1)
        ]
    }

    with open(f"/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/comaprison_best_params/new_top_params_array_{array_idx + 1}.json", "w") as f:
        json.dump(results, f, indent=2)

