import os
import h5py
import pickle
import numpy as np

import torch
from torchvision import datasets, transforms
import sys
import toml
import random
try:
    # when imported as package: dataset.check_signal
    from .load_mat import load_mat_file
except ImportError:
    # when executed directly: python dataset/check_signal.py
    from load_mat import load_mat_file

import matplotlib.pyplot as plt
import logging
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

def get_good_neurons(monkey_ID, ROI=None, reliab_threshold=0.3, data_path=None, toml_path='/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/MUA_analysis/src/train/config/config.toml'):

    # Load all normalized data
    all_data = load_mat_file(data_path)
    logger.info(f"Loaded data from {data_path}. Keys: {list(all_data.keys())}, with threshold: {reliab_threshold}. Given monkey ID: {monkey_ID}")

    # Get reliability threshold for the specified ROI
    if ROI is not None:
        cfg = toml.load(toml_path)
        index_start, index_end = cfg[f"map_{monkey_ID}"][ROI]
        reliab = all_data['reliab'][:, index_start-1:index_end]

        logger.info(f"data of ROI:{ROI} are from {index_start} to {index_end}. sliced data: {reliab.shape}")
        logger.info(f"[debug] - all_data['reliab']: {all_data['reliab'].shape, reliab.shape}")
        #((435, 1024), (435, 320))
    else:
        reliab = all_data['reliab']

    mean_reliab = np.mean(reliab, axis=0)  # shape: (n_neurons,)
    logger.info(f"Calculated mean reliability across pairs. Shape: {mean_reliab.shape}")

    channel_mask = mean_reliab >= reliab_threshold
    logger.info(f"sum of electrodes above {reliab_threshold}: {np.sum(channel_mask)}")

    return mean_reliab, channel_mask

def mean_reliability_by_array(
    monkey_ID,
    ROI="IT",
    data_path=None,
    toml_path="/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/MUA_analysis/src/train/config/config.toml",
    array_size=64,
    reliab_threshold=0.3,
):
    """
    Calculate mean reliability for each array in a ROI.
    Arrays are contiguous electrode blocks (default 64 channels per array).

    Returns:
        list[dict]: [{"array_id": 1, "start_ch": ..., "end_ch": ..., "n_channels": ..., "mean_reliability": ...}, ...]
    """
    if ROI is None:
        raise ValueError("ROI must be provided (e.g., 'IT').")
    if array_size <= 0:
        raise ValueError("array_size must be > 0.")

    cfg = toml.load(toml_path)
    index_start, index_end = cfg[f"map_{monkey_ID}"][ROI]

    all_data = load_mat_file(data_path)
    if "reliab" not in all_data:
        raise KeyError(f"'reliab' not found in data. Keys: {list(all_data.keys())}")

    # reliab shape is expected (pairs, channels)
    reliab_roi = all_data["reliab"][:, index_start - 1:index_end]
    mean_reliab_per_ch = np.mean(reliab_roi, axis=0)

    out = []
    n_channels = mean_reliab_per_ch.shape[0]
    for i, s in enumerate(range(0, n_channels, array_size), start=1):
        e = min(s + array_size, n_channels)
        arr_vals = mean_reliab_per_ch[s:e]
        reliable_vals = arr_vals[arr_vals >= reliab_threshold]
        out.append({
            "array_id": i,
            "start_ch": int(index_start + s),
            "end_ch": int(index_start + e - 1),
            "n_channels": int(e - s),
            "mean_reliability": float(np.mean(arr_vals)),
            "n_reliable_channels": int(reliable_vals.size),
            "mean_reliability_reliable_only": float(np.mean(reliable_vals)) if reliable_vals.size > 0 else float("nan"),
        })
    return out

def _to_1d_per_channel(x, name="metric"):
    """
    Convert various TVSD metric shapes into a 1D array (#channels,).
    Supported:
      - (days, channels): returns mean across days
      - (pairs, channels): returns mean across pairs (e.g., reliab has 435 pairs)
      - (channels, 1) or (channels,): returns squeezed
      - (1, channels): returns squeezed
    """
    x = np.asarray(x)

    if x.ndim == 1:
        return x

    if x.ndim == 2:
        # (channels, 1)
        if x.shape[1] == 1:
            return x[:, 0]
        # (1, channels)
        if x.shape[0] == 1:
            return x[0, :]

        # return x.max(axis=0)
        return x.mean(axis=0)

    raise ValueError(f"{name}: unsupported shape {x.shape}")

def plot_metric_bar(metric, title, threshold=None, figsize=(14, 4), ymax=None):

    y = _to_1d_per_channel(metric, name=title)
    x = np.arange(len(y))

    plt.figure(figsize=figsize)
    plt.bar(x, y)
    plt.xlabel("Channel")
    plt.ylabel(title)

    if threshold is not None:
        plt.axhline(threshold, linestyle="--", color="red")
        plt.text(x[0], threshold, f" threshold={threshold}", va="bottom")

    if ymax is not None:
        plt.ylim(0, ymax)

    plt.title(title)
    plt.tight_layout()
    # plt.show()
    plt.savefig(f"/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/signal_quality/{title.replace(' ', '_')}.png")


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

# #retrieve settings
# toml_path = "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/MUA_analysis/src/train/config/config.toml"
# base_path = '/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis'
# cfg = toml.load(toml_path)
# MONKEY_ID = 'F'

# #load all normalized data
# data = load_mat_file('/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/TVSD/monkeyF/THINGS_normMUA.mat')
# get_good_neurons(data=data['train_MUA'], ROI='V1', reliab_threshold=0.3)
# # print(data.keys())


# train_SNR = data['SNR']
# train_SNR_max = data['SNR_max']
# train_reliab = data['reliab']
# train_oracle = data['oracle']
# n_neurons = train_SNR.shape[1]
# print(f"train data shape: {train_SNR.shape}, {train_reliab.shape}, {train_oracle.shape}, {train_SNR_max.shape}") #(4, 320), (435, 320), (1024, 1)

# #extract test data from specific ROI
# test_SNR = data['SNR']
# test_SNR_max = data['SNR_max']
# test_reliab = data['reliab']
# test_oracle = data['oracle']
# print(f"test data shape: {test_SNR.shape}, {test_reliab.shape}, {test_oracle.shape}") #(4, 320), (435, 320), (1024, 1)
# thresholds = {"SNR": 2.0, "reliab": 0.3, "oracle": 0.2}

# plot_metric_bar(train_SNR,
#                     title=f"train: SNR (mean across days)",
#                     threshold=thresholds.get("SNR", None))
# plot_metric_bar(train_SNR_max,
#                     title=f"train: SNR_max (mean across days)",
#                     threshold=thresholds.get("SNR", None))
# plot_metric_bar(train_reliab,
#                     title=f"train: reliability (mean across 435 pairs)",
#                     threshold=thresholds.get("reliab", None))
# plot_metric_bar(train_oracle,
#                     title=f"train: oracle (per channel)",
#                     threshold=thresholds.get("oracle", None))

# plot_metric_bar(test_SNR,
#                     title=f"test: SNR (mean across days)",
#                     threshold=thresholds.get("SNR", None))
# plot_metric_bar(test_SNR_max,
#                     title=f"test: SNR_max (mean across days)",
#                     threshold=thresholds.get("SNR", None))
# plot_metric_bar(test_reliab,
#                     title=f"test: reliability (mean across 435 pairs)",
#                     threshold=thresholds.get("reliab", None))
# plot_metric_bar(test_oracle,
#                     title=f"test: oracle (per channel)",
#                     threshold=thresholds.get("oracle", None))

# if __name__ == "__main__":
#     MONKEY_ID = "F"
#     ROI = "IT"
#     ARRAY_SIZE = 64
#     RELIAB_THRESHOLD = 0.3
#     TOML_PATH = "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/MUA_analysis/src/train/config/config.toml"
#     DATA_PATH = "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/TVSD/monkeyF/THINGS_normMUA_F.mat"

#     rows = mean_reliability_by_array(
#         monkey_ID=MONKEY_ID,
#         ROI=ROI,
#         data_path=DATA_PATH,
#         toml_path=TOML_PATH,
#         array_size=ARRAY_SIZE,
#         reliab_threshold=RELIAB_THRESHOLD,
#     )

#     print(f"monkey={MONKEY_ID} roi={ROI} data_path={DATA_PATH}")
#     print("-" * 80)
#     for r in rows:
#         print(
#             f"array {r['array_id']:>2}: ch[{r['start_ch']}-{r['end_ch']}] "
#             f"(n={r['n_channels']:>2}, reliable={r['n_reliable_channels']:>2}) "
#             f"mean_all={r['mean_reliability']:.6f} "
#             f"mean_reliable_only={r['mean_reliability_reliable_only']:.6f}"
#         )
#     print("-" * 80)
#     print(f"overall mean of array means: {np.mean([r['mean_reliability'] for r in rows]):.6f}")
#     print(
#         f"overall mean (reliable only, threshold={RELIAB_THRESHOLD}): "
#         f"{np.nanmean([r['mean_reliability_reliable_only'] for r in rows]):.6f}"
#     )
