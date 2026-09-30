#!/usr/bin/env python3
"""
Create multiple normalized test .pkl files using alternative region time-windows.

Relocated here from Dimensionality-and-Connectivity-TVSD/data_loader_from_raw.py
so it can run standalone from RD_analysis/preprocessing/, with only the
`core`/`data` dependencies it actually needs (trimmed copies alongside this
file - see their module docstrings for what was dropped and why). Function
bodies below are unchanged from the original.

Behavior:
- Loads test trials using DataBuilder.load_raw_data() (uses runtime.cfg -> test split).
- For each window width (narrow -> original) builds a custom REGION_WINDOWS mapping
  (keeps region centers, varies width), computes per-day Z-score (original style),
  applies normalization to full 300-sample MUA, and saves a separate .pkl.
- Does NOT mutate core.constants.REGION_WINDOWS.

Output:
- Saved pickles next to the original raw test .pkl with names:
    test_trials_normalized_winWIDTH.pkl

Usage:
  python data_loader_from_raw.py
"""
import os
import sys
from pathlib import Path
import copy
import pickle
import numpy as np
from tqdm import tqdm

from core.runtime import runtime
from core import constants
from data.databuilder import DataBuilder

# Bootstrap: this file lives 1 level under RD_analysis/ (preprocessing/), so
# add RD_analysis/ to sys.path to import the plain, top-level path_config.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import path_config

def save_pickle(data, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(data, f)
    print(f"Saved to {out_path}")

def generate_custom_region_windows(original_duration, num_splits):
    # Step 1: For each region, generate evenly spaced split points within the original window
    durations_candidate = {}
    for region, (start, end) in original_duration.items():
        split_points = np.linspace(start, end, num=num_splits, dtype=int)
        durations_candidate[region] = split_points #define split points for each region and save them (here it's still list)

    # Step 2: For each region, create pairs: (start, end) for each adjacent split point
    manipulated_durations = {}
    for region, split_points in durations_candidate.items():
        print(f"Region {region} split points: {split_points}")
        region_windows = []
        for i in range(len(split_points) - 1): #shift the split point one by one
            window = (split_points[i], split_points[i+1])
            region_windows.append(window)
        manipulated_durations[region] = region_windows

    return manipulated_durations


def generate_sliding_region_windows(original_duration, window_size, step_size):
    
    sliding_windows = {}

    for region, (region_start, region_end) in original_duration.items():
        region_windows = []
        current_start = int(region_start)
        region_end = int(region_end)
        window_size = int(window_size)
        step_size = int(step_size)

        while current_start + window_size <= region_end:
            current_end = current_start + window_size
            region_windows.append((current_start, current_end))
            current_start += step_size

        sliding_windows[region] = region_windows

    return sliding_windows



def main():
    #1. load raw MUA
    monkey_ID = "monkey_N"
    raw_path = f"{path_config.TEST_DATA_ROOT}/{monkey_ID}/test_trials_full_data_{monkey_ID}.pkl"
    out_dir = Path(f"{path_config.TEST_DATA_ROOT}/{monkey_ID}")
    raw = DataBuilder.load_raw_data(raw_path = raw_path)  # override the paths. monkeyN already dropped the 64 bad channels
    # print("shape of raw data: ", type(raw), len(raw), np.array(raw).shape, np.array(raw[0]['mua']).shape, raw[0].keys()) #3000, dict_keys(['allmat_row', 'stimulus_id', 'mua']
    
    #2. Define the original time windows for each region
    # Full peri-stimulus range - base range for the sliding-window generation
    # below (matches the existing full_sliding_window_*_baseline0-100_30_10.pkl,
    # which uses the SAME (start,end) for all 3 regions at each step, i.e. this
    # range, not the per-region evoked window).
    full_range_duration = {
        'V1': (0, 300),
        'V4': (0, 300),
        'IT': (0, 300)
    }

    #citation: "25-125ms after stimulus onset for V1, 50-150ms for V4, 75-175ms for IT"
    original_duration = {
        'V1': (125, 225),
        'V4': (150, 250),
        'IT': (175, 275)
    }

    #[Option] pre-stimulus baseline normalization reference (previously active;
    # used for the existing *_per-rep-baseline0-100_*.pkl files)
    # normalization_duration_baseline = {
    #     1: (0, 100),
    #     2: (0, 100),
    #     3: (0, 100)
    # }

    # [Active] per-ROI evoked-window normalization reference: normalize each
    # region using that SAME region's own evoked window (original_duration
    # above), instead of the shared 0-100ms pre-stimulus baseline.
    normalization_duration_baseline = {
        1: original_duration['V1'],
        2: original_duration['V4'],
        3: original_duration['IT'],
    }

    #[Option] manual windows
    # REGION_WINDOWS_LIST = [
    #     {1: (125, 225), 2: (150, 250), 3: (175, 275)}, #original
    #     {1: (120, 150), 2: (145, 175), 3: (175, 275)}, #feedforward
    #     {1: (200, 230), 2: (175, 205), 3: (175, 275)} #feedback
    # ]

    #[Option] simple split windows
    # num_splits = 5 # Number of splits for each region's duration
    # manipulated_durations = generate_custom_region_windows(original_duration, num_splits)

    REGION_WINDOWS_LIST = []

    # [Active] Original (single, non-sliding) window per ROI - the article's
    # per-ROI evoked window itself, analyzed as one fixed window (no sliding).
    REGION_WINDOWS_LIST.append({
        1: original_duration['V1'],
        2: original_duration['V4'],
        3: original_duration['IT']
    })

    #[Option] sliding window: 30ms window / 10ms step across the full 0-300ms
    # range, same (start,end) for all 3 regions at each step - matches the
    # window configuration already used for the existing
    # full_sliding_window_*_baseline0-100_30_10.pkl files.
    window_size = 30
    step_size = 10
    # manipulated_durations = generate_sliding_region_windows(full_range_duration, window_size=window_size, step_size=step_size)
    # num_splits = len(manipulated_durations['V1']) + 1
    # for idx in range(num_splits - 1):
    #     REGION_WINDOWS_LIST.append({ #simple order based conbination -> it has the length of num_splits-1
    #         1: manipulated_durations['V1'][idx],
    #         2: manipulated_durations['V4'][idx],
    #         3: manipulated_durations['IT'][idx]
    #     })

    print(f"[debug] - len(REGION_WINDOWS_LIST): {len(REGION_WINDOWS_LIST)}, {REGION_WINDOWS_LIST}")

    norm_mode = 'per-rep'
    if norm_mode == 'per-day':
        z_score_index = 2
    elif norm_mode == 'per-rep':
        z_score_index = 4
    elif norm_mode == 'per-image':
        z_score_index = 5
    
    runtime.update(monkey_name=monkey_ID, z_score_index=z_score_index) #1: ???, 2: original z-score, 3: global z-score, 4: bin-wise z-score
    cfg = runtime.cfg

    #normalize based on entire time window
    base_data_normalized = copy.deepcopy(raw)
    norm_mode_tag = norm_mode  # overridden below for 'per-rep' to record which reference window was used
    #Perform Z-scoring for each time window settings. here outputs still have temporal axis(300)
    if norm_mode == 'per-day':
        DataBuilder.build_original_zscore(base_data_normalized, region_windows={1: original_duration['V1'], 2: original_duration['V4'], 3: original_duration['IT']}, mode="exact_article", save_flag=False, output_pkl=f"{path_config.TEST_DATA_ROOT}/{monkey_ID}/inspect_data/{monkey_ID}_zscore_exact_article.pkl")
    elif norm_mode == 'per-rep':
        # Stats computed per electrode from normalization_duration_baseline above
        # (either the shared 0-100ms pre-stimulus baseline, or each region's own
        # evoked window - whichever is active above) - not from each trial's own
        # evoked window (that's build_per_image_zscore, below).
        DataBuilder.build_repetition_zscore(base_data_normalized, region_windows=normalization_duration_baseline, save_flag=False)
        _windows = set(normalization_duration_baseline.values())
        if len(_windows) == 1:
            _ref_s, _ref_e = next(iter(_windows))
            norm_mode_tag = f"{norm_mode}-baseline{_ref_s}-{_ref_e}"  # e.g. 'per-rep-baseline0-100'
        else:
            norm_mode_tag = f"{norm_mode}-evoked"  # per-ROI evoked window (V1:125-225, V4:150-250, IT:175-275)
    elif norm_mode == 'per-image':
        # THIS CALLS YOUR NEW FUNCTION!
        DataBuilder.build_per_image_zscore(base_data_normalized, region_windows=normalization_duration_baseline, save_flag=False)

    results = []
    for region_windows in REGION_WINDOWS_LIST:
        print(f"\nProcessing region windows: {region_windows}")

        data_variant = copy.deepcopy(base_data_normalized)

        #[CHECK] - 5. Convert mapping to physical channel order if needed (Monkey F) -> but maybe monkeyN also need it but after removed those 64 bad electrodes
        if getattr(cfg, "need_mapping", False):
            physical_mapping = cfg.get_mapping()
            print(f"Applying logical->physical mapping for {cfg.get_monkey_name()}, (len={len(physical_mapping)}) to z-scored MUA arrays")
            for tr in data_variant:
                # print(f"[debug] - Before mapping, trial {tr['allmat_row'][3] - 1} MUA shape: {tr['mua'].shape}")
                tr["mua"] = tr["mua"][:, physical_mapping]

        #6. Average each channel within its region-specific time window using the physical region labels
        physical_based_rois = constants.ROIS_PHYSICAL_BY_MONKEY[cfg.get_monkey_name()] #USE PHYSICAL ORDER
        # print("[debug] - Physical rois: ", physical_based_rois, np.unique(physical_based_rois)) #(1024,) [1 2 3]
        for tr in data_variant: #loop for all the trials: 30reps * 100img = 3000
            mua_full = tr["mua"]  # shape (300, 1024)
            mua_avg = np.full((tr["mua"].shape[1],), np.nan)
            for r_id, (s, e) in region_windows.items(): #for each region, use region-specific time window
                ch_indices = np.where(physical_based_rois == r_id)[0] #extract all idx of each region. Here it based on physical channel order, so both monkey must be re-organized in this format

                mua_avg[ch_indices] = mua_full[s:e, ch_indices].mean(axis=0) #average within window referring the each region-specific time
            
            # If any NaNs present in the averaged MUA, report count and exit.
            nan_count = int(np.sum(np.isnan(mua_avg)))
            if nan_count > 0:
                print(f"ERROR: NaN values found in averaged MUA for trial {tr['allmat_row'][3] - 1} with region windows {region_windows}. number of nan: {nan_count}")
                exit()

            tr["mua_mean"] = mua_avg  #save averaged mua value as new key

        print(f"data_variant: {len(data_variant)}, {np.array(data_variant[0]['mua_mean']).shape}") #3000, (1, 1024)

        #[reference] - in analysis code: ROI_data_masked = ROI_data[:, :, channel_mask] #repetition, images, electrodes
        # Build mean MUA array: (images, repetitions, channels, 1) -> correct: (repetitions, images, channels, 1)
        stimulus_ids_all = [int(tr['stimulus_id']) for tr in data_variant if 'stimulus_id' in tr] #extract all stimulus ids, shape should be 3000
        unique_ids = sorted(set(stimulus_ids_all)) #image id dictionary
        n_reps = getattr(constants, 'NUM_REPETITIONS', 30)
        n_channels = len(data_variant[0]["mua_mean"])
        print(f"n_channels: {n_channels}")
        mean_mua = np.full((n_reps, len(unique_ids), n_channels), np.nan)

        for sid in unique_ids:  # loop for 100 images individually, sorted so starting from 1
            trials_for_image = [tr for tr in data_variant if int(tr['stimulus_id']) == sid] #-> (30,)
            for each_trial in trials_for_image:
                rep_idx = int(each_trial['allmat_row'][3]) - 1  # 0-based repetition index (1-30 -> 0-29), reference: ALLMAT: [#trial_idx #train_idx #test_idx #rep #count #day]
                mean_mua[rep_idx, sid-1, :] = np.asarray(each_trial["mua_mean"]) # shape (1024,)
        
        #inspect calculated array
        nan_count = int(np.sum(np.isnan(mean_mua)))
        if nan_count > 0:
            print(f"ERROR: NaN values found in mean MUA array for region windows {region_windows}. number of nan: {nan_count}")
            exit()

        print(f"[debug] - {region_windows} - {np.array(mean_mua).shape}")
        results.append({'region_windows': region_windows, 'test_MUA_reps': mean_mua})
    
    out_dir = Path(f"{path_config.TEST_DATA_ROOT}/validated_data")

    #[Option] full sliding window output path - matches the filename pattern
    # analysis_vec_modes.toml / analysis_rdm_modes.toml's full_sliding_window
    # mode expects: full_sliding_window_monkey_{monkey}_{norm_mode}_{window_size}_{step_size}.pkl
    # (monkey_ID already contains "monkey_", e.g. "monkey_F" -> no extra "monkey_" prefix here)
    # out_path = out_dir / f"full_sliding_window_{monkey_ID}_{norm_mode_tag}_{window_size}_{step_size}.pkl"
    # [Active] no sliding window output path - matches the filename pattern
    # analysis_vec_modes.toml / analysis_rdm_modes.toml's no_window mode expects:
    # no_sliding_window_ori_window_monkey_{monkey}_{norm_mode}.pkl
    out_path = out_dir / f"no_sliding_window_ori_window_{monkey_ID}_{norm_mode_tag}.pkl"

    save_pickle(results, out_path)
    print(f"Saved all settings to {out_path}")
    print("\nAll duration variants processed.")

if __name__ == "__main__":
    main()

