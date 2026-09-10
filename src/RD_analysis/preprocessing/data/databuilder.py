"""
DataBuilder needed by data_loader_from_raw.py, trimmed from
Dimensionality-and-Connectivity-TVSD/data/databuilder.py to the methods
data_loader_from_raw.py actually calls (load_raw_data, and the three
norm_mode branches: build_original_zscore='per-day',
build_repetition_zscore='per-rep', build_per_image_zscore='per-image').

Dropped vs. the original: build_if_missing() (never called directly; pulled
in train-mode branching), build_global_zscore() (no norm_mode in
data_loader_from_raw.py selects it), and the entire TrainDataBuilder class
(train-mode HDF5 building - unrelated to either target script). See the
original file if you need those back.
"""
from core.runtime import runtime
import numpy as np
import pickle
from collections import defaultdict
import pandas as pd
from tqdm import tqdm
from core import constants


class DataBuilder:
    @staticmethod
    def load_raw_data(raw_path=None):
        """Loads the raw test trials from Z=1"""
        if raw_path is None:
            raw_path = constants.BASE_DIR / runtime.cfg.get_monkey_name() / "1_without_z_score" / "test_trials_full_data.pkl"

        print(f"[loading] raw data from: {raw_path}")
        with open(raw_path, "rb") as f:
            return pickle.load(f)

    @staticmethod
    def build_original_zscore(raw_data, region_windows=None, save_flag=True, mode='exact_article', output_pkl=None, output_csv=None):
        """
        Build Z-score per electrode using region-specific time windows, fully via CONFIG.

        Modes:
        - 'preserve_time': (Legacy) Calculates variance on the raw, flattened time points.
        - 'exact_article': Calculates variance on the time-averaged scalars.

        Both modes save:
        tr["mua"] -> The normalized (300, 1024) time-series
        tr["scalar_mua"] -> The normalized (1024,) time-collapsed array
        """
        print(f"[running] original Z-score normalization (Mode: {mode})...")

        cfg = runtime.cfg

        region_map = constants.REGION_ID_TO_NAME
        if region_windows is None:
            region_windows = constants.REGION_WINDOWS
        rois = cfg.get_rois()

        day_groups = defaultdict(list)
        for tr in raw_data:
            day_groups[tr["day_id"]].append(tr) #-> re-organize data: dict: {day_id(1-4): all tr data}

        stats = []
        for day, trials in tqdm(day_groups.items(), desc=f"Normalizing days ({mode})"):
            data = np.stack([t["mua"] for t in trials], axis=1)  # (300(mua samples), n_trials, 1024)
            zdata = np.empty_like(data, dtype=np.float32)
            zdata_scalar = np.zeros((len(trials), data.shape[2]), dtype=np.float32)

            print(f"debug each shapes: {day},{np.array(trials).shape}, data: {data.shape}, zdata: {zdata.shape}")

            for ch in range(data.shape[2]): #for each channel calculate normalized mua values and meta data
                region_id = rois[ch]
                start, end = region_windows[region_id]

                if mode == 'preserve_time':
                    vals = data[start:end, :, ch].reshape(-1) #(splitted_num_samples, n_trials) -> flattened
                    mu, std = vals.mean(), vals.std() #calculate statistics within the window
                    std = 1.0 if std == 0 else std

                    #here normalization happen before clipping
                    zdata[:, :, ch] = (data[:, :, ch] - mu) / std

                    # Store scalar version: time-average of the NORMALIZED trace within window
                    zdata_scalar[:, ch] = zdata[start:end, :, ch].mean(axis=0)

                elif mode == 'exact_article':
                    # MATLAB LOGIC REVEALED:
                    # data shape is (Time, Trials, Channels) -> (300, n_trials, 1024)

                    # 1. Slice the time window for this channel across all trials
                    window_slice = data[start:end, :, ch] # Shape: (window_len, n_trials)

                    # 2. Compute Mean and SD across ALL elements simultaneously (flattened)
                    # This matches MATLAB's nanmean(..., 'all') and nanstd(..., 'all')
                    mu = window_slice.mean()
                    std = window_slice.std()

                    # 3. Create the time-averaged scalar for each trial
                    # Average across Time (axis 0) -> matches MATLAB's nanmean(..., 2)
                    raw_scalars = window_slice.mean(axis=0) # Shape: (n_trials,)

                    # 4. Normalize the scalars using the FLATTENED stats
                    zdata_scalar[:, ch] = (raw_scalars - mu) / std

                    # 5. (Optional but helpful) Apply the same stats to the full time-series
                    # so your sliding window script still functions on this scale
                    zdata[:, :, ch] = (data[:, :, ch] - mu) / std

                else:
                    raise ValueError(f"Unknown mode provided: {mode}")

                stats.append({
                    "day": day,
                    "electrode": ch,
                    "region": region_map[region_id],
                    "mean": mu,
                    "std": std
                })

            for i, tr in enumerate(trials):
                tr["mua"] = zdata[:, i, :] #returning the normalized but not averaged time course
                tr["scalar_mua"] = zdata_scalar[i, :] #returning the collapsed scalar data

        if save_flag:
            with open(output_pkl, "wb") as f:
                pickle.dump(raw_data, f)

        print(f"[saved] normalized data -> {output_pkl}")

    @staticmethod
    def build_repetition_zscore(raw_data, region_windows=None, save_flag=True):
        """Repetition-wise Z-score normalization using CONFIG (per electrode x repetition)."""
        print("[running] repetition-wise Z-score normalization...")

        cfg = runtime.cfg

        region_map = constants.REGION_ID_TO_NAME
        if region_windows is None:
            region_windows = constants.REGION_WINDOWS
        rois = cfg.get_rois()

        output_pkl = cfg.get_main_data_file_path()
        output_csv = output_pkl.with_name("zscore_stats_by_electrode_repeat.csv")

        NUM_REPS = constants.NUM_REPETITIONS
        rep_groups = {r: [] for r in range(NUM_REPS)}
        for tr in raw_data:
            rep = int(tr["allmat_row"][3]) - 1
            rep_groups[rep].append(tr)

        stats = []
        print("[normalizing] by electrode x repetition using region-specific window:")
        for rep, trials in tqdm(rep_groups.items()):
            if not trials:
                continue

            data = np.stack([t["mua"] for t in trials], axis=1).astype(np.float32)  # (300, n_trials, 1024)
            zdata = np.empty_like(data, dtype=np.float32)

            print(f"each shapes: {rep}, {rois.shape}, {np.array(trials).shape}, data: {data.shape}, zdata: {zdata.shape}")
            for ch in range(data.shape[2]):
                region_id = rois[ch]
                start, end = region_windows[region_id]
                vals = data[start:end, :, ch].reshape(-1)
                mu, std = vals.mean(), vals.std()
                std = 1.0 if std == 0 else std

                zdata[:, :, ch] = (data[:, :, ch] - mu) / std
                stats.append({
                    "repetition": rep,
                    "electrode": ch,
                    "region": region_map[region_id],
                    "mean": mu,
                    "std": std
                })

            for i, tr in enumerate(trials):
                tr["mua"] = zdata[:, i, :]

        if save_flag:
            with open(output_pkl, "wb") as f:
                pickle.dump(raw_data, f)
            pd.DataFrame(stats).to_csv(output_csv, index=False)

        print(f"[saved] repetition-wise normalized data -> {output_pkl.name}")
        print(f"[saved] per-electrode repetition stats -> {output_csv.name}")

    @staticmethod
    def build_per_image_zscore(raw_data, region_windows=None, save_flag=True):
        """Trial-by-trial (per-image) Z-score normalization using a specific baseline window."""
        print("[running] per-image (trial-by-trial) Z-score normalization...")

        cfg = runtime.cfg

        if region_windows is None:
            region_windows = constants.REGION_WINDOWS
        rois = cfg.get_rois()

        output_pkl = cfg.get_main_data_file_path()

        print("[normalizing] each individual trial by its own baseline...")

        for i, tr in enumerate(tqdm(raw_data, desc="Per-image normalization")):
            # Extract the raw MUA array for this trial (Shape: 300, 1024)
            mua_array = tr["mua"].astype(np.float32)
            zdata = np.empty_like(mua_array)

            for ch in range(mua_array.shape[1]):
                region_id = rois[ch]
                start, end = region_windows[region_id]

                # 1. Extract the baseline window for THIS specific trial and electrode
                vals = mua_array[start:end, ch]

                # 2. Calculate trial-specific mean and std
                mu = vals.mean()
                std = vals.std()
                std = 1.0 if std == 0 else std

                # 3. Z-score the entire 300ms using this trial's baseline stats
                zdata[:, ch] = (mua_array[:, ch] - mu) / std

            # Replace the trial's raw data with the newly normalized data
            tr["mua"] = zdata

        if save_flag:
            with open(output_pkl, "wb") as f:
                pickle.dump(raw_data, f)
            # Note: We intentionally skip saving the stats to a CSV here.
            # Saving stats for every single image (3,000 trials * 1,024 electrodes)
            # would create a massive 3-million-row CSV file that slows down your system.

        print(f"[saved] per-image normalized data -> {output_pkl.name}")
