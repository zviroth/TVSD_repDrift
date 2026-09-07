"""
Diagnostic script (does NOT modify any existing pipeline code).

Goal: figure out why the sliding-window PV/Tuning/RDM analysis shows strong
"significance" even in the 0-100ms pre-stimulus window, where no stimulus-
locked information should exist.

Strategy: build the pre-stimulus (0-100ms) population-vector / tuning-vector
data in THREE different ways and run the *exact same* permutation-test code
the real pipeline uses (imported, not reimplemented) on each:

  A) RAW  - straight average of raw (unnormalized, Z=1) MUA over 0-100ms,
            no baseline correction at all.
  B) PIPE - the data actually used by analysis_vec.py right now
            (test_data/monkey_F/inspect_data/sliding_norm_ori_window_monkey_F_per-rep_30_10.pkl),
            i.e. per-repetition z-scored using the EVOKED window stats.
  C) CAR  - same as A, but with a per-trial common-average reference: subtract,
            from every channel, that trial's own across-channel mean before
            anything else. This removes any shared "gain"/state signal that
            hits all electrodes equally on a given trial.

If (A) and (C) come back non-significant while (B) is significant, the
per-repetition z-scoring step is manufacturing the effect. If (A) is already
significant, the artifact is in the raw data / trial structure (e.g. slow
drift across repetitions), not in any normalization code.
"""
import sys
import pickle
import numpy as np

DIMCONN = "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Dimensionality-and-Connectivity-TVSD"
MUA_ROOT = "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/MUA_analysis"
sys.path.insert(0, DIMCONN)
sys.path.insert(0, MUA_ROOT)

from core.runtime import runtime
from core import constants
from data.databuilder import DataBuilder

from src.RD_analysis.permutation import compute_and_perm_test_vecs
from src.RD_analysis.rdm import permutation_test_on_rdm

MONKEY_ID = "monkey_F"
RAW_PATH = f"/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/test_data/{MONKEY_ID}/test_trials_full_data_{MONKEY_ID}.pkl"
PIPE_PKL = f"/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/test_data/{MONKEY_ID}/inspect_data/sliding_norm_ori_window_{MONKEY_ID}_per-rep_30_10.pkl"
RELIAB_MAT = "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/TVSD/monkeyF/THINGS_normMUA_F.mat"
TOML_PATH = f"{MUA_ROOT}/src/train/config/config.toml"

BASELINE_START, BASELINE_END = 0, 100  # pre-stimulus window, per user description
N_REPS = 30
N_IMAGES = 100
RELIAB_THRESHOLD = 0.3


def build_mean_mua(raw_trials, physical_mapping, start, end, car=False):
    """Reproduce the loader's averaging step on raw (unnormalized) trials.
    Returns (n_reps, n_images, n_channels) array in PHYSICAL channel order."""
    mean_mua = np.full((N_REPS, N_IMAGES, constants.NUM_CHANNELS), np.nan, dtype=np.float32)
    for tr in raw_trials:
        mua = tr["mua"][start:end, :].mean(axis=0)  # (1024,) logical order
        mua = mua[physical_mapping]  # -> physical order, same as loader does
        if car:
            mua = mua - mua.mean()
        rep_idx = int(tr["allmat_row"][3]) - 1
        sid = int(tr["stimulus_id"]) - 1
        mean_mua[rep_idx, sid, :] = mua
    nan_count = int(np.sum(np.isnan(mean_mua)))
    if nan_count:
        print(f"[WARN] {nan_count} NaNs in built array")
    return mean_mua


def get_channel_mask(roi, reliab, monkey_id="F"):
    import toml
    cfg = toml.load(TOML_PATH)
    s, e = cfg[f"map_{monkey_id}"][roi]
    reliab_roi = reliab[:, s - 1:e]
    mean_reliab = np.mean(reliab_roi, axis=0)
    mask = mean_reliab >= RELIAB_THRESHOLD
    if monkey_id == "N" and roi == "V1":
        mask[0:64] = False
    return s - 1, e, mask


def run_perm_tests(roi_data_masked, label):
    n_images, n_reps, n_neurons = roi_data_masked.shape
    pv_stat, pv_p, _, tv_stat, tv_p, _, _, _ = compute_and_perm_test_vecs(
        roi_data_masked, corr_mode="Pearson", n_permutations=1000, stat_mode="slope",
        show_progress=False,
    )
    print(f"  [{label}] PV  slope={pv_stat: .5f} p={pv_p:.4g}   (n_images={n_images}, n_reps={n_reps}, n_neurons={n_neurons})")
    print(f"  [{label}] TV  slope={tv_stat: .5f} p={tv_p:.4g}")
    return pv_stat, pv_p, tv_stat, tv_p


def main():
    runtime.update(monkey_name=MONKEY_ID, z_score_index=4)
    cfg = runtime.cfg
    physical_mapping = cfg.get_mapping()

    print("Loading raw (Z=1, unnormalized) trials ...")
    raw = DataBuilder.load_raw_data(raw_path=RAW_PATH)
    print(f"  n_trials={len(raw)}  mua shape={np.asarray(raw[0]['mua']).shape}")

    print("\nBuilding (A) RAW baseline-averaged array ...")
    mean_mua_raw = build_mean_mua(raw, physical_mapping, BASELINE_START, BASELINE_END, car=False)

    print("Building (C) CAR (common-average-referenced) baseline array ...")
    mean_mua_car = build_mean_mua(raw, physical_mapping, BASELINE_START, BASELINE_END, car=True)

    print("\nLoading (B) PIPE - currently-used per-rep z-scored baseline pkl ...")
    with open(PIPE_PKL, "rb") as f:
        pipe_data = pickle.load(f)
    # windows 0..7 cover (0,30)...(70,100); use window 7 = (70,100), closest to onset,
    # and also window 0 = (0,30), farthest from onset, for comparison.
    pipe_by_window = {d["region_windows"][1]: d["test_MUA_reps"] for d in pipe_data}  # keyed by (start,end)

    import scipy.io as sio
    try:
        from src.train.dataset.load_mat import load_mat_file
        reliab = load_mat_file(RELIAB_MAT)["reliab"]
    except Exception as e:
        print(f"[WARN] could not load reliab via load_mat_file ({e}), trying scipy directly")
        reliab = sio.loadmat(RELIAB_MAT, simplify_cells=True)["reliab"]
    print(f"reliab shape: {np.asarray(reliab).shape}")

    for roi in ["V1", "V4", "IT"]:
        s, e, mask = get_channel_mask(roi, reliab)
        print(f"\n=== ROI {roi}  (channels {s}:{e}, {mask.sum()}/{len(mask)} reliable) ===")

        # (A) RAW
        roi_raw = mean_mua_raw[:, :, s:e][:, :, mask]          # (rep, img, ch)
        roi_raw = np.swapaxes(roi_raw, 0, 1)                    # (img, rep, ch)
        run_perm_tests(roi_raw, "A-RAW      0-100ms")

        # (C) CAR
        roi_car = mean_mua_car[:, :, s:e][:, :, mask]
        roi_car = np.swapaxes(roi_car, 0, 1)
        run_perm_tests(roi_car, "C-CAR      0-100ms")

        # (B) PIPE, window (70,100) - closest to onset
        pv_key = (70, 100)
        pipe_arr = pipe_by_window[pv_key][:, :, s:e][:, :, mask]  # (rep, img, ch)
        pipe_arr = np.swapaxes(pipe_arr, 0, 1)
        run_perm_tests(pipe_arr, "B-PIPE     70-100ms")

        # (B) PIPE, window (0,30) - farthest from onset, for comparison
        pv_key2 = (0, 30)
        pipe_arr2 = pipe_by_window[pv_key2][:, :, s:e][:, :, mask]
        pipe_arr2 = np.swapaxes(pipe_arr2, 0, 1)
        run_perm_tests(pipe_arr2, "B-PIPE     0-30ms  ")


if __name__ == "__main__":
    main()
