"""
Diagnostic (read-only, does not touch existing pipeline code).

Tests whether DataBuilder.build_per_image_zscore (Dimensionality-and-
Connectivity-TVSD/data/databuilder.py) leaks stimulus information into the
pre-stimulus baseline. That function computes each TRIAL's own mean/std from
ITS OWN post-stimulus "evoked" window, then uses that same mu/std to
normalize the trial's entire 300ms trace, baseline included. Since repeated
presentations of the same image tend to produce correlated evoked-response
magnitudes, this ties each trial's own image-driven response size into the
normalization constant subtracted from its own pre-stimulus samples - i.e.
information leaks from the evoked window into the "baseline" via the
trial's own normalization constant, per trial (not diluted across a block
like build_repetition_zscore).

This script reproduces that normalization from raw (Z=1) data restricted to
the 0-100ms pre-stimulus window, and runs the exact PV/TV/RDM permutation
tests the real pipeline uses (imported, not reimplemented).
"""
import sys, pickle
import numpy as np
sys.path.insert(0, "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Dimensionality-and-Connectivity-TVSD")
sys.path.insert(0, "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/MUA_analysis")
from core.runtime import runtime
from core import constants
from src.RD_analysis.rdm import permutation_test_on_rdm
from src.RD_analysis.permutation import compute_and_perm_test_vecs
import toml
from src.train.dataset.load_mat import load_mat_file

runtime.update(monkey_name="monkey_F", z_score_index=4)
cfg = runtime.cfg
physical_mapping = cfg.get_mapping()

with open("/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/test_data/monkey_F/test_trials_full_data_monkey_F.pkl","rb") as f:
    raw = pickle.load(f)

# Replicate build_per_image_zscore exactly: per-trial mu/std from EACH channel's own
# region-specific EVOKED window (normalization_duration in data_loader_from_raw.py),
# applied to normalize that same trial's full 300ms trace (baseline included).
rois_logical = cfg.get_rois()  # region_id per LOGICAL channel (0=none? 1/2/3)
region_windows = {1: (125, 225), 2: (150, 250), 3: (175, 275)}  # normalization_duration from data_loader_from_raw.py

mean_mua_perimage = np.full((30, 100, 1024), np.nan, dtype=np.float32)
for tr in raw:
    mua = tr["mua"].astype(np.float32)  # (300, 1024) logical order
    zdata_baseline = np.empty(1024, dtype=np.float32)
    for ch in range(1024):
        region_id = rois_logical[ch]
        s, e = region_windows[region_id]
        vals = mua[s:e, ch]
        mu, std = vals.mean(), vals.std()
        std = 1.0 if std == 0 else std
        zdata_baseline[ch] = (mua[0:100, ch].mean() - mu) / std  # baseline (0-100ms) avg, per-image normalized
    zdata_baseline = zdata_baseline[physical_mapping]
    rep = int(tr['allmat_row'][3]) - 1
    sid = int(tr['stimulus_id']) - 1
    mean_mua_perimage[rep, sid, :] = zdata_baseline
del raw

tcfg = toml.load("/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/MUA_analysis/src/train/config/config.toml")
reliab = load_mat_file("/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/TVSD/monkeyF/THINGS_normMUA_F.mat")["reliab"]

print("=== PER-IMAGE normalized (trial's own evoked-window mu/std) pre-stim (0-100ms) ===", flush=True)
for roi in ["V1","V4","IT"]:
    s,e = tcfg["map_F"][roi]; s -= 1
    mask = np.mean(reliab[:, s:e], axis=0) >= 0.3
    roi_data = np.swapaxes(mean_mua_perimage[:,:,s:e][:,:,mask], 0, 1)  # (img, rep, ch)

    pv_stat, pv_p, _, tv_stat, tv_p, _, _, _ = compute_and_perm_test_vecs(
        roi_data, corr_mode="Pearson", n_permutations=500, stat_mode="slope", show_progress=False)
    print(f"  {roi}  PV slope={pv_stat:.5f} p={pv_p:.4g}   TV slope={tv_stat:.5f} p={tv_p:.4g}", flush=True)

    rdm_stat, rdm_p, _ = permutation_test_on_rdm(roi_data, n_permutations=500, rdm_metric="Pearson", rdm_compare_mode="Spearman", stat_mode="slope", show_progress=False)
    print(f"  {roi}  RDM slope={rdm_stat:.5f} p={rdm_p:.4g}", flush=True)
print("DONE", flush=True)
