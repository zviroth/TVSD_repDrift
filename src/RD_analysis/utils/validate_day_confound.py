"""
Diagnostic (read-only, does not touch existing pipeline code).

Follow-up to validate_prestim_artifact.py. That script showed the "PV/TV get
less correlated as repetition-gap grows" effect is already fully present in
completely RAW, unnormalized 0-100ms (pre-stimulus) MUA - so it's not created
by any z-scoring/normalization/permutation-test code.

This script tests the specific mechanism: repetition index is monotonically
confounded with recording day (verified: rep 0-4 -> day1, ..., rep 25-29 ->
day4). So "repetition gap" is largely a proxy for "elapsed days", and MUA
amplitude/relative-channel-profile drift across days (electrode
impedance/positioning changes between chronic-array recording sessions) is a
well known, purely instrumental phenomenon with nothing to do with stimulus
processing. If that's really what's driving the effect, PV correlation
should be systematically HIGHER for same-day repetition pairs than for
different-day pairs even after matching (or ignoring) the numeric gap size,
and the "decline with gap" should look like day-boundary steps, not a smooth
stimulus-representation drift.
"""
import os
import sys
import pickle
import numpy as np

# Bootstrap: this file lives 1 level under RD_analysis/ (utils/), so add
# RD_analysis/ to sys.path to import the plain, top-level path_config.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import path_config

DIMCONN = path_config.DIMCONN_ROOT
MUA_ROOT = path_config.MUA_ANALYSIS_ROOT
sys.path.insert(0, DIMCONN)
sys.path.insert(0, MUA_ROOT)

from core.runtime import runtime
from core import constants
from data.databuilder import DataBuilder
from src.RD_analysis.permutation import _build_pv_tuning_matrices, _upper_triangle_excluding_diag

MONKEY_ID = "monkey_F"
RAW_PATH = f"{path_config.TEST_DATA_ROOT}/{MONKEY_ID}/test_trials_full_data_{MONKEY_ID}.pkl"
TOML_PATH = path_config.CHANNEL_MAP_TOML_PATH
RELIAB_MAT = f"{path_config.TVSD_ROOT}/monkeyF/THINGS_normMUA_F.mat"
BASELINE_START, BASELINE_END = 0, 100
N_REPS, N_IMAGES = 30, 100


def main():
    runtime.update(monkey_name=MONKEY_ID, z_score_index=4)
    cfg = runtime.cfg
    physical_mapping = cfg.get_mapping()

    with open(RAW_PATH, "rb") as f:
        raw = pickle.load(f)

    mean_mua = np.full((N_REPS, N_IMAGES, constants.NUM_CHANNELS), np.nan, dtype=np.float32)
    rep_to_day = np.full(N_REPS, -1, dtype=int)
    for tr in raw:
        mua = tr["mua"][BASELINE_START:BASELINE_END, :].mean(axis=0)
        mua = mua[physical_mapping]
        rep_idx = int(tr["allmat_row"][3]) - 1
        sid = int(tr["stimulus_id"]) - 1
        mean_mua[rep_idx, sid, :] = mua
        rep_to_day[rep_idx] = tr["day_id"]  # majority day for that rep (fine for this diagnostic)

    print("rep -> day:", list(enumerate(rep_to_day)))

    import toml
    tcfg = toml.load(TOML_PATH)
    s, e = tcfg["map_F"]["V1"]
    s, e = s - 1, e

    from src.train.dataset.load_mat import load_mat_file
    reliab = load_mat_file(RELIAB_MAT)["reliab"]
    mean_reliab = np.mean(reliab[:, s:e], axis=0)
    mask = mean_reliab >= 0.3

    roi_data = mean_mua[:, :, s:e][:, :, mask]  # (rep, img, ch)
    roi_data = np.swapaxes(roi_data, 0, 1)      # (img, rep, ch)

    pv_mat, tuning_mat = _build_pv_tuning_matrices(roi_data, corr_mode="Pearson")

    # Build gap matrix and same-day matrix
    idx = np.arange(N_REPS)
    gap_mat = np.abs(idx[:, None] - idx[None, :])
    same_day = (rep_to_day[:, None] == rep_to_day[None, :])

    gaps = _upper_triangle_excluding_diag(gap_mat)
    same = _upper_triangle_excluding_diag(same_day.astype(int))
    pv_vals = _upper_triangle_excluding_diag(pv_mat)

    print(f"\nV1, raw unnormalized 0-100ms pre-stimulus PV correlation:")
    print(f"  Same-day pairs   (n={np.sum(same==1):4d}): mean PV corr = {np.nanmean(pv_vals[same==1]):.4f}")
    print(f"  Diff-day pairs   (n={np.sum(same==0):4d}): mean PV corr = {np.nanmean(pv_vals[same==0]):.4f}")

    # Now match on gap size to isolate the "same-day" effect from pure gap-size effect
    print("\n  Gap-matched breakdown (gap, same-day mean, diff-day mean, n_same, n_diff):")
    for g in sorted(set(gaps.tolist())):
        m = gaps == g
        s_mask = m & (same == 1)
        d_mask = m & (same == 0)
        if s_mask.sum() > 0 and d_mask.sum() > 0:
            print(f"    gap={g:2.0f}  same_day_mean={np.nanmean(pv_vals[s_mask]): .4f} (n={s_mask.sum():3d})   "
                  f"diff_day_mean={np.nanmean(pv_vals[d_mask]): .4f} (n={d_mask.sum():3d})")

    # Simple linear regression of PV corr on gap, WITHIN same-day pairs only
    from scipy.stats import linregress
    same_gaps = gaps[same == 1]
    same_pv = pv_vals[same == 1]
    fin = np.isfinite(same_gaps) & np.isfinite(same_pv)
    res_same = linregress(same_gaps[fin], same_pv[fin])
    print(f"\n  WITHIN-day only: slope={res_same.slope:.5f}, p={res_same.pvalue:.4g}, n={fin.sum()}")

    all_fin = np.isfinite(gaps) & np.isfinite(pv_vals)
    res_all = linregress(gaps[all_fin], pv_vals[all_fin])
    print(f"  ALL pairs (current pipeline logic): slope={res_all.slope:.5f}, p={res_all.pvalue:.4g}, n={all_fin.sum()}")


if __name__ == "__main__":
    main()
