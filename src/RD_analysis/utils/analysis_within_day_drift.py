"""
Within-day PV / Tuning-vector / RDM drift analysis.

Repetition index is confounded with recording day (e.g. for monkey F, rep 0-4
is day 1, rep 25-29 is day 4), so any "does representational stability decay
with repetition gap" test run across ALL repetition pairs is partly just
detecting day-to-day recording drift, not stimulus-representation drift. This
script restricts the exact same PV/TV/RDM permutation-test pipeline (imported
from permutation.py / rdm.py, unmodified) to repetition pairs drawn from a
SINGLE recording day at a time, so cross-day jumps can never contribute.

Day boundaries don't fall on the same global repetition index for every
image (a handful of repetition indices are "mixed": e.g. at global rep=12,
99 of the 100 images were recorded on day 2 but 1 image was actually
recorded on day 3). Two inclusion modes (MODES) handle this and are both run,
so their effect on significance can be compared directly:
  - 'strict':     a repetition index is kept ONLY IF ALL 100 images were
                  recorded on that day at that index - unambiguous, fully
                  rectangular, no NaNs, seam reps dropped entirely.
  - 'inclusive':  a repetition index is kept if AT LEAST ONE image was
                  recorded on that day; images belonging to a different day
                  are left NaN. Nothing is dropped.
plot_mode_comparison() scatter-plots strict-vs-inclusive p-values directly.

Two data sources are compared, both derived from the SAME raw (Z=1) load so
no separately-generated file needs to be kept in sync:
  - 'raw':             completely unnormalized MUA.
  - 'per-rep-baseline': DataBuilder.build_repetition_zscore (unmodified,
                        imported) applied with region_windows = the
                        0-100ms pre-stimulus baseline, pooled over the
                        block's 100 images - the same normalization now
                        used by data_loader_from_raw.py.

Two analyses, kept as separate functions in this file:
  - run_single_window_analysis(): the whole 0-100ms pre-stimulus block
    averaged as one value per trial (matches the original version of this
    script).
  - run_sliding_window_analysis(): the same within-day restriction applied
    separately to each 30ms/10ms-step sliding sub-window inside 0-100ms
    (0-30, 10-40, ..., 70-100), matching the real pipeline's sliding-window
    design.

A third analysis, run_per_grid_analysis(), applies the same within-day test
separately to each 64-channel electrode grid (the array unit already used
elsewhere in this codebase) instead of pooling a whole ROI, to test whether
drift is localized to specific physical arrays (consistent with e.g. one
probe shifting in tissue) rather than spread uniformly across a region -
and saves a bar-chart plot of per-grid significance.

All three analyses print AND SAVE ("the final rep data used") the exact
repetition indices and (images, reps, channels) array that went into each
test, plus PNG plots (per_grid_PV_significance.png,
single/sliding_window_mode_comparison.png) under OUT_DIR.

Run (from the MUA_analysis/ directory): python -m src.RD_analysis.utils.analysis_within_day_drift
"""
import sys
import os
import copy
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
MONKEY_LETTER = "F"
RAW_PATH = f"/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/test_data/{MONKEY_ID}/test_trials_full_data_{MONKEY_ID}.pkl"
RELIAB_MAT = "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/TVSD/monkeyF/THINGS_normMUA_F.mat"
TOML_PATH = f"{MUA_ROOT}/src/train/config/config.toml"
OUT_DIR = "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/within_day_drift"

N_REPS, N_IMAGES = 30, 100
RELIAB_THRESHOLD = 0.3
N_PERMUTATIONS = 1000

SINGLE_WINDOW = (0, 100)                       # whole pre-stimulus block
SLIDE_SIZE, SLIDE_STEP, SLIDE_RANGE = 30, 10, (0, 100)  # matches data_loader_from_raw.py's sliding setup

# Same reference window data_loader_from_raw.py's 'per-rep' branch now uses -
# defined locally rather than imported since data_loader_from_raw.py is a
# __main__ script, not an importable module.
NORMALIZATION_DURATION_BASELINE = {1: (0, 100), 2: (0, 100), 3: (0, 100)}

DATA_SOURCES = ["raw", "per-rep-baseline"]
MODES = ["strict", "inclusive"]  # strict = drop mixed-day seam reps, inclusive = keep them (NaN-filled)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def make_sliding_windows(range_start, range_end, size, step):
    windows = []
    s = range_start
    while s + size <= range_end:
        windows.append((s, s + size))
        s += step
    return windows


def load_raw_trials():
    with open(RAW_PATH, "rb") as f:
        return pickle.load(f)


def build_day_lookup(trials):
    """[image, global_rep] -> the TRUE day that specific trial was recorded on."""
    day_lookup = np.full((N_IMAGES, N_REPS), -1, dtype=int)
    for tr in trials:
        rep = int(tr["allmat_row"][3]) - 1
        sid = int(tr["stimulus_id"]) - 1
        day_lookup[sid, rep] = tr["day_id"]
    return day_lookup


def build_mean_mua_multi_window(trials, physical_mapping, windows):
    """One pass over `trials`, averaging tr["mua"] over every requested
    (start, end) window at once and remapping to physical channel order.
    Works on raw trials OR on trials already normalized in place by
    DataBuilder.build_repetition_zscore (same 'mua' key, same shape)."""
    out = {w: np.full((N_REPS, N_IMAGES, constants.NUM_CHANNELS), np.nan, dtype=np.float32) for w in windows}
    for tr in trials:
        mua = tr["mua"]  # (300, 1024) logical order
        rep = int(tr["allmat_row"][3]) - 1
        sid = int(tr["stimulus_id"]) - 1
        for (s, e) in windows:
            out[(s, e)][rep, sid, :] = mua[s:e, :].mean(axis=0)[physical_mapping]
    return out


def build_day_block(mean_mua, day_lookup, day, mode="strict"):
    """
    mode='strict' (default): repetition indices where ALL 100 images were
        recorded on `day` - unambiguous, fully rectangular, no NaNs. "Mixed"
        seam indices are dropped entirely.
    mode='inclusive': repetition indices where AT LEAST ONE image was
        recorded on `day` are kept; images that actually belong to a
        different day at that index are left as NaN. Nothing is dropped -
        this is the version to compare against 'strict' to see what
        excluding the mixed dates changes.
    Returns (block, reps_used, dropped_reps) where reps_used are the global
    repetition indices included in `block` (in order) and dropped_reps are
    the ones left out (empty for 'inclusive').
    """
    if mode == "strict":
        reps_used = sorted(np.where((day_lookup == day).all(axis=0))[0].tolist())
        dropped_reps = sorted(np.where((day_lookup == day).any(axis=0) & ~(day_lookup == day).all(axis=0))[0].tolist())

        block = mean_mua[reps_used, :, :]  # (n_reps_used, 100, channels)
        block = np.transpose(block, (1, 0, 2))  # -> (100, n_reps_used, channels)

    elif mode == "inclusive":
        reps_used = sorted(np.where((day_lookup == day).any(axis=0))[0].tolist())
        dropped_reps = []

        block = np.full((N_IMAGES, len(reps_used), constants.NUM_CHANNELS), np.nan, dtype=np.float32)
        for pos, r in enumerate(reps_used):
            on_day = day_lookup[:, r] == day  # (100,) which images actually landed on `day` at global rep r
            block[on_day, pos, :] = mean_mua[r, np.where(on_day)[0], :]

    else:
        raise ValueError(f"mode must be 'strict' or 'inclusive', got {mode}")

    return block, reps_used, dropped_reps


def get_channel_mask(roi, reliab, toml_cfg):
    s, e = toml_cfg[f"map_{MONKEY_LETTER}"][roi]
    mean_reliab = np.mean(reliab[:, s - 1:e], axis=0)
    mask = mean_reliab >= RELIAB_THRESHOLD
    return s - 1, e, mask


def run_perm_tests_for_roi(roi_data):
    """roi_data: (n_images, n_reps_block, n_channels). None if too few reps to test.
    'inclusive' mode can leave a rep column with very few valid images, which makes
    RDM-vs-RDM Spearman (scipy needs >=3 jointly-finite entries) raise instead of
    returning NaN - that single rep-pair comparison is caught and treated as NaN
    rather than crashing the whole run; PV/TV already tolerate this natively."""
    n_images, n_reps_block, n_ch = roi_data.shape
    if n_reps_block < 3:
        return None
    pv_stat, pv_p, _, tv_stat, tv_p, _, _, _ = compute_and_perm_test_vecs(
        roi_data, corr_mode="Pearson", n_permutations=N_PERMUTATIONS, stat_mode="slope", show_progress=False,
    )
    try:
        rdm_stat, rdm_p, _ = permutation_test_on_rdm(
            roi_data, n_permutations=N_PERMUTATIONS, rdm_metric="Pearson",
            rdm_compare_mode="Spearman", stat_mode="slope", show_progress=False,
        )
        rdm_error = None
    except ValueError as e:
        rdm_stat, rdm_p, rdm_error = np.nan, np.nan, str(e)
    return {
        "n_images": n_images, "n_reps_block": n_reps_block, "n_channels": n_ch,
        "pv_slope": pv_stat, "pv_p": pv_p, "tv_slope": tv_stat, "tv_p": tv_p,
        "rdm_slope": rdm_stat, "rdm_p": rdm_p, "rdm_error": rdm_error,
    }


def analyze_window_within_day(mean_mua, day_lookup, days, reliab, toml_cfg, window, data_source, out_subdir, mode="strict"):
    """Core within-day loop for ONE window, ONE data source, ONE inclusion mode
    ('strict' excludes seam reps entirely, 'inclusive' keeps them with NaN-filled
    gaps): build day blocks, save "the final rep data used", run PV/TV/RDM
    permutation tests per ROI."""
    s_win, e_win = window
    os.makedirs(out_subdir, exist_ok=True)
    results = []
    for day in days:
        block, reps_used, dropped_reps = build_day_block(mean_mua, day_lookup, day, mode=mode)

        out_path = os.path.join(out_subdir, f"{MONKEY_ID}_{data_source}_{mode}_win{s_win}-{e_win}_day{day}_rep_data.pkl")
        with open(out_path, "wb") as f:
            pickle.dump({
                "day": day, "window": window, "data_source": data_source, "mode": mode,
                "global_rep_indices_used": reps_used, "dropped_seam_rep_indices": dropped_reps,
                "test_MUA_reps": block,  # (n_images, n_reps_in_block, n_channels), physical channel order
            }, f)

        for roi in ["V1", "V4", "IT"]:
            s, e, mask = get_channel_mask(roi, reliab, toml_cfg)
            roi_data = block[:, :, s:e][:, :, mask]
            res = run_perm_tests_for_roi(roi_data)
            if res is None:
                print(f"  [{data_source} {mode} win{s_win}-{e_win} day{day} {roi}] skipped: "
                      f"only {block.shape[1]} reps in this day's block")
                continue
            res.update({"data_source": data_source, "mode": mode, "window": window, "day": day, "roi": roi,
                        "global_rep_indices_used": reps_used, "rep_data_path": out_path})
            results.append(res)
    return results


# ---------------------------------------------------------------------------
# Analysis 1: whole 0-100ms pre-stimulus block (single window)
# ---------------------------------------------------------------------------

def run_single_window_analysis(mean_mua_by_source, day_lookup, days, reliab, toml_cfg):
    print(f"\n{'#' * 70}\nSINGLE-WINDOW ANALYSIS: {SINGLE_WINDOW}\n{'#' * 70}")
    all_results = []
    for data_source in DATA_SOURCES:
        mean_mua = mean_mua_by_source[data_source][SINGLE_WINDOW]
        for mode in MODES:
            out_subdir = os.path.join(OUT_DIR, "single_window", data_source, mode)
            print(f"\n--- data_source={data_source} mode={mode} ---")
            res = analyze_window_within_day(mean_mua, day_lookup, days, reliab, toml_cfg,
                                             SINGLE_WINDOW, data_source, out_subdir, mode=mode)
            for r in res:
                print(f"  day={r['day']} {r['roi']:2s}  PV p={r['pv_p']:.4g}  TV p={r['tv_p']:.4g}  RDM p={r['rdm_p']:.4g}"
                      + (f"  [rdm_error: {r['rdm_error']}]" if r.get("rdm_error") else ""))
            all_results.extend(res)

    summary_path = os.path.join(OUT_DIR, f"{MONKEY_ID}_single_window_summary.pkl")
    with open(summary_path, "wb") as f:
        pickle.dump(all_results, f)
    print(f"\nSaved -> {summary_path}")
    return all_results


# ---------------------------------------------------------------------------
# Analysis 2: 30ms / 10ms-step sliding windows within 0-100ms pre-stimulus
# ---------------------------------------------------------------------------

def run_sliding_window_analysis(mean_mua_by_source, day_lookup, days, reliab, toml_cfg):
    windows = make_sliding_windows(*SLIDE_RANGE, SLIDE_SIZE, SLIDE_STEP)
    print(f"\n{'#' * 70}\nSLIDING-WINDOW ANALYSIS ({SLIDE_SIZE}ms window, {SLIDE_STEP}ms step): {windows}\n{'#' * 70}")
    all_results = []
    for data_source in DATA_SOURCES:
        for mode in MODES:
            print(f"\n--- data_source={data_source} mode={mode} ---")
            for window in windows:
                mean_mua = mean_mua_by_source[data_source][window]
                out_subdir = os.path.join(OUT_DIR, "sliding_window", data_source, mode)
                res = analyze_window_within_day(mean_mua, day_lookup, days, reliab, toml_cfg,
                                                 window, data_source, out_subdir, mode=mode)
                all_results.extend(res)
                for r in res:
                    print(f"  win={window} day={r['day']} {r['roi']:2s}  "
                          f"PV p={r['pv_p']:.4g}  TV p={r['tv_p']:.4g}  RDM p={r['rdm_p']:.4g}"
                          + (f"  [rdm_error: {r['rdm_error']}]" if r.get("rdm_error") else ""))

    summary_path = os.path.join(OUT_DIR, f"{MONKEY_ID}_sliding_window_summary.pkl")
    with open(summary_path, "wb") as f:
        pickle.dump(all_results, f)
    print(f"\nSaved -> {summary_path}")
    return all_results


def plot_mode_comparison(results, title, out_name):
    """Scatter PV/TV/RDM p-values: strict (x) vs inclusive (y) for every matching
    (data_source, window, day, roi) test, to see directly what dropping the
    mixed-day seam reps changes vs keeping them."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_key = {}
    for r in results:
        key = (r["data_source"], r["window"], r["day"], r["roi"])
        by_key.setdefault(key, {})[r["mode"]] = r

    metrics = ["pv_p", "tv_p", "rdm_p"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, metric in zip(axes, metrics):
        xs, ys = [], []
        for by_mode in by_key.values():
            if "strict" in by_mode and "inclusive" in by_mode:
                xv, yv = by_mode["strict"][metric], by_mode["inclusive"][metric]
                if np.isfinite(xv) and np.isfinite(yv):
                    xs.append(xv)
                    ys.append(yv)
        ax.scatter(xs, ys, alpha=0.4, s=18)
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
        ax.axvline(0.05, color="red", linestyle=":", linewidth=1)
        ax.axhline(0.05, color="red", linestyle=":", linewidth=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("strict (seam reps dropped) p")
        ax.set_ylabel("inclusive (seam reps kept) p")
        ax.set_title(f"{metric[:-2].upper()}  (n={len(xs)})")
    fig.suptitle(title, fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    out_path = os.path.join(OUT_DIR, out_name)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot -> {out_path}")


# ---------------------------------------------------------------------------
# Analysis 3: per-64-channel-grid drift, to localize which physical array(s)
# drive the effect (tests a physical-electrode-movement hypothesis)
# ---------------------------------------------------------------------------

GRID_SIZE = 64  # matches the 64-channel array convention already used elsewhere in
                # this codebase (see RF_infer/npc.py's 64*(array_id):64*(array_id+1))


def get_grids():
    """16 grids of 64 physical channels each. Region boundaries for monkey F
    (512, 832, 1024) are all multiples of 64, so every grid sits entirely inside
    one ROI - none straddles a region boundary."""
    grids = []
    for start in range(0, constants.NUM_CHANNELS, GRID_SIZE):
        end = start + GRID_SIZE
        roi = "V1" if start < 512 else ("IT" if start < 832 else "V4")
        grids.append((start, end, roi))
    return grids


def run_per_grid_analysis(mean_mua_by_source, day_lookup, days, reliab, toml_cfg,
                           window=SINGLE_WINDOW, mode="strict"):
    """Same within-day PV/TV/RDM test as the other analyses, but applied to each
    64-channel electrode grid separately instead of pooling a whole ROI. If drift
    is localized to a specific physical array (e.g. one probe shifting in tissue)
    it should show up as a few grids with much lower p-values than the rest of
    their own region, rather than a uniform effect spread across all of a
    region's grids."""
    grids = get_grids()
    mean_reliab_full = np.mean(reliab, axis=0)  # (1024,), physical channel order

    print(f"\n{'#' * 70}\nPER-GRID ANALYSIS (grid size={GRID_SIZE}, window={window}, mode={mode}): "
          f"{len(grids)} grids\n{'#' * 70}")

    all_results = []
    for data_source in DATA_SOURCES:
        mean_mua = mean_mua_by_source[data_source][window]
        out_subdir = os.path.join(OUT_DIR, "per_grid", data_source, mode)
        os.makedirs(out_subdir, exist_ok=True)
        print(f"\n--- data_source={data_source} ---")

        for day in days:
            block, reps_used, dropped_reps = build_day_block(mean_mua, day_lookup, day, mode=mode)

            for grid_idx, (g_start, g_end, roi) in enumerate(grids):
                mask = mean_reliab_full[g_start:g_end] >= RELIAB_THRESHOLD
                grid_data = block[:, :, g_start:g_end][:, :, mask]
                res = run_perm_tests_for_roi(grid_data)
                if res is None:
                    print(f"  [{data_source} day{day} grid{grid_idx} ({roi}, ch{g_start}-{g_end})] "
                          f"skipped: only {block.shape[1]} reps or {mask.sum()} reliable channels")
                    continue
                res.update({
                    "data_source": data_source, "mode": mode, "window": window, "day": day,
                    "grid_idx": grid_idx, "grid_channels": (g_start, g_end), "roi": roi,
                    "global_rep_indices_used": reps_used,
                })
                all_results.append(res)
                print(f"  day={day} grid{grid_idx:2d} ({roi}, ch{g_start:4d}-{g_end:4d}, n_ch={mask.sum():2d})  "
                      f"PV p={res['pv_p']:.4g}  TV p={res['tv_p']:.4g}  RDM p={res['rdm_p']:.4g}")

    summary_path = os.path.join(OUT_DIR, f"{MONKEY_ID}_per_grid_{mode}_summary.pkl")
    with open(summary_path, "wb") as f:
        pickle.dump(all_results, f)
    print(f"\nSaved -> {summary_path}")

    plot_per_grid_results(all_results, grids)
    return all_results


def plot_per_grid_results(results, grids):
    """Bar chart of -log10(PV p-value) per grid, one panel per (day, data_source),
    colored by ROI, with a dashed line at p=0.05."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data_sources = sorted(set(r["data_source"] for r in results))
    days = sorted(set(r["day"] for r in results))
    roi_colors = {"V1": "tab:blue", "IT": "tab:orange", "V4": "tab:green"}
    n_grids = len(grids)

    fig, axes = plt.subplots(len(days), len(data_sources), figsize=(6 * len(data_sources), 3 * len(days)),
                              sharex=True, sharey=True, squeeze=False)

    for d_idx, day in enumerate(days):
        for s_idx, data_source in enumerate(data_sources):
            ax = axes[d_idx, s_idx]
            subset = {r["grid_idx"]: r for r in results if r["day"] == day and r["data_source"] == data_source}
            xs = list(range(n_grids))
            heights = [-np.log10(subset[g]["pv_p"]) if g in subset and np.isfinite(subset[g]["pv_p"]) else 0 for g in xs]
            colors = [roi_colors[grids[g][2]] for g in xs]
            ax.bar(xs, heights, color=colors)
            ax.axhline(-np.log10(0.05), color="red", linestyle="--", linewidth=1)
            ax.set_title(f"day {day}, {data_source}", fontsize=9)
            if s_idx == 0:
                ax.set_ylabel("-log10(PV p)")
            if d_idx == len(days) - 1:
                ax.set_xlabel("grid index")
                ax.set_xticks(xs)

    handles = [plt.Line2D([0], [0], color=c, lw=6, label=roi) for roi, c in roi_colors.items()]
    handles.append(plt.Line2D([0], [0], color="red", linestyle="--", label="p=0.05"))
    fig.legend(handles=handles, loc="upper right", fontsize=8)
    fig.suptitle("Per-grid within-day PV drift significance (64 channels/grid)", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out_path = os.path.join(OUT_DIR, "per_grid_PV_significance.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot -> {out_path}")


# ---------------------------------------------------------------------------
# Analysis 4: per-channel raw amplitude trend across within-day repetitions.
# Direct, PV/TV/RDM-independent test: does an individual electrode's own
# baseline response level (or its trial-to-trial variance) drift across a
# single day's repetitions? This is what physical electrode movement /
# impedance change would look like, with no representational-stability
# machinery involved at all.
# ---------------------------------------------------------------------------

def build_full_session_block(mean_mua):
    """No day restriction at all: all 30 repetitions, in global order, as one block."""
    block = np.transpose(mean_mua, (1, 0, 2))  # (100 images, 30 reps, 1024 channels)
    reps_used = list(range(N_REPS))
    dropped_reps = []
    return block, reps_used, dropped_reps


def get_block(mean_mua, day_lookup, day, mode, pool_days):
    if pool_days:
        return build_full_session_block(mean_mua)
    return build_day_block(mean_mua, day_lookup, day, mode=mode)


def get_day_boundaries(day_lookup, days):
    """Global rep index where each day's data first appears (using "any image on that
    day" to include seam reps) - reference markers for a plot spanning all 30 reps."""
    boundaries = []
    for day in days:
        reps_this_day = np.where((day_lookup == day).any(axis=0))[0]
        if len(reps_this_day):
            boundaries.append((day, int(reps_this_day.min())))
    return boundaries


def run_per_channel_trend_analysis(mean_mua_by_source, day_lookup, days, reliab,
                                    window=SINGLE_WINDOW, data_source="raw", mode="strict",
                                    pool_days=False):
    """Restricted to reliable channels only (mean_reliab >= RELIAB_THRESHOLD), matching
    what the PV/TV/RDM analyses actually use - an unreliable channel isn't part of the
    representational-stability result, so it shouldn't be part of this diagnostic either.

    pool_days=True drops the within-day restriction entirely: all 30 repetitions are
    used as one continuous block (global rep order), rather than 4 separate per-day
    blocks. Day boundaries are still marked on the plot for reference."""
    from scipy.stats import linregress

    mean_mua = mean_mua_by_source[data_source][window]
    grids = get_grids()
    mean_reliab_full = np.mean(reliab, axis=0)  # (1024,), physical channel order
    reliable_channels = np.where(mean_reliab_full >= RELIAB_THRESHOLD)[0]

    day_groups = ["pooled"] if pool_days else days

    print(f"\n{'#' * 70}\nPER-CHANNEL TREND ANALYSIS (data_source={data_source}, window={window}, "
          f"mode={'pooled (no day restriction)' if pool_days else mode})\n"
          f"Using {len(reliable_channels)}/{constants.NUM_CHANNELS} reliable channels "
          f"(threshold={RELIAB_THRESHOLD})\n{'#' * 70}")

    all_results = []
    for day in day_groups:
        block, reps_used, dropped_reps = get_block(mean_mua, day_lookup, day, mode, pool_days)
        n_reps_block = block.shape[1]
        if n_reps_block < 3:
            print(f"  day{day}: skipped, only {n_reps_block} reps")
            continue
        rep_positions = np.arange(n_reps_block)

        per_rep_mean = np.nanmean(block, axis=0)  # (n_reps_block, 1024) - avg over 100 images
        per_rep_var = np.nanvar(block, axis=0)    # (n_reps_block, 1024)

        for ch in reliable_channels:
            y_mean, y_var = per_rep_mean[:, ch], per_rep_var[:, ch]
            if not (np.all(np.isfinite(y_mean)) and np.all(np.isfinite(y_var))):
                continue
            res_mean = linregress(rep_positions, y_mean)
            res_var = linregress(rep_positions, y_var)
            grid_idx = ch // GRID_SIZE
            roi = grids[grid_idx][2]
            all_results.append({
                "day": day, "channel": int(ch), "grid_idx": grid_idx, "roi": roi,
                "n_reps_block": n_reps_block, "global_rep_indices_used": reps_used,
                "mean_slope": res_mean.slope, "mean_p": res_mean.pvalue,
                "var_slope": res_var.slope, "var_p": res_var.pvalue,
            })

    mode_tag = "pooled" if pool_days else mode
    summary_path = os.path.join(OUT_DIR, f"{MONKEY_ID}_{data_source}_{mode_tag}_per_channel_trend_summary.pkl")
    with open(summary_path, "wb") as f:
        pickle.dump(all_results, f)
    print(f"Saved -> {summary_path}")

    for metric_name, key in [("MEAN-level", "mean_p"), ("VARIANCE", "var_p")]:
        print(f"\nFraction of reliable channels with significant (p<0.05, uncorrected) {metric_name} "
              f"trend, by grid & day (n reliable channels per grid shown in parentheses):")
        for day in day_groups:
            line = f"  day{day}: "
            for grid_idx, (g_start, g_end, roi) in enumerate(grids):
                sub = [r for r in all_results if r["day"] == day and r["grid_idx"] == grid_idx]
                if not sub:
                    continue
                frac_sig = np.mean([r[key] < 0.05 for r in sub])
                line += f"g{grid_idx}({roi},n={len(sub)})={frac_sig:.2f} "
            print(line)

    plot_per_channel_trends(mean_mua, day_lookup, days, mode, data_source, grids, reliab,
                             metric="mean", pool_days=pool_days)
    plot_per_channel_trends(mean_mua, day_lookup, days, mode, data_source, grids, reliab,
                             metric="var", pool_days=pool_days)
    return all_results


def plot_per_channel_trends(mean_mua, day_lookup, days, mode, data_source, grids, reliab,
                             metric="mean", rois_to_show=("V1",), pool_days=False):
    """One row per grid (within rois_to_show), one column per day (or a single pooled
    column spanning all 30 reps if pool_days=True). Each panel: every RELIABLE channel's
    per-rep mean (metric='mean') or variance (metric='var'), z-scored against its OWN
    mean/std across the reps shown (so channels with wildly different absolute firing
    rates/variances are visually comparable) - faint per-channel lines plus a bold
    across-channel average. The row label reports how many reliable channels are
    plotted for that grid. When pool_days=True, day-boundary reference lines are drawn
    since the x-axis now spans the whole session, not a single day."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mean_reliab_full = np.mean(reliab, axis=0)  # (1024,), physical channel order
    grid_rows = [(i, g) for i, g in enumerate(grids) if g[2] in rois_to_show]
    day_groups = ["pooled"] if pool_days else days
    day_boundaries = get_day_boundaries(day_lookup, days) if pool_days else []

    col_width = 8.0 if pool_days else 3.2
    fig, axes = plt.subplots(len(grid_rows), len(day_groups),
                              figsize=(col_width * len(day_groups), 2.0 * len(grid_rows)),
                              sharey=True, squeeze=False)

    for row, (grid_idx, (g_start, g_end, roi)) in enumerate(grid_rows):
        ch_mask = mean_reliab_full[g_start:g_end] >= RELIAB_THRESHOLD  # (64,) reliable channels in this grid
        n_reliable = int(ch_mask.sum())
        for col, day in enumerate(day_groups):
            ax = axes[row, col]
            block, reps_used, dropped_reps = get_block(mean_mua, day_lookup, day, mode, pool_days)
            n_reps_block = block.shape[1]
            if n_reps_block < 3 or n_reliable == 0:
                ax.set_visible(False)
                continue

            grid_block = block[:, :, g_start:g_end][:, :, ch_mask]  # (100 images, n_reps_block, n_reliable)
            if metric == "mean":
                per_rep = np.nanmean(grid_block, axis=0)  # (n_reps_block, n_reliable)
            elif metric == "var":
                per_rep = np.nanvar(grid_block, axis=0)
            else:
                raise ValueError(f"metric must be 'mean' or 'var', got {metric}")

            mu = per_rep.mean(axis=0, keepdims=True)
            sd = per_rep.std(axis=0, keepdims=True)
            sd[sd == 0] = 1.0
            z = (per_rep - mu) / sd  # z-score each channel across its own reps shown

            x = np.arange(n_reps_block)
            ax.plot(x, z, color="gray", alpha=0.25, linewidth=1)
            ax.plot(x, z.mean(axis=1), color="tab:red", linewidth=2.5)
            ax.axhline(0, color="black", linewidth=0.5)
            if pool_days:
                for d, boundary_x in day_boundaries:
                    ax.axvline(boundary_x, color="tab:blue", linestyle="--", linewidth=1, alpha=0.6)
                    ax.text(boundary_x, ax.get_ylim()[1], f"day{d}", fontsize=6, color="tab:blue",
                            ha="left", va="top")
            if row == 0:
                title = "all 30 reps (pooled, no day restriction)" if pool_days else f"day {day}\n(global reps {reps_used})"
                ax.set_title(title, fontsize=8)
            if col == 0:
                ax.set_ylabel(f"grid{grid_idx} (n={n_reliable})\nch{g_start}-{g_end}", fontsize=8)
            if row == len(grid_rows) - 1:
                ax.set_xlabel("global rep #" if pool_days else "within-day rep #")

    metric_label = "mean" if metric == "mean" else "variance"
    mode_label = "pooled, no day restriction" if pool_days else mode
    fig.suptitle(f"Per-reliable-channel z-scored baseline {metric_label} vs repetition "
                 f"({data_source}, {mode_label}, {rois_to_show})", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    mode_tag = "pooled" if pool_days else mode
    out_path = os.path.join(OUT_DIR, f"per_channel_trend_{metric}_{data_source}_{mode_tag}_{'-'.join(rois_to_show)}.png")
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"Saved plot -> {out_path}")


# Which analyses main() actually runs. Edit this list to re-enable the others -
# all the functions above stay intact regardless of what's selected here.
STEPS_TO_RUN = ["per_channel_trend_pooled"]
# Other options: "single_window", "sliding_window", "per_grid", "per_channel_trend"


def main():
    import toml
    from src.train.dataset.load_mat import load_mat_file

    os.makedirs(OUT_DIR, exist_ok=True)

    runtime.update(monkey_name=MONKEY_ID, z_score_index=4)
    cfg = runtime.cfg
    physical_mapping = cfg.get_mapping()

    print("Loading raw (Z=1, unnormalized) trials ...")
    raw = load_raw_trials()
    day_lookup = build_day_lookup(raw)
    days = sorted(np.unique(day_lookup[day_lookup >= 0]).tolist())
    print(f"Recording days found: {days}")

    all_windows = sorted(set([SINGLE_WINDOW] + make_sliding_windows(*SLIDE_RANGE, SLIDE_SIZE, SLIDE_STEP)))

    print(f"\nBuilding 'raw' (unnormalized) mean MUA for windows: {all_windows}")
    raw_mean_mua_by_window = build_mean_mua_multi_window(raw, physical_mapping, all_windows)

    print("\nApplying DataBuilder.build_repetition_zscore in place "
          f"(region_windows={NORMALIZATION_DURATION_BASELINE}) for the 'per-rep-baseline' source ...")
    DataBuilder.build_repetition_zscore(raw, region_windows=NORMALIZATION_DURATION_BASELINE, save_flag=False)
    perrep_mean_mua_by_window = build_mean_mua_multi_window(raw, physical_mapping, all_windows)
    del raw

    mean_mua_by_source = {"raw": raw_mean_mua_by_window, "per-rep-baseline": perrep_mean_mua_by_window}

    toml_cfg = toml.load(TOML_PATH)
    reliab = load_mat_file(RELIAB_MAT)["reliab"]

    if "single_window" in STEPS_TO_RUN:
        single_results = run_single_window_analysis(mean_mua_by_source, day_lookup, days, reliab, toml_cfg)
        plot_mode_comparison(single_results, "Single window (0-100ms): strict vs inclusive",
                              "single_window_mode_comparison.png")

    if "sliding_window" in STEPS_TO_RUN:
        sliding_results = run_sliding_window_analysis(mean_mua_by_source, day_lookup, days, reliab, toml_cfg)
        plot_mode_comparison(sliding_results, "Sliding windows: strict vs inclusive",
                              "sliding_window_mode_comparison.png")

    if "per_grid" in STEPS_TO_RUN:
        run_per_grid_analysis(mean_mua_by_source, day_lookup, days, reliab, toml_cfg,
                               window=SINGLE_WINDOW, mode="strict")

    if "per_channel_trend" in STEPS_TO_RUN:
        run_per_channel_trend_analysis(mean_mua_by_source, day_lookup, days, reliab,
                                        window=SINGLE_WINDOW, data_source="raw", mode="strict")

    if "per_channel_trend_pooled" in STEPS_TO_RUN:
        run_per_channel_trend_analysis(mean_mua_by_source, day_lookup, days, reliab,
                                        window=SINGLE_WINDOW, data_source="raw", pool_days=True)


if __name__ == "__main__":
    main()
