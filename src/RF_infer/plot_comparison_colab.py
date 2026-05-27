# plot_comparison_colab.py
import os, glob, pickle
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle
from mpl_toolkits.axes_grid1 import make_axes_locatable

# InceptionV1 layer order (shallow -> deep)
LAYER_ORDER = [
    "conv2d1", "conv2d2",
    "mixed3a", "mixed3b",
    "mixed4a", "mixed4b", "mixed4c", "mixed4d", "mixed4e",
    "mixed5a", "mixed5b",
]

roi_cmap = {
    "V1": plt.cm.Reds,
    "V4": plt.cm.Blues,
    "IT": plt.cm.Greens,
}

ROI_MARKER = {
    "V1": "o",
    "V4": "o",
    "IT": "o",
}


def _pick_center_dict(neurons: dict):
    # Fallback cascade: prioritize radian, else pixel coords
    candidates = ["center_img_radian", "center_img_fovea_px", "center_Ws_fovea_px"]

    for k in candidates:
        if k not in neurons or not isinstance(neurons[k], dict):
            continue
        if "x" not in neurons[k] or "y" not in neurons[k]:
            continue

        xr = np.asarray(neurons[k]["x"])
        yr = np.asarray(neurons[k]["y"])
        if xr.size == 0 or yr.size == 0:
            print(f"[Skip] center dict {k} has empty x/y")
            continue

        # print(f"key - {k} - values: x={[f"{val:.2f}" for val in xr]}")

        return k, neurons[k]

    return None, None


def _load_rf_pkl(pkl_path: str) -> dict:
    with open(pkl_path, "rb") as f:
        d = pickle.load(f)
    return d


def _extract_layer_from_fname(pkl_path: str) -> str:
    # E.g.: RF_centers_F_IT_mixed4c_array0.pkl -> mixed4c
    base = os.path.basename(pkl_path).replace(".pkl", "")
    parts = base.split("_")
    for part in parts:
        if part in LAYER_ORDER:
            return part
    return parts[-1]  # fallback


def _extract_array_from_fname(pkl_path: str) -> str:
    # E.g.: RF_centers_F_IT_mixed4c_array0.pkl -> array0
    # First, try to find "array" in the filename
    base = os.path.basename(pkl_path).replace(".pkl", "")
    parts = base.split("_")
    for part in parts:
        if "array" in part:
            return part
            
    # If not in the filename, try to find it in the parent directory name (e.g. .../array0/RF_...)
    dir_name = os.path.basename(os.path.dirname(pkl_path))
    if "array" in dir_name:
        return dir_name
        
    return "default_array"


def _make_blue_to_orange_discrete_cmap(n: int) -> ListedColormap:
    # linear interpolation between a blue and orange
    c0 = np.array(mcolors.to_rgb("tab:orange"))
    c1 = np.array(mcolors.to_rgb("tab:blue"))
    cols = [tuple(c0 * (1 - t) + c1 * t) for t in np.linspace(0, 1, n)]
    return ListedColormap(cols, name="orange_blue_discrete")


def build_best_layer_map_for_roi(rf_dir: str, monkey: str, roi: str):
    # Support searching in subdirectories (like array0/, array1/) recursively
    patt = os.path.join(rf_dir, "**", f"RF_centers_{monkey}_{roi}_*.pkl")
    pkl_paths = sorted(glob.glob(patt, recursive=True))

    print(f"found all  pkl [{roi}]: {len(pkl_paths)}")

    if len(pkl_paths) == 0:
        # try flat directory just in case
        patt = os.path.join(rf_dir, f"RF_centers_{monkey}_{roi}_*.pkl")
        pkl_paths = sorted(glob.glob(patt))

    if len(pkl_paths) == 0:
        # raise FileNotFoundError(f"No pkl found for ROI={roi}: {patt}")
        return None

    # Group by array name so we correctly stack electrodes belonging to the same array
    array_to_paths = defaultdict(list)
    for p in pkl_paths:
        arr_name = _extract_array_from_fname(p)
        array_to_paths[arr_name].append(p)

    all_best_corrs = []
    all_best_x = []
    all_best_y = []
    all_best_layer_global_idx = []
    skipped = []

    for array_name, paths in array_to_paths.items():
        layers = []
        corrs_list, x_list, y_list = [], [], []

        for p in paths:
            d = _load_rf_pkl(p)
            layer = _extract_layer_from_fname(p)

            # meta = d.get("meta", {})
            # corrs = np.asarray(d["neurons"]["corrs"], dtype=float)

            # ch_mask = np.asarray(meta.get("channel_mask", []), dtype=bool)
            # goods = np.asarray(meta.get("goods", []), dtype=int)

            # mean_all = np.nanmean(corrs)
            # mean_goods = np.nanmean(corrs[goods]) if goods.size else np.nan
            # mean_reliable = np.nanmean(corrs[ch_mask]) if ch_mask.size == corrs.size and ch_mask.any() else np.nan

            # print(f"Processing {p} - layer: {layer}, mean corr (all): {mean_all:.4f}, mean corr (reliable): {mean_reliable:.4f}, mean corr (goods): {mean_goods:.4f}")

            if layer not in LAYER_ORDER:
                skipped.append((p, f"layer '{layer}' not in LAYER_ORDER"))
                continue

            if "neurons" not in d:
                skipped.append((p, "missing key: 'neurons'"))
                continue
            neurons = d["neurons"]

            if "corrs" not in neurons:
                skipped.append((p, "missing key: neurons['corrs']"))
                continue
            
            corrs = np.asarray(neurons["corrs"], dtype=float)
            if corrs.size == 0:
                skipped.append((p, "neurons['corrs'] is empty (0 electrodes)"))
                continue

            center_key, center = _pick_center_dict(neurons)
            if center is None:
                skipped.append((p, "missing center dict"))
                continue

            xr = np.asarray(center["x"], dtype=float)
            yr = np.asarray(center["y"], dtype=float)
            if xr.size == 0 or yr.size == 0:
                skipped.append((p, f"{center_key} has empty x/y"))
                continue

            n_electrodes = corrs.size
            if xr.size != n_electrodes or yr.size != n_electrodes:
                skipped.append((p, f"length mismatch: corrs={n_electrodes}, x={xr.size}, y={yr.size}"))
                continue

            # radian -> deg (only if dict was center_img_radian)
            if center_key == "center_img_radian":
                x = np.rad2deg(xr)
                y = np.rad2deg(yr)
            else:
                x = xr
                y = yr

            layers.append(layer)
            corrs_list.append(corrs)
            x_list.append(x)
            y_list.append(y)

        if len(layers) == 0:
            continue

        # Stack across layers for THIS specific array
        C = np.vstack(corrs_list)
        X = np.vstack(x_list)
        Y = np.vstack(y_list)

        n = C.shape[1]
        print("n: ", n, C.shape) #44 (11, 44)
        
        # Find index of the layer that gives the maximum correlation for each electrode
        best_li = np.nanargmax(C, axis=0)
        
        # Extract the best corr and coordinates corresponding to that optimal layer
        best_corr = C[best_li, np.arange(n)]
        best_x = X[best_li, np.arange(n)]
        best_y = Y[best_li, np.arange(n)]
        best_layer = [layers[i] for i in best_li]
        print(f"[Best layer per electrode] ROI={roi}, array={array_name}")
        for elec_idx in range(n):
            print(
                f"  electrode {elec_idx:03d}: layer={best_layer[elec_idx]}, "
                f"corr={best_corr[elec_idx]:.6f}, x={best_x[elec_idx]:.4f}, y={best_y[elec_idx]:.4f}"
            )

        layer_to_global_idx = {l: i for i, l in enumerate(LAYER_ORDER)}
        best_layer_global_idx = np.array([layer_to_global_idx[l] for l in best_layer], dtype=int)

        all_best_corrs.append(best_corr)
        all_best_x.append(best_x)
        all_best_y.append(best_y)
        all_best_layer_global_idx.append(best_layer_global_idx)

    if len(all_best_corrs) == 0:
        msg = [f"[ROI={roi}] No usable layer pkls found or all skipped."]
        msg.append("Skipped files:")
        msg += [f"  - {pp}: {reason}" for pp, reason in skipped[:50]]
        raise RuntimeError("\n".join(msg))

    # Concatenate findings from all valid arrays for this ROI so they plot together
    return {
        "roi": roi,
        "best_corr": np.concatenate(all_best_corrs),
        "xdeg": np.concatenate(all_best_x),
        "ydeg": np.concatenate(all_best_y),
        "best_layer_global_idx": np.concatenate(all_best_layer_global_idx),
        "skipped": skipped,
    }

def plot_cv_corrs_per_layer_paper_style(
    base_rf_root: str,
    monkeys=("F", "N"),
    rois=("V1", "V4", "IT"),
    show: bool = True,
):
    """
    Recreates the 2x3 paper figure showing CV-correlation per CNN layer level.
    Rows: Monkey N, Monkey F. Cols: V1, V4, IT.
    """
    MONKEYS = list(monkeys)
    ROIS = list(rois)
    
    # Paper colors for V1, V4, IT
    roi_colors = {"V1": "#eb4d65", "V4": "#6b9bed", "IT": "#5ec66c"}
    
    fig, axes = plt.subplots(len(MONKEYS), len(ROIS), figsize=(10, 6), sharex=True, sharey=True)
    if len(MONKEYS) == 1 and len(ROIS) == 1:
        axes = np.array([[axes]])
    elif len(MONKEYS) == 1:
        axes = np.array([axes])
    elif len(ROIS) == 1:
        axes = axes[:, np.newaxis]
    
    for m_idx, monkey in enumerate(MONKEYS):
        for r_idx, roi in enumerate(ROIS):
            ax = axes[m_idx, r_idx]
            color = roi_colors[roi]
            
            # --- 1. Gather all correlations per layer ---
            # Search both recursively and flatly, matching your original logic
            rf_dir_base = os.path.join(base_rf_root, monkey, "Result_from_colab", "per-array-Optuna")
            patt = os.path.join(rf_dir_base, "**", f"RF_centers_{monkey}_{roi}_*.pkl")
            pkl_paths = sorted(glob.glob(patt, recursive=True))
            if len(pkl_paths) == 0:
                patt = os.path.join(rf_dir_base, f"RF_centers_{monkey}_{roi}_*.pkl")
                pkl_paths = sorted(glob.glob(patt))

            # Dictionary to group correlations by layer
            layer_to_corrs = {l: [] for l in LAYER_ORDER}
            
            for p in pkl_paths:
                layer = _extract_layer_from_fname(p)
                if layer not in LAYER_ORDER:
                    continue
                
                # Load the data and extract the raw corrs
                d = _load_rf_pkl(p)
                if "neurons" in d and "corrs" in d["neurons"]:
                    corrs = np.asarray(d["neurons"]["corrs"], dtype=float)
                    if corrs.size > 0:
                        layer_to_corrs[layer].extend(corrs)
                        
            # Convert to list of arrays for boxplot (in order of LAYER_ORDER)
            data_to_plot = [np.array(layer_to_corrs[l]) for l in LAYER_ORDER]
            
            # --- 2. Styling (Background and Reference Line) ---
            ax.set_ylim(0, 1.0)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            
            # # Shaded grey region (approximate noise ceiling area from paper)
            # ax.axhspan(0.5, 0.95, facecolor=(0.9, 0.9, 0.9), alpha=1.0, zorder=0)
            
            # # Placeholder dotted reference line (could be calculated max median)
            # ax.axhline(0.75, color='k', linestyle=':', linewidth=1, zorder=0)

            # --- 3. Check for empty data ---
            if all(len(d) == 0 for d in data_to_plot):
                ax.text(0.5, 0.5, "No Data", ha='center', va='center', transform=ax.transAxes, color='gray')
            else:
                # --- 4. Plot the Boxplots ---
                box = ax.boxplot(
                    data_to_plot, 
                    positions=np.arange(1, len(LAYER_ORDER) + 1),
                    widths=0.6,
                    patch_artist=True, 
                    showfliers=False, # Paper drops outliers
                    showcaps=False,   # Paper has no caps on whiskers
                    zorder=3
                )
                
                # Apply specific colors to boxes and whiskers
                for patch, median, whisker1, whisker2 in zip(box['boxes'], box['medians'], box['whiskers'][0::2], box['whiskers'][1::2]):
                    patch.set_facecolor(color)
                    patch.set_edgecolor(color)
                    median.set_color('white')
                    median.set_linewidth(1.5)
                    whisker1.set_color(color)
                    whisker1.set_linewidth(1.5)
                    whisker2.set_color(color)
                    whisker2.set_linewidth(1.5)

            # --- 5. Labels and Titles ---
            if m_idx == 0:
                ax.set_title(roi, fontsize=14, pad=10)
            if m_idx == 1 and r_idx == 1:
                ax.set_xlabel("CNN layer level", fontsize=12)
            if r_idx == 0:
                ax.set_ylabel("CV-correlation\n(Pearson's r)", fontsize=11)
                
            ax.set_xticks([1, 11])
            ax.set_xticklabels(["1", "11"])
            
            # Monkey Labels on the far right
            if r_idx == 2:
                ax.text(1.05, 1.0, f"monkey {monkey}", transform=ax.transAxes, fontsize=12, fontweight='bold', ha='right', va='bottom')

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.3, hspace=0.3)
    if show:
        plt.show()


import matplotlib.gridspec as gridspec

def build_best_layer_cache(base_rf_root: str, monkeys=("F", "N"), rois=("V1", "V4", "IT")):
    """
    Build best-layer maps once and reuse across summary/plots.
    Returns dict[(monkey, roi)] = map-dict or None (if missing/error).
    """
    cache = {}
    for monkey in monkeys:
        rf_dir = os.path.join(base_rf_root, monkey, "Result_from_colab", "per-array-Optuna")
        for roi in rois:
            try:
                cache[(monkey, roi)] = build_best_layer_map_for_roi(rf_dir, monkey, roi)
            except Exception as e:
                print(f"[WARN] skip {monkey}-{roi}: {e}")
                cache[(monkey, roi)] = None
    return cache

def print_final_corr_summary_from_cache(cache, monkeys=("F", "N"), rois=("V1", "V4", "IT"), only_good=True):
    print("\n" + "=" * 78)
    print(f"{'Monkey':<8}{'ROI':<8}{'N':>6}{'MeanCorr':>14}{'Median':>12}{'Std':>10}")
    print("-" * 78)
    for monkey in monkeys:
        for roi in rois:
            d = cache.get((monkey, roi), None)
            if d is None:
                n, mean_v, med_v, std_v = 0, np.nan, np.nan, np.nan
            else:
                corrs = np.asarray(d["best_corr"], dtype=float)
                if only_good:
                    corrs = corrs[corrs > 0.0]
                if corrs.size == 0:
                    n, mean_v, med_v, std_v = 0, np.nan, np.nan, np.nan
                else:
                    n = int(corrs.size)
                    mean_v = float(np.nanmean(corrs))
                    med_v = float(np.nanmedian(corrs))
                    std_v = float(np.nanstd(corrs))
            print(f"{monkey:<8}{roi:<8}{n:>6}{mean_v:>14.6f}{med_v:>12.6f}{std_v:>10.6f}")
    print("=" * 78 + "\n")


def plot_rf_map_all_conditions(
    base_rf_root: str,
    monkeys=("F", "N"),
    rois=("V1", "V4", "IT"),
    only_good=True,
    best_layer_cache=None,
    show=True,
):
    """
    Plot all monkey x ROI RF maps in a single figure window.
    Rows: monkeys, Cols: ROIs.
    Color encodes prediction/GT correlation.
    """
    fig, axes = plt.subplots(
        len(monkeys),
        len(rois),
        figsize=(4.6 * len(rois), 4.2 * len(monkeys)),
        sharex=True,
        sharey=True,
    )

    if len(monkeys) == 1 and len(rois) == 1:
        axes = np.array([[axes]])
    elif len(monkeys) == 1:
        axes = np.array([axes])
    elif len(rois) == 1:
        axes = axes[:, np.newaxis]

    qnorm = mcolors.Normalize(vmin=0.0, vmax=1.0, clip=True)

    def _decorate_axis(ax):
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-8, 8)
        ax.set_ylim(-8, 8)
        ticks = np.arange(-8, 9, 2)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.axhline(0, color="0.7", linewidth=0.8, zorder=0)
        ax.axvline(0, color="0.7", linewidth=0.8, zorder=0)
        for r in np.arange(2, 8 + 0.1, 2):
            ax.add_patch(Circle((0, 0), r, fill=False, edgecolor="0.7", linewidth=0.8, zorder=0))

    for i, monkey in enumerate(monkeys):
        for j, roi in enumerate(rois):
            ax = axes[i, j]
            _decorate_axis(ax)

            if best_layer_cache is None:
                rf_dir = os.path.join(base_rf_root, monkey, "Result_from_colab", "per-array-Optuna")
                d = build_best_layer_map_for_roi(rf_dir, monkey, roi)
            else:
                d = best_layer_cache.get((monkey, roi), None)
            if d is None:
                ax.text(0.5, 0.5, "No Data", ha="center", va="center", transform=ax.transAxes, color="gray")
                continue
            mask = (d["best_corr"] > 0.0) if only_good else np.ones_like(d["best_corr"], dtype=bool)

            x = d["xdeg"][mask]
            y = d["ydeg"][mask]
            q = d["best_corr"][mask]

            ax.scatter(
                x,
                y,
                s=12,
                c=q,
                cmap=roi_cmap.get(roi, plt.cm.viridis),
                norm=qnorm,
                marker=ROI_MARKER.get(roi, "o"),
                edgecolors="black",
                linewidths=0.3,
                alpha=0.9,
            )

            ax.set_title(f"{monkey}-{roi} (n={len(x)})")
            if i == len(monkeys) - 1:
                ax.set_xlabel("x (deg)")
            if j == 0:
                ax.set_ylabel("y (deg)")

    fig.suptitle("RF maps for all monkey × ROI conditions", y=0.995)
    plt.tight_layout()
    if show:
        plt.show()


def plot_final_rf_map(
    rf_dir: str,
    monkey: str,
    rois=("V1", "V4", "IT"),
    quality_mode="corrs",  # "corrs"
    only_good=True,
    show=True,
):
    """
    Layout:
      - Top row (single axis spanning): all ROIs together
        * ROI-specific colormap family: V1=Reds, V4=Blues, IT=Greens
        * color intensity encodes signal quality (corrs)
        * 3 colorbars (one per ROI colormap)
        * normalization computed globally from all (plotted) data across ROIs
      - Bottom row: one axis per ROI
        * color encodes best Inception layer depth (discrete blue->orange)
        * shared discrete colorbar
    """

    # ---------- load per ROI ----------
    per_roi = {}
    for roi in rois:
        result = build_best_layer_map_for_roi(rf_dir, monkey, roi)
        per_roi[roi] = result if result is not None else None

    # ---------- helpers ----------
    def _get_q(d):
        if quality_mode == "corrs":
            return d["best_corr"]
        else:
            raise ValueError("quality_mode must be 'corrs'")

    def _mask_good(d):
        if not only_good:
            return np.ones_like(d["best_corr"], dtype=bool)
        return (d["best_corr"] > 0.0)

    def _decorate_axis(ax):
        # Hardcoded to exactly 8 degrees on all sides
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-8, 8)
        ax.set_ylim(-8, 8)
        
        # Explicitly set the tick marks for both x and y to every 2 units
        ticks = np.arange(-8, 9, 2)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)

        ax.axhline(0, color="0.7", linewidth=0.8, zorder=0)
        ax.axvline(0, color="0.7", linewidth=0.8, zorder=0)
        for r in np.arange(2, 8 + 0.1, 2):
            ax.add_patch(Circle((0, 0), r, fill=False, edgecolor="0.7", linewidth=0.8, zorder=0))

    # ---------- global normalization across *plotted* points ----------
    # all_quality = []
    # for roi in rois:
    #     d = per_roi[roi]
    #     m = _mask_good(d)
    #     raw = _get_q(d)
    #     q = raw[m]
    #     if q.size:
    #         all_quality.append(q)
    # if len(all_quality) == 0:
    #     qvmin, qvmax = 0.0, 1.0
    # else:
    #     all_quality = np.concatenate(all_quality)
    #     qvmin = float(np.nanmin(all_quality))
    #     qvmax = float(np.nanmax(all_quality))
    #     if (not np.isfinite(qvmin)) or (not np.isfinite(qvmax)) or np.isclose(qvmin, qvmax):
    #         qvmin, qvmax = 0.0, 1.0
    # qnorm = mcolors.Normalize(vmin=qvmin, vmax=qvmax, clip=True)

    # ---------- global normalization across *plotted* points ----------
    qvmin, qvmax = 0.0, 1.0
    qnorm = mcolors.Normalize(vmin=0.0, vmax=1.0, clip=True)

    # ---------- bottom layer colormap: discrete blue->orange ----------
    layer_cmap = _make_blue_to_orange_discrete_cmap(len(LAYER_ORDER))
    layer_bounds = np.arange(len(LAYER_ORDER) + 1) - 0.5
    layer_norm = mcolors.BoundaryNorm(layer_bounds, layer_cmap.N)

    # ---------- ROI color families for TOP ----------
    roi_cmap = {
        "V1": plt.cm.Reds,
        "V4": plt.cm.Blues,
        "IT": plt.cm.Greens,
    }
    fallback_cmaps = [plt.cm.Reds, plt.cm.Blues, plt.cm.Greens, plt.cm.Purples, plt.cm.Oranges]

    # ---------- figure layout: 2 rows, top spans all cols ----------
    ncols = len(rois)
    fig = plt.figure(figsize=(4.2 * ncols, 8.0))
    gs = gridspec.GridSpec(2, ncols, height_ratios=[1.25, 1.0], hspace=0.25, wspace=0.15)

    ax_top = fig.add_subplot(gs[0, :])
    # IMPORTANT: Removed 'sharex' and 'sharey' to prevent Matplotlib from cropping equal-aspect axes 
    ax_bottom = [fig.add_subplot(gs[1, i]) for i in range(ncols)]

    # =========================
    # TOP: all ROIs together
    # =========================
    
    # Decorate axis BEFORE drawing points
    _decorate_axis(ax_top)
    
    for i, roi in enumerate(rois):
        d = per_roi[roi]
        m = _mask_good(d)

        x = d["xdeg"][m]
        y = d["ydeg"][m]
        q = _get_q(d)[m]

        print("all quality values: ", np.average(np.array(q)))
        print(f"Points with correlation < 0: {np.sum(q < 0)}")

        out_of_bounds = np.sum((np.abs(x) > 8) | (np.abs(y) > 8))
        print(f"Points out of bounds (|x| > 8 or |y| > 8): {out_of_bounds}")

        # fig_q, ax_q = plt.subplots(figsize=(10, 4))
        # electrode_ids = np.arange(len(q))
        # ax_q.bar(electrode_ids, q, width=0.8)
        # ax_q.set_xlabel("Electrode ID")
        # ax_q.set_ylabel("Correlation (quality)")
        # ax_q.set_title(f"{roi} — Quality per electrode")
        # ax_q.grid(True, alpha=0.3, axis='y')
        # plt.tight_layout()
        # plt.show()
        # plt.close(fig_q)

        # exit()

        # print("all x coordinations: ", [f"{val:.2f}" for val in x])
        # print("all y coordinations: ", [f"{val:.2f}" for val in y])

        cmap = roi_cmap.get(roi, fallback_cmaps[i % len(fallback_cmaps)])

        ax_top.scatter(
            x, y,
            s=12,
            c=q,
            cmap=cmap,
            norm=qnorm,
            marker=ROI_MARKER.get(roi, "o"),
            edgecolors="black",
            linewidths=0.3,
            alpha=0.9,
            zorder=3, # Explicitly draw on top of grid lines
            label=roi
        )

    ax_top.set_title(f"All ROIs — mode: {quality_mode} - intensity follows global norm")
    ax_top.set_xlabel("x (deg)")
    ax_top.set_ylabel("y (deg)")
    ax_top.legend(frameon=False, title="ROI")
    

    # --- separate colorbars on the right ---
    divider = make_axes_locatable(ax_top)
    cbar_axes = [divider.append_axes("right", size="2.8%", pad=0.7) for _ in rois]
    
    for roi, cax in zip(rois, cbar_axes):
        cmap = roi_cmap.get(roi, plt.cm.viridis)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=qnorm)
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax)
        cb.set_label(f"[{roi}] correlation between prediction and GT")
        print("qvmin, qvmax: ", qvmin, qvmax)
        cax.set_ylim(qvmin, qvmax)

    # =========================
    # BOTTOM: per ROI, color = best layer depth
    # =========================
    for ax, roi in zip(ax_bottom, rois):
        d = per_roi[roi]
        m = _mask_good(d)

        x = d["xdeg"][m]
        y = d["ydeg"][m]
        li = d["best_layer_global_idx"][m]
        
        # Decorate axis BEFORE drawing points
        _decorate_axis(ax)

        ax.scatter(
            x, y,
            s=12,
            c=li,
            cmap=layer_cmap,
            norm=layer_norm,
            marker="o",
            edgecolors="black",
            linewidths=0.3,
            alpha=0.9,
            zorder=3 # Explicitly draw on top of grid lines
        )

        ax.set_title(f"{roi}: best Inception layer depth")
        ax.set_xlabel("x (deg)")
        if ax is ax_bottom[0]:
            ax.set_ylabel("y (deg)")

    # shared discrete colorbar with layer labels
    sm_layer = plt.cm.ScalarMappable(cmap=layer_cmap, norm=layer_norm)
    sm_layer.set_array([])
    cbar = fig.colorbar(
        sm_layer,
        ax=ax_bottom,
        fraction=0.03,
        pad=0.02,
        ticks=np.arange(len(LAYER_ORDER))
    )
    cbar.ax.set_yticklabels(LAYER_ORDER)
    cbar.set_label("InceptionV1 layer (shallow → deep)")

    # plt.tight_layout()
    if show:
        plt.show()


if __name__ == "__main__":
    BASE_RF_ROOT = "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/RF_estimation"
    MONKEYS = ("N", "F")
    ROIS = ("V1", "V4", "IT")
    best_layer_cache = build_best_layer_cache(
        base_rf_root=BASE_RF_ROOT,
        monkeys=MONKEYS,
        rois=ROIS,
    )
    print_final_corr_summary_from_cache(
        cache=best_layer_cache,
        monkeys=MONKEYS,
        rois=ROIS,
        only_good=True,
    )
    plot_rf_map_all_conditions(
        base_rf_root=BASE_RF_ROOT,
        monkeys=MONKEYS,
        rois=ROIS,
        only_good=True,
        best_layer_cache=best_layer_cache,
        show=False,
    )
    plot_cv_corrs_per_layer_paper_style(
        base_rf_root=BASE_RF_ROOT,
        monkeys=MONKEYS,
        rois=ROIS,
        show=False,
    )
    plt.show()
