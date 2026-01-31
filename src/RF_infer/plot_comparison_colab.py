# plot_comparison.py
import os, glob, pickle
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
    # 優先順（radianが空ならpxへフォールバック）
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

        print(f"[Found usable] center dict: {k} (len={xr.size})")
        return k, neurons[k]

    return None, None


def _load_rf_pkl(pkl_path: str) -> dict:
    with open(pkl_path, "rb") as f:
        d = pickle.load(f)
    return d

def _extract_layer_from_fname(pkl_path: str) -> str:
    # RF_centers_F_V1_mixed4c.pkl -> mixed4c
    base = os.path.basename(pkl_path)
    layer = base.replace(".pkl", "").split("_")[-1]
    return layer

def _make_blue_to_orange_discrete_cmap(n: int) -> ListedColormap:
    # linear interpolation between a blue and orange
    c0 = np.array(mcolors.to_rgb("tab:orange"))
    c1 = np.array(mcolors.to_rgb("tab:blue"))
    cols = [tuple(c0 * (1 - t) + c1 * t) for t in np.linspace(0, 1, n)]
    return ListedColormap(cols, name="orange_blue_discrete")

def build_best_layer_map_for_roi(rf_dir: str, monkey: str, roi: str):
    patt = os.path.join(rf_dir, f"RF_centers_{monkey}_{roi}_*.pkl")
    pkl_paths = sorted(glob.glob(patt))
    if len(pkl_paths) == 0:
        raise FileNotFoundError(f"No pkl found for ROI={roi}: {patt}")

    layers = []
    corrs_list, x_list, y_list = [], [], []
    reliab = None

    skipped = []   # (path, reason)

    for p in pkl_paths:
        d = _load_rf_pkl(p)
        layer = _extract_layer_from_fname(p)

        # print(f"[Loading] {p} (Inception layer={layer}")

        # layer filter
        if layer not in LAYER_ORDER:
            print(f"[Skip] layer '{layer}' not in LAYER_ORDER")
            skipped.append((p, f"layer '{layer}' not in LAYER_ORDER"))
            continue

        if "neurons" not in d:
            print(f"[Skip] missing key: 'neurons'")
            skipped.append((p, "missing key: 'neurons'"))
            continue
        neurons = d["neurons"]

        # corrs
        if "corrs" not in neurons:
            print(f"[Skip] missing key: neurons['corrs']")
            skipped.append((p, "missing key: neurons['corrs']"))
            continue
        corrs = np.asarray(neurons["corrs"], dtype=float)
        if corrs.size == 0:
            print(f"[Skip] neurons['corrs'] is empty (0 electrodes)")
            skipped.append((p, "neurons['corrs'] is empty (0 electrodes)"))
            continue

        # centers
        center_key, center = _pick_center_dict(neurons)
        if center is None:
            print(f"[Skip] missing center dict {center_key}")
            skipped.append((p, "missing center dict (center_img_radian / center_img_fovea_px / center_Ws_fovea_px)"))
            continue

        xr = np.asarray(center["x"], dtype=float)
        yr = np.asarray(center["y"], dtype=float)
        if xr.size == 0 or yr.size == 0:
            print(f"[Skip] {center_key} has empty x/y")
            skipped.append((p, f"{center_key} has empty x/y"))
            continue

        # 長さ整合性チェック（ここ大事）
        n = corrs.size
        if xr.size != n or yr.size != n:
            print(f"[Skip] length mismatch: corrs={n}, x={xr.size}, y={yr.size}")
            skipped.append((p, f"length mismatch: corrs={n}, x={xr.size}, y={yr.size}"))
            continue

        # reliability (meta)
        if reliab is None:
            if "meta" in d and "mean_reliab" in d["meta"]:
                reliab = np.asarray(d["meta"]["mean_reliab"], dtype=float)
            else:
                reliab = np.full(n, np.nan, dtype=float)  # ない場合も落ちないように
        # reliab の長さも合わせる（違う場合は nan で埋める）
        if reliab.size != n:
            reliab = np.full(n, np.nan, dtype=float)

        # radian -> deg（center_img_radian のときだけ）
        if center_key == "center_img_radian":
            x = np.rad2deg(xr)
            y = np.rad2deg(yr)
        else:
            # px系やWs系は「単位不明」なのでそのまま（必要ならここで変換）
            x = xr
            y = yr

        layers.append(layer)
        corrs_list.append(corrs)
        x_list.append(x)
        y_list.append(y)

    print("layers: ", layers)
    if len(layers) == 0:
        msg = [f"[ROI={roi}] No usable layer pkls found."]
        msg.append("Skipped files:")
        msg += [f"  - {pp}: {reason}" for pp, reason in skipped[:50]]
        raise RuntimeError("\n".join(msg))

    # stack
    C = np.vstack(corrs_list)
    X = np.vstack(x_list)
    Y = np.vstack(y_list)

    if C.shape[1] == 0:
        msg = [f"[ROI={roi}] Electrode dimension is 0 after loading. (C shape={C.shape})"]
        msg.append("This usually means your saved RF pkls contain empty 'neurons.corrs'.")
        msg.append("Skipped files:")
        msg += [f"  - {pp}: {reason}" for pp, reason in skipped[:50]]
        raise RuntimeError("\n".join(msg))

    n = C.shape[1]
    best_li = np.nanargmax(C, axis=0)
    best_corr = C[best_li, np.arange(n)]
    best_x = X[best_li, np.arange(n)]
    best_y = Y[best_li, np.arange(n)]
    best_layer = [layers[i] for i in best_li]

    layer_to_global_idx = {l: i for i, l in enumerate(LAYER_ORDER)}
    best_layer_global_idx = np.array([layer_to_global_idx[l] for l in best_layer], dtype=int)

    return {
        "roi": roi,
        "layers_loaded": layers,
        "best_layer": best_layer,
        "best_layer_global_idx": best_layer_global_idx,
        "best_corr": best_corr,
        "reliab": reliab,
        "xdeg": best_x,
        "ydeg": best_y,
        "skipped": skipped,  # デバッグ用に残す
    }


import matplotlib.gridspec as gridspec

def _add_axes_decorations(ax, lim_deg):
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-lim_deg, lim_deg)
    ax.set_ylim(-lim_deg, lim_deg)
    ax.axhline(0, color="0.7", linewidth=0.8, zorder=0)
    ax.axvline(0, color="0.7", linewidth=0.8, zorder=0)
    for r in np.arange(2, lim_deg + 0.1, 2):
        ax.add_patch(Circle((0, 0), r, fill=False, edgecolor="0.7", linewidth=0.8, zorder=0))



def plot_final_rf_map(
    rf_dir: str,
    monkey: str,
    rois=("V1", "V4", "IT"),
    lim_deg=8,
    reliab_thr=0.3,
    quality_mode="corrs",  # "corrs" | "reliab" | "both"
    only_good=True,
):
    """
    Layout:
      - Top row (single axis spanning): all ROIs together
        * ROI-specific colormap family: V1=Reds, V4=Blues, IT=Greens
        * color intensity encodes signal quality (corrs / reliab / both)
        * 3 colorbars (one per ROI colormap)
        * normalization computed globally from all (plotted) data across ROIs
      - Bottom row: one axis per ROI
        * color encodes best Inception layer depth (discrete blue->orange)
        * shared discrete colorbar

    Note: rois is expected to be 3 for "4 figures" (1 + 3).
          If rois has different length, panels become 1 + len(rois).
    """

    # ---------- load per ROI (same behavior as before) ----------
    per_roi = {}
    for roi in rois:
        per_roi[roi] = build_best_layer_map_for_roi(rf_dir, monkey, roi)

    # ---------- helpers ----------
    def _get_q(d):
        if quality_mode == "corrs":
            return d["best_corr"]
        elif quality_mode == "reliab":
            return d["reliab"]
        elif quality_mode == "both":
            return d["best_corr"] * d["reliab"]
        else:
            raise ValueError("quality_mode must be 'corrs'|'reliab'|'both'")

    def _mask_good(d):
        if not only_good:
            return np.ones_like(d["best_corr"], dtype=bool)
        return (d["best_corr"] > 0) & (d["reliab"] >= reliab_thr)

    def _decorate_axis(ax):
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(-lim_deg, lim_deg)
        ax.set_ylim(-lim_deg, lim_deg)
        ax.axhline(0, color="0.7", linewidth=0.8, zorder=0)
        ax.axvline(0, color="0.7", linewidth=0.8, zorder=0)
        for r in np.arange(2, lim_deg + 0.1, 2):
            ax.add_patch(Circle((0, 0), r, fill=False, edgecolor="0.7", linewidth=0.8, zorder=0))

    # ---------- global normalization across *plotted* points (requested) ----------
    all_quality = []
    for roi in rois:
        d = per_roi[roi]
        m = _mask_good(d)
        q = _get_q(d)[m]
        if q.size:
            all_quality.append(q)
    if len(all_quality) == 0:
        qvmin, qvmax = 0.0, 1.0
    else:
        all_quality = np.concatenate(all_quality)
        qvmin = float(np.nanmin(all_quality))
        qvmax = float(np.nanmax(all_quality))
        if (not np.isfinite(qvmin)) or (not np.isfinite(qvmax)) or np.isclose(qvmin, qvmax):
            qvmin, qvmax = 0.0, 1.0
    qnorm = mcolors.Normalize(vmin=qvmin, vmax=qvmax, clip=True)

    # ---------- bottom layer colormap: discrete blue->orange (same as before) ----------
    layer_cmap = _make_blue_to_orange_discrete_cmap(len(LAYER_ORDER))
    layer_bounds = np.arange(len(LAYER_ORDER) + 1) - 0.5
    layer_norm = mcolors.BoundaryNorm(layer_bounds, layer_cmap.N)

    # ---------- ROI color families for TOP (requested) ----------
    roi_cmap = {
        "V1": plt.cm.Reds,
        "V4": plt.cm.Blues,
        "IT": plt.cm.Greens,
    }
    # fallback if rois contains other names
    fallback_cmaps = [plt.cm.Reds, plt.cm.Blues, plt.cm.Greens, plt.cm.Purples, plt.cm.Oranges]

    # ---------- figure layout: 2 rows, top spans all cols ----------
    ncols = len(rois)
    fig = plt.figure(figsize=(4.2 * ncols, 8.0))
    gs = gridspec.GridSpec(2, ncols, height_ratios=[1.25, 1.0], hspace=0.25, wspace=0.15)

    ax_top = fig.add_subplot(gs[0, :])
    ax_bottom = [fig.add_subplot(gs[1, i], sharex=ax_top, sharey=ax_top) for i in range(ncols)]

    # =========================
    # TOP: all ROIs together, ROI-specific cmap, intensity = quality, 3 colorbars
    # =========================
    for i, roi in enumerate(rois):
        d = per_roi[roi]
        m = _mask_good(d)

        x = d["xdeg"][m]
        y = d["ydeg"][m]
        q = _get_q(d)[m]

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
            label=roi
        )

    ax_top.set_title(f"All ROIs — mode: {quality_mode} - intensity follow global norm")
    ax_top.set_xlabel("x (deg)")
    ax_top.set_ylabel("y (deg)")
    _decorate_axis(ax_top)
    ax_top.legend(frameon=False, title="ROI")

    # --- 3 separate colorbars on the right (one per ROI colormap) ---
    divider = make_axes_locatable(ax_top)

    # create one cbar axis per ROI (supports len(rois) != 3 too)

    cbar_axes = [
        divider.append_axes("right", size="2.8%", pad=0.7),
        divider.append_axes("right", size="2.8%", pad=0.7),
        divider.append_axes("right", size="2.8%", pad=0.7),
    ]
    
    for roi, cax in zip(rois, cbar_axes):
        cmap = roi_cmap.get(roi, plt.cm.viridis)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=qnorm)
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax)
        cb.set_label(f"{roi} quality")

    # =========================
    # BOTTOM: per ROI, color = best layer depth (discrete), shared colorbar
    # =========================
    for ax, roi in zip(ax_bottom, rois):
        d = per_roi[roi]
        m = _mask_good(d)

        x = d["xdeg"][m]
        y = d["ydeg"][m]
        li = d["best_layer_global_idx"][m]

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
        )

        ax.set_title(f"{roi}: best Inception layer depth")
        ax.set_xlabel("x (deg)")
        if ax is ax_bottom[0]:
            ax.set_ylabel("y (deg)")
        _decorate_axis(ax)

    # shared discrete colorbar with layer labels (bottom row)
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

    plt.tight_layout()
    plt.show()




if __name__ == "__main__":
    # Example (Colab / Drive):
    for monkey_ID in ["F"]:
        rf_dir = f"/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/{monkey_ID}"
        # rf_dir = "./RF_estimation"  # change me
        plot_final_rf_map(
            rf_dir=rf_dir,
            monkey=monkey_ID,
            rois=["V1", "V4", "IT"],
            lim_deg=8,
            reliab_thr=0.3,
            quality_mode="corrs",  # or "reliab" or "both"
            only_good=True,
        )
