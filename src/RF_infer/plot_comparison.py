import os, glob, pickle
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.colors as mcolors


def plot_RF_from_one_pkl(
    pkl_path,
    lim=None,
    title="RF centers (fovea-centered)",
    corr_range=None,          # e.g. (0.0, 1.0) or None to auto
):
    with open(pkl_path, "rb") as f:
        d = pickle.load(f)

    roi = d["meta"]["roi"][0]

    # ROI-specific colormaps (light -> dark)
    roi_cmap = {
        "V1": plt.cm.Reds,
        "V4": plt.cm.Blues,
        "IT": plt.cm.Greens,
    }
    cmap = roi_cmap.get(roi, plt.cm.Greys)

    cx = np.array(d["neurons"]["center_img_fovea_px"]["x"])
    cy = np.array(d["neurons"]["center_img_fovea_px"]["y"])

    corrs = np.array(d["neurons"]["corrs"])
    goods = np.array(d["neurons"]["goods"])

    # corrs only for used neurons
    corrs_used = corrs[goods]

    # normalization: either fixed or auto from data
    if corr_range is None:
        vmin = float(np.nanmin(corrs_used))
        vmax = float(np.nanmax(corrs_used))
        if np.isclose(vmin, vmax):
            vmax = vmin + 1e-6
    else:
        vmin, vmax = corr_range

    norm = mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)

    fig, ax = plt.subplots(figsize=(5, 5))

    sc = ax.scatter(
        cx, cy,
        s=10,
        alpha=0.85,
        c=corrs_used,     # intensity from corrs
        cmap=cmap,        # ROI-specific color family
        norm=norm,
        edgecolors="black",
        linewidths=0.3,
        label=roi
    )

    ax.set_title(f"{title} ({roi})")
    ax.set_xlabel("center_x (px, fovea-centered)")
    ax.set_ylabel("center_y (px, fovea-centered)")
    ax.axhline(0, linewidth=0.8)
    ax.axvline(0, linewidth=0.8)
    ax.set_aspect("equal", adjustable="box")

    if lim is not None:
        xmin, xmax, ymin, ymax = lim
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

    ax.legend(frameon=False)

    cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cbar.set_label(f"corrs ({roi})")

    plt.show()


def plot_all_RF_from_pkls(
    pkl_paths_or_dir,
    lim=None,
    title="RF centers (Ws, fovea-centered)",
    corr_range=None,          # e.g. (0.0, 1.0) or None to auto
):
    
    rois=("V1","V4","IT")
    
    # collect pkl paths
    if isinstance(pkl_paths_or_dir, (list, tuple)):
        pkl_paths = list(pkl_paths_or_dir)
    else:
        pkl_paths = sorted(glob.glob(os.path.join(pkl_paths_or_dir, "*.pkl")))

    print("pkl_paths: ", pkl_paths)

    fig, ax = plt.subplots(figsize=(5, 5))

    # ROI-specific colormaps (light -> dark)
    roi_cmap = {
        "V1": plt.cm.Reds,
        "V4": plt.cm.Blues,
        "IT": plt.cm.Greens,
    }

    # Collect all corrs first if you want a single shared normalization
    all_corrs = []
    loaded = []
    for p in pkl_paths:
        with open(p, "rb") as f:
            d = pickle.load(f)
        roi = d["meta"]["roi"][0]
        if roi not in rois:
            continue

        cx = np.array(d["neurons"]["center_img_fovea_px"]["x"])
        cy = np.array(d["neurons"]["center_img_fovea_px"]["y"])
        corrs = np.array(d["neurons"]["corrs"])
        goods = np.array(d["neurons"]["goods"])
        corrs_used = corrs[goods]

        loaded.append((roi, cx, cy, corrs_used))
        all_corrs.append(corrs_used)

    if len(loaded) == 0:
        print("No matching ROI data found.")
        return

    all_corrs = np.concatenate(all_corrs) if len(all_corrs) else np.array([0, 1])

    # normalization: either fixed (recommended) or auto from data
    if corr_range is None:
        vmin = float(np.nanmin(all_corrs))
        vmax = float(np.nanmax(all_corrs))
        if np.isclose(vmin, vmax):
            vmax = vmin + 1e-6
    else:
        vmin, vmax = corr_range

    norm = mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)

    # scatter per ROI using the same norm so intensity is comparable across ROIs
    last_mappable = None
    roi_mappables = {}
    for roi, cx, cy, corrs in loaded:
        cmap = roi_cmap.get(roi, plt.cm.Greys)
        sc = ax.scatter(
            cx, cy,
            s=10,
            alpha=0.85,
            c=corrs,          # <-- intensity from corrs
            cmap=cmap,        # <-- ROI-specific color family
            norm=norm,
            label=roi,
            edgecolors='black',
            linewidths=0.3      # <-- thickness of outline
        )
        roi_mappables[roi] = sc

    ax.set_title(title)
    ax.set_xlabel("centrex_Ws (px, fovea-centered)")
    ax.set_ylabel("centrey_Ws (px, fovea-centered)")
    ax.axhline(0, linewidth=0.8)
    ax.axvline(0, linewidth=0.8)
    ax.set_aspect("equal", adjustable="box")

    if lim is not None:
        xmin, xmax, ymin, ymax = lim
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

    # de-duplicate legend entries
    handles, labels = ax.get_legend_handles_labels()
    uniq = {}
    for h, lab in zip(handles, labels):
        if lab not in uniq:
            uniq[lab] = h
    ax.legend(uniq.values(), uniq.keys(), frameon=False)

    # cbar = fig.colorbar(last_mappable, ax=ax, fraction=0.046, pad=0.04)
    # cbar.set_label("corrs")
    # --- CHANGED: three colorbars (one per ROI) ---
    pads = {"V1": 0.05, "V4": 0.05, "IT": 0.03}  # tweak if needed
    for roi in rois:
        if roi in roi_mappables:
            cbar = fig.colorbar(roi_mappables[roi], ax=ax, fraction=0.046, pad=pads[roi])
            cbar.set_label(f"corrs ({roi})")

    plt.show()

# --- call example (directory) ---
RF_dir = "/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/RF_estimation/Jan_3rd_1703"
lim = 500
plot_all_RF_from_pkls(RF_dir, lim=(-lim, lim, -lim, lim))

for region in ["IT", "V4", "V1"]:
    plot_RF_from_one_pkl(
        f"/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/RF_estimation/Jan_3rd_1703/RF_centers_['F']_['{region}'].pkl",
        lim=(-lim, lim, -lim, lim)
    )