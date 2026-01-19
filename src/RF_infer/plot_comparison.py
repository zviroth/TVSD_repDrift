import os, glob, pickle
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.colors as mcolors


def plot_RF_from_one_pkl(
    pkl_path,
    lim=None,
    title="RF centers (fovea-centered)",
    corr_range=None,          # e.g. (0.0, 1.0) or None to auto
    mode='reliab',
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

    if mode=='corrs':
        goods_corrs_neurons = np.array(d["meta"]["goods"]) #get index of good neurons based on corr calculted by npc.good_neurons
        corrs = np.array(d["neurons"]["corrs"]) #get all corrs data for each neuron
        index = corrs
        #if you plot only good neurons:
        # index = corrs[goods_corrs_neurons]
        # cx = cx[goods_corrs_neurons]
        # cy = cy[goods_corrs_neurons]
    elif mode=='reliab':
        goods_reliab_neurons = np.array(d["meta"]["channel_mask"]) #get index of good neurons based on reliablity calculated by check_signal
        reliab = np.array(d["meta"]["mean_reliab"]) #get all reliability data for each neuron
        index = reliab
        #if you plot only good neurons:
        # index = reliab[goods_reliab_neurons]
        # cx = cx[goods_reliab_neurons]
        # cy = cy[goods_reliab_neurons]
    else:
        print("The given mode is not supported!")
        exit()

    # normalization: either fixed or auto from data
    if corr_range is None:
        vmin = float(np.nanmin(index))
        vmax = float(np.nanmax(index))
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
        c=index,     # intensity from corrs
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
    cbar.set_label(f"index ({roi})")

    plt.show()


def plot_all_RF_from_pkls(
    pkl_paths_or_dir,
    lim=None,
    title="RF centers (Ws, fovea-centered)",
    corr_range=None,          # e.g. (0.0, 1.0) or None to auto
    mode='reliab',
    only_good=False,
    both=False,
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
    all_index = []
    loaded = []

    for p in pkl_paths:
        with open(p, "rb") as f:
            d = pickle.load(f)
        roi = d["meta"]["roi"][0]
        if roi not in rois:
            continue

        #1. get coordinate of inferred RF center location
        # cx = np.array(d["neurons"]["center_img_fovea_px"]["x"])
        # cy = np.array(d["neurons"]["center_img_fovea_px"]["y"])
        cx = np.rad2deg(np.array(d["neurons"]["center_img_radian"]["x"]))
        cy = np.rad2deg(np.array(d["neurons"]["center_img_radian"]["y"]))
        
        print("loaded cx, cy: ", cx.shape, cy.shape) #should be all

        #2. decide which index you use in plots
        goods_neurons = {}
        goods_neurons["corrs"] = np.array(d["meta"]["goods"]) #get index of good neurons based on corr calculted by npc.good_neurons
        goods_neurons["reliab"] = np.array(d["meta"]["channel_mask"]) #get index of good neurons based on reliablity calculated by check_signal

        if mode=='corrs':
            corrs = np.array(d["neurons"]["corrs"]) #get all corrs data for each neuron
            index=corrs
        elif mode=='reliab':
            reliab = np.array(d["meta"]["mean_reliab"]) #get all reliability data for each neuron
            index=reliab
        else:
            print("The given mode is not supported!")
            exit()

        if only_good and not both: #if you plot only good neurons:
            index = reliab[goods_neurons[mode]] #and corrs = 
            cx = cx[goods_neurons[mode]]
            cy = cy[goods_neurons[mode]]
        elif only_good and both:
            reliab = np.asarray(d["meta"]["mean_reliab"])
            mask_corr_full = np.zeros(reliab.shape[0], dtype=bool)
            mask_corr_full[goods_neurons["corrs"]] = True
            index = reliab[(mask_corr_full) & (goods_neurons["reliab"])] #and corrs = 
            cx = cx[(mask_corr_full) & (goods_neurons["reliab"])]
            cy = cy[(mask_corr_full) & (goods_neurons["reliab"])]

        print("used cx, cy: ", cx.shape, cy.shape)
        loaded.append((roi, cx, cy, index))
        all_index.append(index)

    if len(loaded) == 0:
        print("No matching ROI data found.")
        return

    all_index = np.concatenate(all_index) if len(all_index) else np.array([0, 1])

    # normalization: either fixed (recommended) or auto from data
    if corr_range is None:
        vmin = float(np.nanmin(all_index))
        vmax = float(np.nanmax(all_index))
        if np.isclose(vmin, vmax):
            vmax = vmin + 1e-6
    else:
        vmin, vmax = corr_range

    norm = mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)

    # scatter per ROI using the same norm so intensity is comparable across ROIs
    roi_mappables = {}
    for roi, cx, cy, index in loaded:
        cmap = roi_cmap.get(roi, plt.cm.Greys)
        sc = ax.scatter(
            cx, cy,
            s=10,
            alpha=0.85,
            c=index,          # <-- intensity from index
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

    pads = {"V1": 0.05, "V4": 0.05, "IT": 0.03}  # tweak if needed
    for roi in rois:
        if roi in roi_mappables:
            cbar = fig.colorbar(roi_mappables[roi], ax=ax, fraction=0.046, pad=pads[roi])
            cbar.set_label(f"{mode} ({roi})")

    from matplotlib.patches import Circle
    rings = np.arange(2, 10, 2)  # 1..10 deg (edit as you like)
    for r in rings:
        ax.add_patch(Circle((0, 0), r, fill=False, edgecolor='0.7', linewidth=0.8, zorder=0))

    # (optional) make the main axes lines grey and behind points
    ax.axhline(0, color='0.7', linewidth=0.8, zorder=0)
    ax.axvline(0, color='0.7', linewidth=0.8, zorder=0)


    plt.show()

# --- call example (directory) ---
RF_dir = "/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/RF_estimation/Jan_13th_2125" #monkeyF
# RF_dir = "/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/RF_estimation/Jan_5th_1004" #monkeyN
lim = 8
plot_all_RF_from_pkls(RF_dir, lim=(-lim, lim, -lim, lim), mode='reliab', only_good=True, both=True)

for region in ["IT", "V4", "V1"]:
    plot_RF_from_one_pkl(
        f"{RF_dir}/RF_centers_['F']_['{region}'].pkl",
        lim=(-lim, lim, -lim, lim)
    )