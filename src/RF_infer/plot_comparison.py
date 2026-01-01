import os, glob, pickle
import matplotlib.pyplot as plt
import numpy as np

def plot_all_RF_from_pkls(pkl_paths_or_dir, rois=("V1","V4","IT"), lim=None, title="RF centers (Ws, fovea-centered)"):
    """
    pkl_paths_or_dir: list of pkl paths OR a directory containing RF_centers_*.pkl
    lim: None or tuple (xmin, xmax, ymin, ymax)
    """
    # collect pkl paths
    if isinstance(pkl_paths_or_dir, (list, tuple)):
        pkl_paths = list(pkl_paths_or_dir)
    else:
        pkl_paths = sorted(glob.glob(os.path.join(pkl_paths_or_dir, "*.pkl")))

    print("pkl_paths: ", pkl_paths)

    fig, ax = plt.subplots(figsize=(5, 5))

    color_map = {
        "V1": "red",
        "V4": "blue",
        "IT": "green",
    }


    for p in pkl_paths:
        with open(p, "rb") as f:
            d = pickle.load(f)

        roi = d["meta"]["roi"][0]
        print(f"Loaded {p}, keys: {list(d.keys())}, ROI: {roi}")

        cx = np.array(d["neurons"]["center_Ws_fovea_px"]["x"])
        cy = np.array(d["neurons"]["center_Ws_fovea_px"]["y"])

        print("shape of cx, cy:", cx.shape, cy.shape)

        ax.scatter(cx, cy, s=10, alpha=0.7, label=roi, c=color_map.get(roi, "black"))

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

    # de-duplicate legend entries (same ROI across multiple pkls)
    handles, labels = ax.get_legend_handles_labels()
    uniq = {}
    for h, lab in zip(handles, labels):
        if lab not in uniq:
            uniq[lab] = h
    ax.legend(uniq.values(), uniq.keys(), frameon=False)

    plt.show()


# --- call example (directory) ---
RF_dir = "/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/RF_estimation/Dec_31st"
lim = 15
plot_all_RF_from_pkls(RF_dir, lim=(-lim, lim, -lim, lim))