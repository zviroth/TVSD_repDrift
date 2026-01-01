import numpy as np
import matplotlib.pyplot as plt



def plot_all_RF(cx, cy, equal_aspect=False, max_lim = False):

    cx = np.asarray(cx, dtype=float).ravel()
    cy = np.asarray(cy, dtype=float).ravel()

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.scatter([0], [0], s=80, marker="x", label="fovea (0,0)")

    ax.scatter(cx, cy, s=30, alpha=0.9, label="RF centers")

    maxs = [float(np.max(np.abs(cx))), float(np.max(np.abs(cy)))]
    xlim, ylim = np.max(maxs), np.max(maxs)

    # if max_lim:
    #     xlim = float(np.max(np.abs(cx))) if cx.size else 1.0
    #     ylim = float(np.max(np.abs(cy))) if cy.size else 1.0
    # else:
    #     xlim = 10
    #     ylim = 10

    ax.set_xlim(-xlim, xlim)
    ax.set_ylim(-ylim, ylim)

    # axes lines
    ax.axhline(0, linewidth=1)
    ax.axvline(0, linewidth=1)

    ax.set_aspect("equal" if equal_aspect else "auto")

    ax.set_xlabel("cx (px, fovea-centered)")
    ax.set_ylabel("cy (px, fovea-centered)")
    ax.set_title("RF centers relative to fovea")
    ax.legend(frameon=False)

    plt.show()


# d = np.load("/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/RF_estimation/rf_centers_fovea.npy", allow_pickle=True).item()
# centrex = d["cx"]
# centrey = d["cy"]

# plot_all_RF(cx=centrex, cy=centrey, line_plots=True)
