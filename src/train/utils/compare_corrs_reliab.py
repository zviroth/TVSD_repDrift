import os
import pickle
import numpy as np
import matplotlib.pyplot as plt


def plot_corr_and_reliability(corrs, mean_reliab, title="corr & reliability", reliab_thr=0.3,
                              roi_bounds=None, roi_order=None):
    """
    roi_bounds: list of cumulative end indices, e.g. [nV1, nV1+nIT, nV1+nIT+nV4]
    roi_order:  list of ROI names matching the segments, e.g. ["V1","IT","V4"]
    """
    corrs = np.asarray(corrs, dtype=float)
    mean_reliab = np.asarray(mean_reliab, dtype=float)
    x = np.arange(len(corrs))

    bad = mean_reliab < reliab_thr
    colors = np.where(bad, "red", "C0")  # red if unreliable, else default

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(14, 6))

    ax1.bar(x, corrs, color=colors)
    ax1.set_ylabel("corr")
    ax1.set_title(title)

    ax2.bar(x, mean_reliab, color=colors)
    ax2.axhline(reliab_thr, linestyle="--", linewidth=1)
    ax2.set_ylabel("reliability")
    ax2.set_xlabel("electrode (concatenated across ROIs)")

    # ROI separators + labels
    if roi_bounds is not None and roi_order is not None and len(roi_bounds) == len(roi_order):
        # vertical lines at boundaries (except final end)
        for b in roi_bounds[:-1]:
            ax1.axvline(b - 0.5, linestyle=":", linewidth=1)
            ax2.axvline(b - 0.5, linestyle=":", linewidth=1)

        # label each ROI at segment midpoint
        starts = [0] + roi_bounds[:-1]
        mids = [(s + e - 1) / 2 for s, e in zip(starts, roi_bounds)]
        ax2.set_xticks(mids)
        ax2.set_xticklabels(roi_order)

    plt.tight_layout()
    plt.show()


def load_roi_pkl(rf_dir, name, roi):
    """
    Loads RF_centers_{name}_{roi}.pkl and returns (corrs, mean_reliab).
    """
    pkl_path = os.path.join(rf_dir, f"RF_centers_['{name}']_['{roi}'].pkl")
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"Missing: {pkl_path}")

    with open(pkl_path, "rb") as f:
        d = pickle.load(f)

    # --- Extract ---
    # corrs are stored per-neuron/electrode in save_dict["neurons"]["corrs"]
    corrs = np.asarray(d["neurons"]["corrs"], dtype=float)

    # mean_reliab is stored in save_dict["meta"]["mean_reliab"]
    mean_reliab = np.asarray(d["meta"]["mean_reliab"], dtype=float)

    # Common sanity check: lengths should match (if not, truncate to min)
    if len(corrs) != len(mean_reliab):
        m = min(len(corrs), len(mean_reliab))
        print(f"[Warn] Length mismatch in {roi}: corrs={len(corrs)} mean_reliab={len(mean_reliab)} -> trunc to {m}")
        corrs = corrs[:m]
        mean_reliab = mean_reliab[:m]

    return corrs, mean_reliab

def main():
    rf_dir = "/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/RF_estimation/Jan_5th_1004_miss_N"
    # rf_dir = "/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/RF_estimation/Jan_4th_2108_all_neurons"
    name = "N"

    # roi_order = ["V1", "IT", "V4"]  # for monkey F
    roi_order = ["V1", "V4", "IT"]  # for monkey N
    all_corrs = []
    all_reliab = []
    roi_bounds = []

    for roi in roi_order:
        corrs, reliab = load_roi_pkl(rf_dir, name, roi)
        all_corrs.append(corrs)
        all_reliab.append(reliab)
        roi_bounds.append(sum(len(x) for x in all_corrs))

        print(f"[Loaded] {roi}: n={len(corrs)}")

    all_corrs = np.concatenate(all_corrs, axis=0)
    all_reliab = np.concatenate(all_reliab, axis=0)

    title = f"{name}: corr & reliability (V1:IT:V4)"
    plot_corr_and_reliability(
        all_corrs,
        all_reliab,
        title=title,
        reliab_thr=0.3,
        roi_bounds=roi_bounds,
        roi_order=roi_order,
    )


if __name__ == "__main__":
    main()
