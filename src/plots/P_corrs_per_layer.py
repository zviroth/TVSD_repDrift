import os
import re
import glob
import pickle
import numpy as np
import matplotlib.pyplot as plt
import h5py

# ---- Paths ----
DATA_DIR = "/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data"  # RF_centers_*.pkl のある場所

MAT_PATH = {
    "F": "/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/TVSD/monkeyF/THINGS_normMUA.mat",
    "N": "/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/TVSD/monkeyN/THINGS_normMUA.mat",
}

# ---- Layer order (11 Inception layers) ----
LAYER_ORDER = [
    "conv2d1", "conv2d2",
    "mixed3a", "mixed3b",
    "mixed4a", "mixed4b", "mixed4c", "mixed4d", "mixed4e",
    "mixed5a", "mixed5b",
]

ROIS = ["V1", "V4", "IT"]
MONKEYS = ["N", "F"]

ROI_COLOR = {"V1": "red", "V4": "blue", "IT": "green"}

MAP = {
    "F": {
        "V1": (1, 512),
        "IT": (513, 832),
        "V4": (833, 1024),
        "ALL": (1, 1024),
    },
    "N": {
        "V1": (1, 512),
        "V4": (513, 768),
        "IT": (769, 1024),
        "ALL": (1, 1024),
    },
}


def roi_slice(arr, monkey, roi):
    s, e = MAP[monkey][roi]
    return np.asarray(arr)[s - 1:e]


def _read_h5_dataset(f, key):
    x = f[key][()]
    return np.array(x)


def _collapse_days(arr: np.ndarray) -> np.ndarray:
    """
    oracle/reliab が electrodes×days の場合に electrodes ごとに平均へ。
    MATLAB v7.3 -> h5py だと転置されて (days, electrodes) のこともあるので両対応。
    """
    arr = np.asarray(arr).astype(float)
    if arr.ndim == 2:
        # electrodes の方が大きいことが多い
        if arr.shape[0] > arr.shape[1]:
            # (electrodes, days)
            return np.nanmean(arr, axis=1)
        else:
            # (days, electrodes)
            return np.nanmean(arr, axis=0)
    return arr.reshape(-1)


def load_oracle_and_reliab_from_mat_v73(mat_path: str):
    """
    THINGS_normMUA.mat (v7.3) から oracle と reliab を読む。
    Returns:
      oracle_per_electrode: (n_elec,)
      reliab_per_electrode: (n_elec,)
    """
    with h5py.File(mat_path, "r") as f:
        if "oracle" not in f or "reliab" not in f:
            keys = list(f.keys())
            raise KeyError(f"oracle/reliab not found at root. Available keys: {keys}")

        oracle_raw = _read_h5_dataset(f, "oracle")
        reliab_raw = _read_h5_dataset(f, "reliab")

    oracle = _collapse_days(oracle_raw)
    reliab = _collapse_days(reliab_raw)

    if oracle.shape[0] != reliab.shape[0]:
        raise RuntimeError(f"oracle len {oracle.shape[0]} != reliab len {reliab.shape[0]}")

    return oracle, reliab


def parse_layer_from_filename(fname, roi, monkey):
    # RF_centers_F_IT_conv2d1.pkl の形式を想定
    base = os.path.basename(fname)
    m = re.match(rf"RF_centers_{monkey}_{roi}_(.+)\.pkl$", base)
    return m.group(1) if m else None


def load_roi_layer_corrs_from_pkls(data_dir, monkey, roi):
    """
    Returns:
      present_layers: [layer names in LAYER_ORDER subset]
      M: (n_layers_present, n_elec)  each row = corrs for that layer across electrodes
    """
    pattern = os.path.join(data_dir, monkey, f"RF_centers_{monkey}_{roi}_*.pkl")
    files = sorted(glob.glob(pattern))
    if len(files) == 0:
        raise FileNotFoundError(f"No files found: {pattern}")

    layer_corrs = {}
    for fpath in files:
        layer = parse_layer_from_filename(fpath, roi, monkey)
        if layer is None:
            continue
        with open(fpath, "rb") as fh:
            obj = pickle.load(fh)

        # PKL構造: obj["neurons"]["corrs"] を優先
        if isinstance(obj, dict) and "neurons" in obj and isinstance(obj["neurons"], dict) and "corrs" in obj["neurons"]:
            corrs = np.asarray(obj["neurons"]["corrs"]).astype(float).reshape(-1)
        elif isinstance(obj, dict) and "corrs" in obj:
            corrs = np.asarray(obj["corrs"]).astype(float).reshape(-1)
        else:
            raise KeyError(f"Could not find corrs in {fpath} (expected obj['neurons']['corrs'] or obj['corrs']).")

        layer_corrs[layer] = corrs

    present = [L for L in LAYER_ORDER if L in layer_corrs]
    if len(present) == 0:
        raise RuntimeError(f"No recognized layers for {monkey} {roi}. Found: {list(layer_corrs.keys())}")

    n = layer_corrs[present[0]].shape[0]
    for L in present:
        if layer_corrs[L].shape[0] != n:
            raise RuntimeError(
                f"Electrode count mismatch in {monkey} {roi}: {present[0]} has {n}, {L} has {layer_corrs[L].shape[0]}"
            )

    M = np.vstack([layer_corrs[L] for L in present])  # (n_layers_present, n_elec)
    return present, M


def plot_figure():
    # MATから oracle/reliab を読み（全電極）
    oracle_all = {}
    reliab_all = {}
    for monkey in MONKEYS:
        oracle_all[monkey], reliab_all[monkey] = load_oracle_and_reliab_from_mat_v73(MAT_PATH[monkey])

    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(18, 8), sharey=False)

    for r, monkey in enumerate(MONKEYS):  # r=0 N, r=1 F
        for c, roi in enumerate(ROIS):    # c=0 V1, c=1 V4, c=2 IT
            ax = axes[r, c]

            # PKLから layer×electrode の CV corr を取得
            present_layers, M = load_roi_layer_corrs_from_pkls(DATA_DIR, monkey, roi)

            # ROIの電極だけ oracle/reliab を切り出し
            oracle_roi = roi_slice(oracle_all[monkey], monkey, roi).astype(float)
            reliab_roi = roi_slice(reliab_all[monkey], monkey, roi).astype(float)

            # --- 共通の電極マスク（subplot全体で共通） ---
            # 1) mean reliability >= 0.3
            base_mask = np.isfinite(reliab_roi) & (reliab_roi >= 0.3)

            # 2) CV corr が全レイヤーで一度も >=0 にならない電極は除外（oracle帯も含めて外す）
            best_corr = np.nanmax(M, axis=0)  # across present layers
            base_mask &= np.isfinite(best_corr) & (best_corr >= 0)

            # ---- Boxplot data (per layer) ----
            data = []
            xpos = []
            for i, L in enumerate(LAYER_ORDER):
                if L in present_layers:
                    j = present_layers.index(L)
                    vals = M[j, :].astype(float)

                    # 各レイヤーでは、共通maskに加えて corrs>=0 を適用
                    m = base_mask & np.isfinite(vals) & (vals >= 0)
                    vals_f = vals[m]

                    # 空だと boxplot が落ちるので nan を1個入れる（表示はほぼ出ない）
                    if vals_f.size == 0:
                        vals_f = np.array([np.nan], dtype=float)

                    data.append(vals_f)
                    xpos.append(i + 1)

            bp = ax.boxplot(
                data,
                positions=xpos,
                widths=0.6,
                whis=(0, 100),            # whiskers = min–max
                showfliers=False,
                patch_artist=True,
                medianprops=dict(color="white", linewidth=2),  # white median line
                boxprops=dict(linewidth=1.2),
                whiskerprops=dict(linewidth=1.2),
                capprops=dict(linewidth=1.2),
            )

            for patch in bp["boxes"]:
                patch.set_facecolor(ROI_COLOR[roi])
                patch.set_alpha(0.65)
                patch.set_edgecolor("black")

            # ---- noise ceiling from MAT oracle (same electrode inclusion as above) ----
            oracle_f = oracle_roi[base_mask & np.isfinite(oracle_roi)]
            if oracle_f.size > 0:
                med = np.nanmedian(oracle_f)
                mn = np.nanmin(oracle_f)
                mx = np.nanmax(oracle_f)

                ax.axhspan(mn, mx, color="gray", alpha=0.2, zorder=0)      # shaded: min–max oracle
                ax.axhline(med, color="gray", linestyle="--", linewidth=2) # dashed: median oracle
            else:
                # 何も残らない場合は何も描かない
                pass

            ax.set_title(f"{roi}  (monkey {monkey})")
            ax.set_xlim(0.5, len(LAYER_ORDER) + 0.5)
            ax.set_xticks(range(1, len(LAYER_ORDER) + 1))
            ax.set_xticklabels(LAYER_ORDER, rotation=45, ha="right")
            ax.grid(True, axis="y", alpha=0.25)

            if c == 0:
                ax.set_ylabel("CV correlation")

    fig.suptitle(
        "CV corr across 11 Inception layers\n"
        "Box: IQR (median in white) | Whiskers: min–max | Gray dashed: median oracle | Gray band: min–max oracle\n"
        "Excluded electrodes: mean reliability < 0.3 or max(layer corr) < 0 (also corr<0 excluded per-layer).",
        y=0.98,
    )
    fig.tight_layout()
    plt.show()


if __name__ == "__main__": #python -m src.plots.P_corrs_per_layer
    plot_figure()
