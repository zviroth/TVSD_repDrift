import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable

from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from src.RF_infer.plot_comparison_colab import LAYER_ORDER, build_best_layer_map_for_roi
from src.plots.align_array import plot_val_arrays


def build_best_layer_vector_1024(rf_dir: str, monkey: str):
    monkey = monkey.upper()
    # rois = ["V1", "IT", "V4"]  # ★この順で 1..16 の並びに対応させる想定
    rois = ["IT"]

    per = {}
    for roi in rois:
        per[roi] = build_best_layer_map_for_roi(rf_dir, monkey, roi)

    best_vec = np.concatenate([
        # per["V1"]["best_layer_global_idx"],
        per["IT"]["best_layer_global_idx"],
        # per["V4"]["best_layer_global_idx"],
    ]).astype(float)  # ★-1 を入れるので float

    best_corr = np.concatenate([
        # per["V1"]["best_corr"],
        per["IT"]["best_corr"],
        # per["V4"]["best_corr"],
    ]).astype(float)

    reliab = np.concatenate([
        # per["V1"]["reliab"],
        per["IT"]["reliab"],
        # per["V4"]["reliab"],
    ]).astype(float)

    # if monkey == "F" and best_vec.size != 1024:
    #     raise RuntimeError(
    #         f"[F] Expected 1024 electrodes, but got {best_vec.size}. "
    #         f"Check RF pkls electrode counts (V1/IT/V4)."
    #     )

    return best_vec, best_corr, reliab

def plot_best_layers_in_array(
    rf_dir: str,
    monkey: str,
    fig_path: str,
    save_npy: bool = True,
    out_npy_name: str | None = None,
):
    monkey = monkey.upper()
    best_vec, best_corr, reliab = build_best_layer_vector_1024(rf_dir, monkey)

    # 保存（保存するのは“元のbest layer index”のまま）
    if save_npy:
        if out_npy_name is None:
            out_npy_name = f"best_layer_global_idx_{monkey}.npy"
        out_path = os.path.join(rf_dir, out_npy_name)
        np.save(out_path, best_vec)
        print(f"[Saved] {out_path}  shape={best_vec.shape}")

    # ---- 黒にする条件 ----
    bad = (reliab < 0.3) | (best_corr < 0)
    # bad = (best_corr < 0)
    best_vec_plot = best_vec.copy()
    best_vec_plot[bad] = -1  # ★under に落として黒にする

    # ---- colormap: 高彩度 赤→紫→青 + under を黒 ----
    nL = len(LAYER_ORDER)
    cmap = LinearSegmentedColormap.from_list(
        "sat_red_to_blue_under_black",
        ["#be0d00", "#ffe38f", "#3232ff"],
        N=256,
    )
    # cmap.set_under("lightgrey")  # ★-1 を黒
    cmap.set_under("black")
    mpl.colormaps.register(cmap, force=True)
    plt.set_cmap("sat_red_to_blue_under_black")

    fig, ax = plt.subplots(figsize=(12, 4))
    plot_val_arrays(best_vec_plot, monkey, fig_path=fig_path, ax=ax, vmin=0, vmax=nL - 1)

    # plot_val_arrays が作った colorbar を消して、自分のを作り直す（元コード踏襲）
    extra_axes = [a for a in fig.axes if a is not ax]
    for a in extra_axes:
        fig.delaxes(a)

    norm = Normalize(vmin=0, vmax=nL - 1)
    sm = ScalarMappable(norm=norm, cmap=plt.get_cmap("sat_red_to_blue_under_black"))
    sm.set_array([])

    cbar = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.02, extend="min")
    cbar.set_ticks(np.arange(nL))
    cbar.set_ticklabels(LAYER_ORDER)
    cbar.set_label("Preferred Inception layer (shallow → deep)\nblack: reliab<0.3 or corr<0")

    plt.show()

    return best_vec_plot


if __name__ == "__main__": #python -m src.plots.best_layer_in_arrays
    
    monkey = "F"
    rf_dir = f"/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/Data/{monkey}"
    fig_path = f"/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/TVSD/_code/code_utils_v2/_figs/{monkey}_array.png"

    plot_best_layers_in_array(rf_dir, monkey, fig_path)
