import numpy as np
import matplotlib.pyplot as plt

from skimage.io import imread
from skimage.color import rgb2gray
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops


def _rot_xy(xy: np.ndarray, theta_deg: float) -> np.ndarray:
    """Rotate xy (N,2) by theta degrees (same convention as MATLAB code)."""
    th = np.deg2rad(theta_deg)
    R = np.array([[np.cos(th), -np.sin(th)],
                  [np.sin(th),  np.cos(th)]], dtype=float)
    return xy @ R.T


def plot_val_arrays(
    vals,
    monkey: str,
    fig_path: str,
    ax=None,
    vmin=None,
    vmax=None,
):
    """
    Python port of plot_val_arrays.m

    Parameters
    ----------
    vals : array-like
        For monkey 'F': length 1024 (=64*16)
        For monkey 'N': original code removes array 6 (64 values) -> expects 1024 then internally becomes 960.
    monkey : str
        'F' or 'N'
    fig_path : str
        Path to '{monkey}_array.png'
    ax : matplotlib axis or None
    vmin/vmax : passed to pcolormesh for color scaling
    """
    monkey = monkey.upper()
    if monkey not in ("F", "N"):
        raise ValueError("monkey must be 'F' or 'N'")

    vals = np.asarray(vals, dtype=float).copy()
    vals[np.isnan(vals)] = -np.inf

    # --- load and binarize image (rough equivalent of im2bw) ---
    img = imread(fig_path)
    if img.ndim == 3:
        gray = rgb2gray(img)
    else:
        gray = img.astype(float)
        gray = (gray - gray.min()) / (gray.max() - gray.min() + 1e-12)

    thr = threshold_otsu(gray)
    bw = gray > thr  # True/False

    # MATLAB: regionprops(not(bw),'Centroid')
    # => label connected components in (~bw)
    lab = label(~bw)
    props = regionprops(lab)

    # --- arrays order and vals adjustment ---
    if monkey == "F":
        arrays_order = [14,15,16,9,1,2,3,10,11,12,13,4,5,6,7,8]
    else:
        arrays_order = [15,16,12,11,9,13,14,8,1,7,10,3,5,2,4]
        # vals(1+64*(6-1):64*6) = []

    # --- base 9x9 grid => 8x8 cells ---
    step = 150 / 8
    grid = np.arange(-75, 75 + 1e-9, step)  # 9 points
    Xq, Yq = np.meshgrid(grid, grid)
    XY = np.column_stack([Xq.ravel(), Yq.ravel()])

    # rotations
    rot90 = _rot_xy(XY, 90.0)
    Xqr90 = rot90[:, 0].reshape(Xq.shape)
    Yqr90 = rot90[:, 1].reshape(Yq.shape)

    rot135 = _rot_xy(np.column_stack([Xqr90.ravel(), Yqr90.ravel()]), 45.0)  # 90 then 45
    Xqr135 = rot135[:, 0].reshape(Xq.shape)
    Yqr135 = rot135[:, 1].reshape(Yq.shape)

    # show background image faintly (optional)
    ax.imshow(img, origin="upper", alpha=0.35)

    # --- draw each array tile ---
    n_arrays = len(arrays_order)
    expected = 64 * n_arrays
    if vals.size < expected:
        raise ValueError(f"vals length too short after adjustment: got {vals.size}, need {expected}")

    # for i in np.arange(1, n_arrays + 1):  # MATLAB i = 1..n
    for i, idx in enumerate(arrays_order, start=1):
        # choose rotation grid
        if monkey == "F" and (1 <= i <= 3):
            Xbase, Ybase = Xqr135, Yqr135
        else:
            Xbase, Ybase = Xqr90, Yqr90

        # chunk = vals[64 * (i - 1): 64 * i]
        print(f"index of props {i}, array ID: {idx}, array start from {64 * (i - 1)} to {64 * i}")
        chunk = vals[64 * (idx - 1): 64 * idx]
        # else:
        C = chunk.reshape((8, 8), order="F")


        cy, cx = props[i - 1].centroid  # skimage: (row, col)
        X = Xbase + cx
        Y = Ybase + cy

        pm = ax.pcolormesh(
            X, Y, C,
            shading="flat",
            edgecolors="w",
            linewidth=0.5,
            vmin=vmin, vmax=vmax,
        )

        # label index (MATLAB logic)
        idx_label = idx
        # if monkey == "N" and i > 5:
        #     idx_label = i + 1
        ax.text(cx, cy, str(idx_label), color="r", ha="center", va="center", fontsize=9)

    # match MATLAB view settings
    ax.set_xlim(50, 1890)
    ax.set_ylim(550, 50)  # reverse Y
    ax.set_aspect("equal")
    ax.axis("off")

    # colorbar (optional but useful)
    plt.colorbar(pm, ax=ax, fraction=0.03, pad=0.02)

    return ax


# monkey_ID = "N"
# vals = np.random.rand(1024)
# print("val shape: ", vals.shape)
# #F
# # vals[0:512] = 10 #V1
# # vals[512:832] = 20 #IT
# # vals[832:1024] = 5 #V4

# #N
# vals[0:512] = 10 #V1, 1-8
# vals[512:768] = 20 #IT, 9-12
# vals[768:1024] = 5 #V4, 12-16

# fig_path = f"/Users/chanyu/Dropbox/NeuroData2025/BIU/Lab/TVSD_analysis/TVSD/_code/code_utils_v2/_figs/{monkey_ID}_array.png"
# ax = plot_val_arrays(vals, monkey_ID, fig_path=fig_path, vmin=0, vmax=20)
# plt.show()