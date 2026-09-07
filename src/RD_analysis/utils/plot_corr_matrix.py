"""
Plot the repetition x repetition PV or TV correlation matrix for a single
window, as a heatmap.

Where the matrices come from (traced from the existing pipeline, not
reimplemented here):
  - pairwise_corr.py's compute_gapwise_correlation_from_repetitions() builds
    pv_mat / tuning_mat, each shape (n_reps, n_reps): pv_mat[i, j] is the
    across-channel PV correlation between repetition i and j for one ROI
    (averaged over images); tuning_mat[i, j] is the across-image TV
    correlation between repetition i and j (averaged over channels). Diagonal
    is exactly 1.0 (a repetition correlated with itself).
  - vec.py's PV_tuning_vec_analysis() calls that function per ROI and stores
    the matrices in analyzed_vec_sum[roi] = {..., 'pv_mat': ..., 'tuning_mat': ...}.
  - analysis_vec.py's __main__ collects one such dict per sliding window into
    analyzed_vec_sums = [{'result': analyzed_vec_sum, 'window_id': ..., ...}, ...]
    and pickles the whole list to (window_mode=True):
      Data/analysis/sliding_vecs/analyzed_vec_sum_{window_size}_{step_size}_FN{dummy_tag}.pkl
    This is the file --corr_data_path should point to.

Usage (run from the MUA_analysis/ directory):
  python -m src.RD_analysis.utils.plot_corr_matrix \\
      --corr_data_path /path/to/analyzed_vec_sum_30_10_FN.pkl \\
      --window_id 4 --roi V1 --metric pv --save_path /path/to/out.png

  # manually pin the color range instead of auto-scaling to this matrix's own min/max:
  python -m src.RD_analysis.utils.plot_corr_matrix \\
      --corr_data_path /path/to/analyzed_vec_sum_30_10_FN.pkl \\
      --window_id 4 --roi V1 --metric pv --vmin -0.2 --vmax 1.0
"""
import argparse
import pickle
from pathlib import Path

import numpy as np

# Default color range when --vmin/--vmax aren't passed on the command line -
# edit these two numbers directly for a quick manual change without touching
# any argparse plumbing.
DEFAULT_VMIN = None  # None -> auto-scale to this matrix's own min
DEFAULT_VMAX = None  # None -> auto-scale to this matrix's own max


def load_corr_matrix(corr_data_path: Path, window_id: int, roi: str, metric: str) -> np.ndarray:
    metric_key = {"pv": "pv_mat", "tv": "tuning_mat"}[metric]

    with Path(corr_data_path).open("rb") as f:
        data = pickle.load(f)

    matches = [item for item in data if item["window_id"] == window_id]
    if not matches:
        available = sorted(item["window_id"] for item in data)
        raise ValueError(f"window_id={window_id} not found in {corr_data_path}. Available: {available}")
    item = matches[0]

    if roi not in item["result"]:
        raise ValueError(f"roi={roi!r} not found for window_id={window_id}. Available: {list(item['result'].keys())}")

    return np.asarray(item["result"][roi][metric_key])


def plot_corr_matrix(matrix: np.ndarray, save_path: Path, title: str, vmin: float | None, vmax: float | None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_reps = matrix.shape[0]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(matrix, cmap="viridis", vmin=vmin, vmax=vmax, origin="upper")
    fig.colorbar(im, ax=ax, label="correlation")

    ax.set_xlabel("repetition")
    ax.set_ylabel("repetition")
    ax.set_xticks(range(n_reps))
    ax.set_yticks(range(n_reps))
    ax.set_xticklabels(range(n_reps), fontsize=6, rotation=90)
    ax.set_yticklabels(range(n_reps), fontsize=6)
    ax.set_title(title, fontsize=10)
    plt.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return save_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the rep x rep PV/TV correlation matrix for one window as a heatmap.")
    parser.add_argument("--corr_data_path", required=True, type=Path,
                         help="Path to an analyzed_vec_sum_*.pkl saved by analysis_vec.py.")
    parser.add_argument("--window_id", type=int, default=0, help="Which sliding window to plot.")
    parser.add_argument("--roi", choices=["V1", "V4", "IT"], default="V1")
    parser.add_argument("--metric", choices=["pv", "tv"], default="pv",
                         help="'pv' -> pv_mat (across-channel correlation), 'tv' -> tuning_mat (across-image correlation).")
    parser.add_argument("--vmin", type=float, default=DEFAULT_VMIN, help="Color scale minimum (default: auto-scale).")
    parser.add_argument("--vmax", type=float, default=DEFAULT_VMAX, help="Color scale maximum (default: auto-scale).")
    parser.add_argument("--save_path", type=Path, default=None,
                         help="Output image path (default: alongside --corr_data_path).")
    args = parser.parse_args()

    matrix = load_corr_matrix(args.corr_data_path, args.window_id, args.roi, args.metric)

    save_path = args.save_path
    if save_path is None:
        save_path = args.corr_data_path.with_name(
            f"{args.corr_data_path.stem}_corrmat_{args.metric}_{args.roi}_window{args.window_id}.png"
        )

    metric_label = "PV (across-channel)" if args.metric == "pv" else "TV (across-image)"
    title = f"{metric_label} correlation matrix - {args.roi}, window {args.window_id}\n({args.corr_data_path.name})"

    out_path = plot_corr_matrix(matrix, save_path, title, args.vmin, args.vmax)
    print(f"Saved correlation matrix heatmap to {out_path}")


if __name__ == "__main__":
    main()
