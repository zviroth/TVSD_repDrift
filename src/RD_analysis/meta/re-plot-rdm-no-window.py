import pickle
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
from collections import defaultdict

# Bootstrap: this file lives 1 level under RD_analysis/ (meta/), so add
# RD_analysis/ to sys.path to import the plain, top-level path_config.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import path_config

# --- Configuration ---
PKL_PATH = f'{path_config.DATA_ROOT}/analysis_validated/no-window/rdm/analyzed_rdm_sum_FN.pkl'
SAVE_DIR = f'{path_config.DATA_ROOT}/analysis_validated/no-window/rdm/combined_plots'
os.makedirs(SAVE_DIR, exist_ok=True)

TARGET_ROIS = ['V1', 'V4', 'IT']
COLORS = {'F': '#1f77b4', 'N': '#ff7f0e'}  # Blue for F, Orange for N

# Manual y-axis range per (rdm_compare_mode, rdm_metric, rdm_mode). Edit freely --
# any setting tuple not listed here falls back to an auto-scaled range (data
# min/max +/- 10% padding, see AUTO_YLIM_PAD below).
# Seeded from the current no_window run (Data/analysis_validated/no-window/rdm).
MANUAL_Y_LIMITS = {
    ("euclidean", "Pearson", "Spearman"): (0, 30),
    ("Spearman", "Pearson", "Spearman"): (0.3, 0.9),
    ("euclidean", "euclidean", "Spearman"): (0, 400),
    ("Spearman", "euclidean", "Spearman"): (0.3, 0.8),
}
AUTO_YLIM_PAD = 0.1  # fraction of data range added above/below when auto-scaling

def get_asterisks(p_val):
    if p_val < 0.001: return '***'
    elif p_val < 0.01: return '**'
    elif p_val < 0.05: return '*'
    return ''

def load_and_restructure_data(pkl_path):
    print(f"Loading data from {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        raw_data = pickle.load(f)

    # Structure: [(compare, metric, mode)][roi][monkey][gaps/pval]
    structured_data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

    for item in raw_data:
        monkey = item['monkey']
        setting = item.get('setting', {})

        metric = setting.get('rdm_metric', 'Unknown')
        compare = setting.get('rdm_compare_mode', 'Unknown')
        mode = setting.get('rdm_mode', 'Unknown')
        setting_tuple = (compare, metric, mode)

        # Extract the Permutation Trend Tests to get the p-values
        trend_tests = item.get('result', [])
        pvals = {t[1]: t[3] for t in trend_tests if t[0] == monkey}

        analyzed_rdm_sum = item.get('analyzed_rdm_sum', {})

        for roi in TARGET_ROIS:
            if roi not in analyzed_rdm_sum:
                continue

            # Initialize the dictionary to hold both gaps and the overall p-value
            if 'gaps' not in structured_data[setting_tuple][roi][monkey]:
                structured_data[setting_tuple][roi][monkey]['gaps'] = {}
                structured_data[setting_tuple][roi][monkey]['pval'] = pvals.get(roi, 1.0)

            gaps = analyzed_rdm_sum[roi].get('gaps', [])
            rdm_vals_by_gap = analyzed_rdm_sum[roi].get('rdm_vals_by_gap', {})

            for gap in gaps:
                if gap == 0:
                    continue

                if gap in rdm_vals_by_gap:
                    rdm_arr = np.asarray(rdm_vals_by_gap[gap], dtype=float)
                    rdm_arr = rdm_arr[np.isfinite(rdm_arr)]

                    if len(rdm_arr) > 0:
                        structured_data[setting_tuple][roi][monkey]['gaps'][gap] = {
                            'mean': np.mean(rdm_arr),
                            'ci_lower': np.percentile(rdm_arr, 5),
                            'ci_upper': np.percentile(rdm_arr, 95)
                        }

    return structured_data

def _auto_ylim(rois_data):
    """Fallback y-range: min/max of all plotted CI bounds across ROI/monkey, +/- padding."""
    lo, hi = [], []
    for roi_data in rois_data.values():
        for monkey_data in roi_data.values():
            for g in monkey_data.get('gaps', {}).values():
                lo.append(g['ci_lower'])
                hi.append(g['ci_upper'])
    if not lo:
        return (0.0, 1.0)
    lo, hi = min(lo), max(hi)
    pad = (hi - lo) * AUTO_YLIM_PAD
    return (lo - pad, hi + pad)

def _draw_row(axes_row, setting_tuple, rois_data, row_label, show_col_titles, use_manual_ylim=True):
    compare, metric, mode = setting_tuple
    is_euclidean_compare = compare.lower() == "euclidean"
    manual = MANUAL_Y_LIMITS.get(setting_tuple) if use_manual_ylim else None
    ylim = manual or _auto_ylim(rois_data)

    for ax, roi in zip(axes_row, TARGET_ROIS):
        monkey_data = rois_data.get(roi, {})

        for monkey in ['F', 'N']:
            if monkey not in monkey_data:
                continue

            gap_data = monkey_data[monkey].get('gaps', {})
            pval = monkey_data[monkey].get('pval', 1.0)

            gaps = sorted(gap_data.keys())
            if not gaps:
                continue

            means = [gap_data[g]['mean'] for g in gaps]
            lower = [gap_data[g]['ci_lower'] for g in gaps]
            upper = [gap_data[g]['ci_upper'] for g in gaps]

            ast = get_asterisks(pval) or "ns"
            legend_label = f'Monkey {monkey} : {ast}'

            ax.plot(gaps, means, label=legend_label, color=COLORS[monkey], marker='o', markersize=5, linewidth=2.5)
            ax.fill_between(gaps, lower, upper, color=COLORS[monkey], alpha=0.15)

        if show_col_titles:
            ax.set_title(roi, fontweight='bold', fontsize=14)
        ax.set_xlabel('Repetition Gap', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.set_ylim(ylim)
        ax.legend(loc='lower left', fontsize=11, framealpha=0.9)

    y_label = 'Euclidean Distance' if is_euclidean_compare else f'{compare} Correlation'
    axes_row[0].set_ylabel(f"{row_label}\n{y_label}", fontsize=12)

def plot_gapwise_monkeys(pkl_path=PKL_PATH, save_dir=SAVE_DIR, use_manual_ylim=True):
    """use_manual_ylim: MANUAL_Y_LIMITS above was fitted to the baseline0-100
    no_window run's value range - pass False for other data (e.g. a
    different normalization) so the y-axis auto-scales to that data instead
    of being clipped to ranges tuned for a different pkl."""
    os.makedirs(save_dir, exist_ok=True)
    structured_data = load_and_restructure_data(pkl_path)

    if not structured_data:
        print("Error: No data found. Check pickle path.")
        return

    # Group the 4 setting tuples by rdm_metric (the RDM build method), so
    # each figure covers one build method (Pearson-made / Distance-made),
    # with rdm_compare_mode as rows and ROI as columns within that figure.
    by_metric = defaultdict(list)
    for setting_tuple in structured_data.keys():
        compare, metric, mode = setting_tuple
        by_metric[metric].append(setting_tuple)

    for metric, setting_tuples in by_metric.items():
        setting_tuples = sorted(setting_tuples, key=lambda t: t[0])  # stable row order by compare_mode
        n_rows = len(setting_tuples)
        metric_label = "Distance" if metric.lower() == "euclidean" else metric

        fig, axes = plt.subplots(n_rows, 3, figsize=(18, 5 * n_rows), squeeze=False)

        for row_idx, setting_tuple in enumerate(setting_tuples):
            compare, _, mode = setting_tuple
            rois_data = structured_data[setting_tuple]
            row_label = f"Compared via {compare}"
            _draw_row(axes[row_idx], setting_tuple, rois_data, row_label, show_col_titles=(row_idx == 0), use_manual_ylim=use_manual_ylim)

        # Global Explainer Ribbon at the bottom
        fig.text(0.5, -0.03 / n_rows, "* p < 0.05   |   ** p < 0.01   |   *** p < 0.001",
                 ha='center', va='center', fontsize=13,
                 bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.8))

        fig.suptitle(f"Overall RDM Stability Over Elapsed Time (F & N)\nRDM built via {metric_label}",
                     fontsize=16, fontweight='bold', y=1.02)

        plt.subplots_adjust(wspace=0.25, hspace=0.3)

        save_path = os.path.join(save_dir, f"Combined_Gapwise_Shaded_RDM_Built{metric_label}.png")
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close(fig)
        print(f"Saved: {save_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Re-plot combined RDM no-window (single fixed window) figures.")
    parser.add_argument("--pkl-path", default=PKL_PATH, help="analyzed_rdm_sum_*.pkl to load (default: baseline0-100 result).")
    parser.add_argument("--save-dir", default=SAVE_DIR, help="Directory to save figures into (default: baseline0-100 combined_plots dir).")
    parser.add_argument("--auto-ylim", action="store_true", help="Ignore MANUAL_Y_LIMITS (tuned for the baseline0-100 data) and auto-scale instead.")
    args = parser.parse_args()

    plot_gapwise_monkeys(args.pkl_path, args.save_dir, use_manual_ylim=not args.auto_ylim)
