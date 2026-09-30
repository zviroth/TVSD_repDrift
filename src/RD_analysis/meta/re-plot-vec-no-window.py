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
PKL_PATH = f'{path_config.DATA_ROOT}/analysis_validated/no-window/vecs/analyzed_vec_sum_FN.pkl'
SAVE_DIR = f'{path_config.DATA_ROOT}/analysis_validated/no-window/vecs/combined_plots'
os.makedirs(SAVE_DIR, exist_ok=True)

TARGET_ROIS = ['V1', 'V4', 'IT']
COLORS = {'F': '#1f77b4', 'N': '#ff7f0e'}  # Blue for F, Orange for N

# Manual y-axis range per (vec_mode, vec_metric, vec_type). Edit freely --
# any (vec_mode, vec_metric, vec_type) not listed here falls back to an
# auto-scaled range (data min/max +/- 10% padding, see AUTO_YLIM_PAD below).
# Seeded from the current no_window run (Data/analysis_validated/no-window/vecs).
MANUAL_Y_LIMITS = {
    ('Spearman', 'Pearson', 'PV'): (0.35, 0.9),
    ('Spearman', 'Pearson', 'TV'): (0.3, 0.75),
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

    # Structure: [setting_key][vec_type][roi][monkey][gaps/pval]
    structured_data = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(dict))))

    for item in raw_data:
        monkey = item['monkey']
        setting = item.get('setting', {})
        setting_key = f"{setting.get('vec_mode', 'Unknown')}_{setting.get('vec_metric', 'Unknown')}"

        # Extract PV and TV p-values from item['stats']
        # PV stats is at index 0, TV stats is at index 1
        pv_pvals = {t[0]: t[3] for t in item['stats'][0]}
        tv_pvals = {t[0]: t[3] for t in item['stats'][1]}

        result_dict = item.get('result', {})

        for roi in TARGET_ROIS:
            if roi not in result_dict:
                continue

            # Initialize dicts and store p-values
            structured_data[setting_key]['PV'][roi][monkey]['pval'] = pv_pvals.get(roi, 1.0)
            structured_data[setting_key]['TV'][roi][monkey]['pval'] = tv_pvals.get(roi, 1.0)

            if 'gaps' not in structured_data[setting_key]['PV'][roi][monkey]:
                structured_data[setting_key]['PV'][roi][monkey]['gaps'] = {}
            if 'gaps' not in structured_data[setting_key]['TV'][roi][monkey]:
                structured_data[setting_key]['TV'][roi][monkey]['gaps'] = {}

            # Extract the raw lists of correlations for each gap (dict keyed by gap value)
            gaps = result_dict[roi].get('gaps', [])
            pv_vals_by_gap = result_dict[roi].get('pv_vals_by_gap', {})
            tv_vals_by_gap = result_dict[roi].get('tuning_vals_by_gap', {})

            # Skip gap 0 (self-correlation is always 1.0)
            for gap in gaps:
                if gap == 0:
                    continue

                # Process PV for this gap
                if gap in pv_vals_by_gap:
                    pv_arr = np.array(pv_vals_by_gap[gap], dtype=float)
                    pv_arr = pv_arr[np.isfinite(pv_arr)]
                    if len(pv_arr) > 0:
                        structured_data[setting_key]['PV'][roi][monkey]['gaps'][gap] = {
                            'mean': np.mean(pv_arr),
                            'ci_lower': np.percentile(pv_arr, 5),
                            'ci_upper': np.percentile(pv_arr, 95)
                        }

                # Process TV for this gap
                if gap in tv_vals_by_gap:
                    tv_arr = np.array(tv_vals_by_gap[gap], dtype=float)
                    tv_arr = tv_arr[np.isfinite(tv_arr)]
                    if len(tv_arr) > 0:
                        structured_data[setting_key]['TV'][roi][monkey]['gaps'][gap] = {
                            'mean': np.mean(tv_arr),
                            'ci_lower': np.percentile(tv_arr, 5),
                            'ci_upper': np.percentile(tv_arr, 95)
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

    for setting_key, vec_types in structured_data.items():
        # Split the key to extract the metric for dynamic labeling
        mode, metric = setting_key.split('_')

        for vec_type, rois_data in vec_types.items():

            fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

            manual = MANUAL_Y_LIMITS.get((mode, metric, vec_type)) if use_manual_ylim else None
            ylim = manual or _auto_ylim(rois_data)

            for ax, roi in zip(axes, TARGET_ROIS):
                monkey_data = rois_data.get(roi, {})

                # Plot both monkeys on the same axis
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

                    # Format the legend label to include the asterisks
                    ast = get_asterisks(pval) or "ns"
                    legend_label = f'Monkey {monkey} : {ast}'

                    # Plot the Line and Shading across the Repetition Gap
                    ax.plot(gaps, means, label=legend_label, color=COLORS[monkey], marker='o', markersize=5, linewidth=2.5)
                    ax.fill_between(gaps, lower, upper, color=COLORS[monkey], alpha=0.15)

                # Format the specific subplot
                ax.set_title(roi, fontweight='bold', fontsize=14)
                ax.set_xlabel('Repetition Gap', fontsize=12)
                ax.grid(True, linestyle='--', alpha=0.5)

                ax.set_ylim(ylim)

                # Add the legend directly inside each subplot (always lower left)
                ax.legend(loc='lower left', fontsize=11, framealpha=0.9)

            # --- NEW: Dynamic Y-Axis Label using the specific metric ---
            axes[0].set_ylabel(f'{metric} Correlation', fontsize=12)

            # Global Explainer Ribbon at the bottom
            fig.text(0.5, -0.05, "* p < 0.05   |   ** p < 0.01   |   *** p < 0.001",
                     ha='center', va='center', fontsize=13,
                     bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.8))

            # Global formatting
            fig.suptitle(f"Overall {vec_type} Stability Over Elapsed Time (F & N)\n(Mode: {mode} | Metric: {metric})",
                         fontsize=16, fontweight='bold', y=1.05)

            # Pull subplots closely together
            plt.subplots_adjust(wspace=0.05)

            save_path = os.path.join(save_dir, f"Combined_Gapwise_Shaded_{vec_type}_{setting_key}.png")
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            plt.close(fig)
            print(f"Saved: {save_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Re-plot combined PV/TV no-window (single fixed window) figures.")
    parser.add_argument("--pkl-path", default=PKL_PATH, help="analyzed_vec_sum_*.pkl to load (default: baseline0-100 result).")
    parser.add_argument("--save-dir", default=SAVE_DIR, help="Directory to save figures into (default: baseline0-100 combined_plots dir).")
    parser.add_argument("--auto-ylim", action="store_true", help="Ignore MANUAL_Y_LIMITS (tuned for the baseline0-100 data) and auto-scale instead.")
    args = parser.parse_args()

    plot_gapwise_monkeys(args.pkl_path, args.save_dir, use_manual_ylim=not args.auto_ylim)
