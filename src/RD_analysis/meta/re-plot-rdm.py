import pickle
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
from collections import defaultdict

from asterisk_summary import (
    draw_asterisk_summary, summary_figure_height,
    monkey_legend_handles, condition_patch_handles,
)

# Bootstrap: this file lives 1 level under RD_analysis/ (meta/), so add
# RD_analysis/ to sys.path to import the plain, top-level path_config.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import path_config

# --- Configuration ---
PKL_PATH = f'{path_config.DATA_ROOT}/analysis_validated/sliding_rdm/analyzed_rdm_sum_per_image_30_10_FN.pkl'
SAVE_DIR = f'{path_config.DATA_ROOT}/analysis_validated/sliding_rdm/combined_plots'
os.makedirs(SAVE_DIR, exist_ok=True)

TARGET_ROIS = ['V1', 'V4', 'IT']
COLORS = {'F': '#1f77b4', 'N': '#ff7f0e'}  # Blue for F, Orange for N
STEP_SIZE = 10  # Used to convert window_id to ms

# Asterisk-summary condition colors: all 4 (build-metric, compare-mode)
# settings, shown together regardless of which one the main figure is built
# from. Keyed by (rdm_metric, rdm_compare_mode).
RDM_CONDITION_COLORS = {
    ('Pearson', 'Spearman'): '#2ca02c',
    ('Pearson', 'euclidean'): '#ff7f0e',
    ('euclidean', 'Spearman'): '#9467bd',
    ('euclidean', 'euclidean'): '#8c564b',
}


def _condition_label(metric, compare):
    metric_label = "Distance" if metric.lower() == "euclidean" else metric
    compare_label = "Euclidean" if compare.lower() == "euclidean" else compare
    return f"{metric_label}-built, {compare_label}-compared"

def get_asterisks(p_val):
    if p_val < 0.001: return '***'
    elif p_val < 0.01: return '**'
    elif p_val < 0.05: return '*'
    return ''

def load_and_restructure_data(pkl_path):
    print(f"Loading data from {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        raw_data = pickle.load(f)

    # Structure: [(compare, metric, mode)][roi][monkey][window_id]
    structured_data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

    for item in raw_data:
        monkey = item['monkey']
        window_id = item['window_id']
        setting = item.get('setting', {})

        # Group by the specific RDM analysis setting (Metric to build, Metric to compare, and Mode)
        metric = setting.get('rdm_metric', 'Unknown')
        compare = setting.get('rdm_compare_mode', 'Unknown')
        mode = setting.get('rdm_mode', 'Unknown')
        setting_tuple = (compare, metric, mode)

        # 1. Extract P-values from the tuple lists
        # In plot.py, RDM trend_tests are formatted as: (monkey, roi, stat, p_val, perms)
        trend_tests = item.get('result', [])
        pvals = {t[1]: t[3] for t in trend_tests if t[0] == monkey}

        # 2. Extract Raw data to calculate Mean and Shaded Intervals (5th-95th pct)
        analyzed_rdm_sum = item.get('analyzed_rdm_sum', {})

        for roi in TARGET_ROIS:
            if roi not in analyzed_rdm_sum:
                continue

            rdm_vals_by_gap = analyzed_rdm_sum[roi].get('rdm_vals_by_gap', [])

            # Combine all valid gaps (excluding gap 0)
            all_rdm_vals = []
            for gap in range(1, len(rdm_vals_by_gap)):
                all_rdm_vals.extend(rdm_vals_by_gap[gap])

            # Clean NaNs
            all_rdm_vals = np.array(all_rdm_vals, dtype=float)
            all_rdm_vals = all_rdm_vals[np.isfinite(all_rdm_vals)]

            # Save processed RDM stats
            if len(all_rdm_vals) > 0:
                structured_data[setting_tuple][roi][monkey][window_id] = {
                    'mean': np.mean(all_rdm_vals),
                    'ci_lower': np.percentile(all_rdm_vals, 5),
                    'ci_upper': np.percentile(all_rdm_vals, 95),
                    'p_val': pvals.get(roi, 1.0)
                }

    return structured_data

def _draw_row(axes_row, rois_data, row_label, is_euclidean_compare, show_col_titles):
    for ax, roi in zip(axes_row, TARGET_ROIS):
        monkey_data = rois_data.get(roi, {})

        for monkey in ['F', 'N']:
            if monkey not in monkey_data:
                continue

            sorted_windows = sorted(monkey_data[monkey].keys())
            x_times = [w * STEP_SIZE for w in sorted_windows]

            means = [monkey_data[monkey][w]['mean'] for w in sorted_windows]
            lower = [monkey_data[monkey][w]['ci_lower'] for w in sorted_windows]
            upper = [monkey_data[monkey][w]['ci_upper'] for w in sorted_windows]
            p_vals = [monkey_data[monkey][w]['p_val'] for w in sorted_windows]

            ax.plot(x_times, means, label=f'Monkey {monkey}', color=COLORS[monkey], marker='.', linewidth=2)
            ax.fill_between(x_times, lower, upper, color=COLORS[monkey], alpha=0.15)

            # 1. Expand the top of the Y-axis a bit more to fit vertical text
            y_min, y_max = ax.get_ylim()
            ax.set_ylim(y_min * 0.95, y_max * 1.02)

            # 2. Set the vertical baseline (Monkey N lower than Monkey F)
            y_position = 0.92 if monkey == 'F' else 0.82

            for x, p in zip(x_times, p_vals):
                ast = get_asterisks(p)
                if ast:
                    # 3. Add rotation=90 and va='bottom' so they grow upward like pillars
                    ax.text(x, y_position, ast, color=COLORS[monkey],
                            transform=ax.get_xaxis_transform(),
                            ha='center', va='bottom', rotation=90,
                            fontsize=14, fontweight='bold')

        if show_col_titles:
            ax.set_title(roi, fontweight='bold', fontsize=14)
        ax.set_xlabel('Window Start Time (ms)', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.5)

        # --- Add Red Dashed Line & Label ---
        ax.axvline(x=100, color='red', linestyle='--', linewidth=1.5, alpha=0.8, zorder=1)

        # Expand the top of the Y-axis so the asterisks don't crash into the lines
        y_min, y_max = ax.get_ylim()
        ax.set_ylim(y_min * 0.9, y_max * 1.1)

    y_unit = 'Euclidean Distance' if is_euclidean_compare else 'Correlation'
    axes_row[0].set_ylabel(f"{row_label}\n{y_unit}", fontsize=12)

def plot_combined_monkeys(pkl_path=PKL_PATH, save_dir=SAVE_DIR):
    os.makedirs(save_dir, exist_ok=True)
    structured_data = load_and_restructure_data(pkl_path)

    if not structured_data:
        print("Error: No data was successfully parsed. Check your pickle file structure.")
        return

    # Group the setting tuples by rdm_metric (the RDM build method), so each
    # figure covers one build method (Pearson-made / Distance-made), with
    # rdm_compare_mode as rows (Spearman comparison on top) and ROI as columns.
    by_metric = defaultdict(list)
    for setting_tuple in structured_data.keys():
        compare, metric, mode = setting_tuple
        by_metric[metric].append(setting_tuple)

    for metric, setting_tuples in by_metric.items():
        setting_tuples = sorted(setting_tuples, key=lambda t: t[0])  # 'Spearman' sorts before 'euclidean' -> Spearman row on top
        n_rows = len(setting_tuples)
        metric_label = "Distance" if metric.lower() == "euclidean" else metric

        fig, axes = plt.subplots(n_rows, 3, figsize=(18, 5 * n_rows), sharey='row', squeeze=False)

        for row_idx, setting_tuple in enumerate(setting_tuples):
            compare, _, mode = setting_tuple
            rois_data = structured_data[setting_tuple]
            row_label = f"Compared via {compare}"
            is_euclidean_compare = compare.lower() == "euclidean"
            _draw_row(axes[row_idx], rois_data, row_label, is_euclidean_compare, show_col_titles=(row_idx == 0))

        # --- 1. Asterisk Ribbon ---
        ribbon_text = "* p < 0.05   |   ** p < 0.01   |   *** p < 0.001"
        fig.text(0.38, -0.02 / n_rows, ribbon_text, ha='center', va='center', fontsize=13,
                 bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.8))

        # --- 2. Global Legend ---
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='center', bbox_to_anchor=(0.62, -0.02 / n_rows), ncol=2,
                   fontsize=13, frameon=True, edgecolor="gray", borderpad=0.5)

        fig.suptitle(f"Combined RDM Stability Over Time (F & N)\nRDM built via {metric_label}",
                     fontsize=16, fontweight='bold', y=1.02)

        plt.subplots_adjust(wspace=0.25, hspace=0.35)
        save_path = os.path.join(save_dir, f"Combined_RDM_Built{metric_label}.png")
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close(fig)
        print(f"Saved: {save_path}")


def plot_asterisk_summary_only(pkl_path=PKL_PATH, save_dir=SAVE_DIR):
    """Standalone, taller asterisk-summary figure: all 4 RDM settings, both
    monkeys, one column per ROI. Saved separately from the full line-plot
    figures above so those keep showing their original content unchanged.

    Asterisks are colored by monkey (blue F / orange N, matching the main
    line-plot figures); each RDM setting is shown via a colored background
    band behind its row-pair.

    Generates 3 figures total: both monkeys combined, monkey F only, and
    monkey N only."""
    os.makedirs(save_dir, exist_ok=True)
    structured_data = load_and_restructure_data(pkl_path)

    if not structured_data:
        print("Error: No data was successfully parsed. Check your pickle file structure.")
        return

    # condition_group_gap=None -> use draw_asterisk_summary's default spacing.
    # Single-monkey plots have no F/N pair to keep tight within a condition,
    # so they can use a smaller gap between conditions than the combined plot.
    monkey_groups = [
        (('F', 'N'), 'F & N', '', None),
        (('F',), 'Monkey F', '_F', 1.1),
        (('N',), 'Monkey N', '_N', 1.1),
    ]

    for monkeys, title_suffix, file_suffix, condition_group_gap in monkey_groups:
        height = summary_figure_height(
            n_conditions=len(RDM_CONDITION_COLORS), monkeys=monkeys, condition_group_gap=condition_group_gap,
        )
        fig, summary_axes = plt.subplots(1, 3, figsize=(18, height))

        conditions = None
        for ax_sum, roi in zip(summary_axes, TARGET_ROIS):
            conditions = []
            for (cond_metric, cond_compare), color in RDM_CONDITION_COLORS.items():
                matches = [st for st in structured_data.keys() if st[0] == cond_compare and st[1] == cond_metric]
                if not matches:
                    continue
                roi_data = structured_data[matches[0]].get(roi, {})
                conditions.append({
                    'label': _condition_label(cond_metric, cond_compare),
                    'color': color,
                    'data': {
                        monkey: {w: v['p_val'] for w, v in windows.items()}
                        for monkey, windows in roi_data.items()
                    },
                })
            kwargs = {} if condition_group_gap is None else {'condition_group_gap': condition_group_gap}
            draw_asterisk_summary(ax_sum, conditions, STEP_SIZE, monkeys=monkeys, monkey_colors=COLORS, **kwargs)
            ax_sum.set_title(roi, fontweight='bold', fontsize=14)

        # Fixed inches-below-the-figure offset (not a flat figure-fraction) so
        # the ribbon/legend stay clear of the x-axis label regardless of how
        # tall this particular figure ended up being.
        bottom_offset = -0.35 / height

        ribbon_text = "* p < 0.05   |   ** p < 0.01   |   *** p < 0.001"
        fig.text(0.25, bottom_offset, ribbon_text, ha='center', va='center', fontsize=13,
                 bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.8))

        m_handles, m_labels = monkey_legend_handles(monkeys, monkey_colors=COLORS)
        c_handles, c_labels = condition_patch_handles(conditions)
        leg1 = fig.legend(m_handles, m_labels, loc='center', bbox_to_anchor=(0.5, bottom_offset), ncol=len(m_labels),
                           fontsize=12, frameon=True, edgecolor="gray", borderpad=0.5, title="Monkey")
        fig.add_artist(leg1)
        fig.legend(c_handles, c_labels, loc='center', bbox_to_anchor=(0.85, bottom_offset), ncol=2,
                   fontsize=10, frameon=True, edgecolor="gray", borderpad=0.5,
                   title="Condition (background)")

        fig.suptitle(f"RDM Significance Summary Over Time ({title_suffix})", fontsize=16, fontweight='bold', y=1.02)

        plt.subplots_adjust(wspace=0.25)
        save_path = os.path.join(save_dir, f"Asterisk_Summary_RDM{file_suffix}.png")
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close(fig)
        print(f"Saved: {save_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Re-plot combined RDM sliding-window figures + asterisk summaries.")
    parser.add_argument("--pkl-path", default=PKL_PATH, help="analyzed_rdm_sum_*.pkl to load (default: baseline0-100 result).")
    parser.add_argument("--save-dir", default=SAVE_DIR, help="Directory to save figures into (default: baseline0-100 combined_plots dir).")
    args = parser.parse_args()

    plot_combined_monkeys(args.pkl_path, args.save_dir)
    plot_asterisk_summary_only(args.pkl_path, args.save_dir)
