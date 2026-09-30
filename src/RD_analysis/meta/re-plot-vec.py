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
PKL_PATH = f'{path_config.DATA_ROOT}/analysis_validated/sliding_vecs/analyzed_vec_sum_30_10_FN.pkl'
# PKL_PATH = f'{path_config.DATA_ROOT}/analysis/sliding_vecs/analyzed_vec_sum_30_10_FN_dummy.pkl'
SAVE_DIR = f'{path_config.DATA_ROOT}/analysis_validated/sliding_vecs/combined_plots'
os.makedirs(SAVE_DIR, exist_ok=True)

TARGET_ROIS = ['V1', 'V4', 'IT']
COLORS = {'F': '#1f77b4', 'N': '#ff7f0e'}  # Blue for F, Orange for N
STEP_SIZE = 10  # Used to convert window_id to ms

# Asterisk-summary condition colors: PV vs TV (shown together, colored by
# vec_type, regardless of which one the main figure is focused on).
VEC_TYPE_COLORS = {'PV': '#2ca02c', 'TV': '#9467bd'}

def get_asterisks(p_val):
    if p_val < 0.001: return '***'
    elif p_val < 0.01: return '**'
    elif p_val < 0.05: return '*'
    return ''

def load_and_restructure_data(pkl_path):
    print(f"Loading data from {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        raw_data = pickle.load(f)
        
    structured_data = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(dict))))
    
    for item in raw_data:
        monkey = item['monkey']
        window_id = item['window_id']
        setting = item.get('setting', {})
        
        setting_key = f"{setting.get('vec_mode', 'Unknown')}_{setting.get('vec_metric', 'Unknown')}"
        
        pv_pvals = {t[0]: t[3] for t in item['stats'][0]}
        tv_pvals = {t[0]: t[3] for t in item['stats'][1]}
        
        result_dict = item.get('result', {})
        
        for roi in TARGET_ROIS:
            if roi not in result_dict:
                continue
                
            pv_vals_by_gap = result_dict[roi].get('pv_vals_by_gap', [])
            tv_vals_by_gap = result_dict[roi].get('tuning_vals_by_gap', [])
            
            all_pv_vals = []
            for gap in range(1, len(pv_vals_by_gap)):
                all_pv_vals.extend(pv_vals_by_gap[gap])
                
            all_tv_vals = []
            for gap in range(1, len(tv_vals_by_gap)):
                all_tv_vals.extend(tv_vals_by_gap[gap])
            
            all_pv_vals = np.array(all_pv_vals, dtype=float)
            all_pv_vals = all_pv_vals[np.isfinite(all_pv_vals)]
            
            all_tv_vals = np.array(all_tv_vals, dtype=float)
            all_tv_vals = all_tv_vals[np.isfinite(all_tv_vals)]
            
            if len(all_pv_vals) > 0:
                structured_data[setting_key]['PV'][roi][monkey][window_id] = {
                    'mean': np.mean(all_pv_vals),
                    'ci_lower': np.percentile(all_pv_vals, 5),
                    'ci_upper': np.percentile(all_pv_vals, 95),
                    'p_val': pv_pvals.get(roi, 1.0)
                }
                
            if len(all_tv_vals) > 0:
                structured_data[setting_key]['TV'][roi][monkey][window_id] = {
                    'mean': np.mean(all_tv_vals),
                    'ci_lower': np.percentile(all_tv_vals, 5),
                    'ci_upper': np.percentile(all_tv_vals, 95),
                    'p_val': tv_pvals.get(roi, 1.0)
                }
                
    return structured_data

def plot_combined_monkeys(pkl_path=PKL_PATH, save_dir=SAVE_DIR):
    os.makedirs(save_dir, exist_ok=True)
    structured_data = load_and_restructure_data(pkl_path)

    for setting_key, vec_types in structured_data.items():
        # --- FIX: Extract metric early so it can be used for the Y-axis label ---
        mode, metric = setting_key.split('_')

        for vec_type, rois_data in vec_types.items():

            # --- THIS CREATES ONE FIGURE PER METRIC ---
            fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

            for ax, roi in zip(axes, TARGET_ROIS):
                monkey_data = rois_data.get(roi, {})
                
                # Plot both monkeys on the SAME axis (ax)
                for m_idx, monkey in enumerate(['F', 'N']):
                    if monkey not in monkey_data:
                        continue
                        
                    sorted_windows = sorted(monkey_data[monkey].keys())
                    x_times = [w * STEP_SIZE for w in sorted_windows]
                    
                    means = [monkey_data[monkey][w]['mean'] for w in sorted_windows]
                    lower = [monkey_data[monkey][w]['ci_lower'] for w in sorted_windows]
                    upper = [monkey_data[monkey][w]['ci_upper'] for w in sorted_windows]
                    p_vals = [monkey_data[monkey][w]['p_val'] for w in sorted_windows]
                    
                    # 1. Plot the Line and Shading
                    ax.plot(x_times, means, label=f'Monkey {monkey}', color=COLORS[monkey], marker='.', linewidth=2)
                    ax.fill_between(x_times, lower, upper, color=COLORS[monkey], alpha=0.15)
                    
                    # 2. Add the Asterisks vertically at the top
                    y_min, y_max = ax.get_ylim()
                    ax.set_ylim(y_min, y_max) 
                    
                    y_position = 0.92 if monkey == 'F' else 0.82 
                    
                    for x, p in zip(x_times, p_vals):
                        ast = get_asterisks(p)
                        if ast:
                            ax.text(x, y_position, ast, color=COLORS[monkey], 
                                    transform=ax.get_xaxis_transform(),
                                    ha='center', va='bottom', rotation=90, 
                                    fontsize=14, fontweight='bold')

                # Format the specific subplot
                ax.set_title(roi, fontweight='bold', fontsize=14)
                ax.set_xlabel('Window Start Time (ms)', fontsize=12)
                ax.grid(True, linestyle='--', alpha=0.5)
                
                # --- Add Red Dashed Line & Label ---
                ax.axvline(x=100, color='red', linestyle='--', linewidth=1.5, alpha=0.8, zorder=1)
                ax.text(85, 0.2, 'stim onset', color='red', transform=ax.get_xaxis_transform(),
                        ha='left', va='bottom', fontsize=11, fontweight='bold', rotation=90)
                
                # Expand the top of the Y-axis so the asterisks don't crash into the lines
                y_min, y_max = ax.get_ylim()
                ax.set_ylim(y_min, y_max + 0.1)
                
            # Dynamic Y-Axis Label (e.g., "Pearson Correlation")
            axes[0].set_ylabel(f'{metric} Correlation', fontsize=12)

            # --- 1. Asterisk Ribbon (Shifted to the left at x=0.42) ---
            ribbon_text = "* p < 0.05   |   ** p < 0.01   |   *** p < 0.001"
            fig.text(0.35, -0.05, ribbon_text, ha='center', va='center', fontsize=13,
                     bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.8))

            # --- 2. Global Legend (Placed next to it on the right at x=0.62) ---
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc='center', bbox_to_anchor=(0.62, -0.05), ncol=2,
                       fontsize=13, frameon=True, edgecolor="gray", borderpad=0.5)

            # Format and save the SINGLE figure
            fig.suptitle(f"Combined {vec_type} Stability Over Time (F & N)\n(Mode: {mode} | Metric: {metric})",
                         fontsize=16, fontweight='bold', y=1.05)

            plt.subplots_adjust(wspace=0.05)
            save_path = os.path.join(save_dir, f"Combined_{vec_type}_{setting_key}_30_F_designed-synthetic-data.png")
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            plt.close(fig)
            print(f"Saved SINGLE combined figure: {save_path}")


def plot_asterisk_summary_only(pkl_path=PKL_PATH, save_dir=SAVE_DIR):
    """Standalone, taller asterisk-summary figure: PV vs TV, both monkeys,
    one column per ROI. Saved separately from the full line-plot figures
    above so those keep showing their original content unchanged.

    Asterisks are colored by monkey (blue F / orange N, matching the main
    line-plot figures); PV/TV is shown via a colored background band behind
    each condition's row-pair.

    Generates 3 figures per setting_key: both monkeys combined, monkey F
    only, and monkey N only."""
    os.makedirs(save_dir, exist_ok=True)
    structured_data = load_and_restructure_data(pkl_path)

    # condition_group_gap=None -> use draw_asterisk_summary's default spacing.
    # Single-monkey plots have no F/N pair to keep tight within a condition,
    # so they can use a smaller gap between conditions than the combined plot.
    monkey_groups = [
        (('F', 'N'), 'both monkeys', '', None),
        (('F',), 'Monkey F', '_F', 1.1),
        (('N',), 'Monkey N', '_N', 1.1),
    ]

    for setting_key, vec_types in structured_data.items():
        for monkeys, title_suffix, file_suffix, condition_group_gap in monkey_groups:
            height = summary_figure_height(n_conditions=2, monkeys=monkeys, condition_group_gap=condition_group_gap)
            fig, summary_axes = plt.subplots(1, 3, figsize=(18, height))

            conditions = None
            for ax_sum, roi in zip(summary_axes, TARGET_ROIS):
                conditions = []
                for vt in ('PV', 'TV'):
                    if vt not in vec_types:
                        continue
                    roi_data = vec_types[vt].get(roi, {})
                    conditions.append({
                        'label': vt,
                        'color': VEC_TYPE_COLORS[vt],
                        'data': {
                            monkey: {w: v['p_val'] for w, v in windows.items()}
                            for monkey, windows in roi_data.items()
                        },
                    })
                kwargs = {} if condition_group_gap is None else {'condition_group_gap': condition_group_gap}
                draw_asterisk_summary(ax_sum, conditions, STEP_SIZE, monkeys=monkeys, monkey_colors=COLORS, **kwargs)
                ax_sum.set_title(roi, fontweight='bold', fontsize=14)

            # Fixed inches-below-the-figure offset (not a flat figure-fraction)
            # so the ribbon/legend stay clear of the x-axis label regardless
            # of how tall this particular figure ended up being.
            bottom_offset = -0.35 / height

            ribbon_text = "* p < 0.05   |   ** p < 0.01   |   *** p < 0.001"
            fig.text(0.28, bottom_offset, ribbon_text, ha='center', va='center', fontsize=13,
                     bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.8))

            m_handles, m_labels = monkey_legend_handles(monkeys, monkey_colors=COLORS)
            c_handles, c_labels = condition_patch_handles(conditions)
            leg1 = fig.legend(m_handles, m_labels, loc='center', bbox_to_anchor=(0.55, bottom_offset), ncol=len(m_labels),
                               fontsize=12, frameon=True, edgecolor="gray", borderpad=0.5, title="Monkey")
            fig.add_artist(leg1)
            fig.legend(c_handles, c_labels, loc='center', bbox_to_anchor=(0.82, bottom_offset), ncol=len(c_labels),
                       fontsize=12, frameon=True, edgecolor="gray", borderpad=0.5,
                       title="Condition (background)")

            fig.suptitle(f"Significance Summary Over Time ({title_suffix})\n(Mode: {setting_key.replace('_', ' | Metric: ')})",
                         fontsize=16, fontweight='bold', y=1.02)

            plt.subplots_adjust(wspace=0.25)
            save_path = os.path.join(save_dir, f"Asterisk_Summary_{setting_key}{file_suffix}.png")
            plt.savefig(save_path, bbox_inches='tight', dpi=300)
            plt.close(fig)
            print(f"Saved: {save_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Re-plot combined PV/TV sliding-window figures + asterisk summaries.")
    parser.add_argument("--pkl-path", default=PKL_PATH, help="analyzed_vec_sum_*.pkl to load (default: baseline0-100 result).")
    parser.add_argument("--save-dir", default=SAVE_DIR, help="Directory to save figures into (default: baseline0-100 combined_plots dir).")
    args = parser.parse_args()

    plot_combined_monkeys(args.pkl_path, args.save_dir)
    plot_asterisk_summary_only(args.pkl_path, args.save_dir)