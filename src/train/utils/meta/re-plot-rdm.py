import pickle
import matplotlib.pyplot as plt
import numpy as np
import os
from collections import defaultdict

# --- Configuration ---
PKL_PATH = '/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/sliding_rdm/analyzed_rdm_sum_per_image_30_10_FN.pkl'
SAVE_DIR = '/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/sliding_dummy/combined_plots'
os.makedirs(SAVE_DIR, exist_ok=True)

TARGET_ROIS = ['V1', 'V4', 'IT']
COLORS = {'F': '#1f77b4', 'N': '#ff7f0e'}  # Blue for F, Orange for N
STEP_SIZE = 10  # Used to convert window_id to ms

def get_asterisks(p_val):
    if p_val < 0.001: return '***'
    elif p_val < 0.01: return '**'
    elif p_val < 0.05: return '*'
    return ''

def load_and_restructure_data(pkl_path):
    print(f"Loading data from {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        raw_data = pickle.load(f)
        
    structured_data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    
    for item in raw_data:
        monkey = item['monkey']
        window_id = item['window_id']
        setting = item.get('setting', {})
        
        # Group by the specific RDM analysis setting (Metric to build, Metric to compare, and Mode)
        metric = setting.get('rdm_metric', 'Unknown')
        compare = setting.get('rdm_compare_mode', 'Unknown')
        mode = setting.get('rdm_mode', 'Unknown')
        setting_key = f"Build-{metric}_Compare-{compare}_Mode-{mode}"
        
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
                structured_data[setting_key][roi][monkey][window_id] = {
                    'mean': np.mean(all_rdm_vals),
                    'ci_lower': np.percentile(all_rdm_vals, 5),
                    'ci_upper': np.percentile(all_rdm_vals, 95),
                    'p_val': pvals.get(roi, 1.0)
                }
                
    return structured_data

def plot_combined_monkeys():
    structured_data = load_and_restructure_data(PKL_PATH)
    
    if not structured_data:
        print("Error: No data was successfully parsed. Check your pickle file structure.")
        return

    for setting_key, rois_data in structured_data.items():
        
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
                
                ax.plot(x_times, means, label=f'Monkey {monkey}', color=COLORS[monkey], marker='.', linewidth=2)
                ax.fill_between(x_times, lower, upper, color=COLORS[monkey], alpha=0.15)
                
                # 1. Expand the top of the Y-axis a bit more to fit vertical text
                y_min, y_max = ax.get_ylim()
                ax.set_ylim(y_min, y_max) 
                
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

            # Format the specific subplot
            ax.set_title(roi, fontweight='bold', fontsize=14)
            ax.set_xlabel('Window Start Time (ms)', fontsize=12)
            ax.grid(True, linestyle='--', alpha=0.5)
            
            # --- Add Red Dashed Line & Label ---
            ax.axvline(x=100, color='red', linestyle='--', linewidth=1.5, alpha=0.8, zorder=1)
            # ax.text(85, 0.11, 'stim onset', color='red', transform=ax.get_xaxis_transform(),
            #         ha='left', va='bottom', fontsize=11, fontweight='bold', rotation=90)
            # ax.text(105, 0.55, 'stim onset', color='red', transform=ax.get_xaxis_transform(),
            #         ha='left', va='bottom', fontsize=11, fontweight='bold', rotation=90)
            
            # Expand the top of the Y-axis so the asterisks don't crash into the lines
            y_min, y_max = ax.get_ylim()
            ax.set_ylim(y_min, y_max) 
            
        axes[0].set_ylabel('Raw RDM Pairwise Distance/Similarity', fontsize=12)
        
        # --- 1. Asterisk Ribbon (Shifted to the left at x=0.42) ---
        ribbon_text = "* p < 0.05   |   ** p < 0.01   |   *** p < 0.001"
        fig.text(0.38, -0.05, ribbon_text, ha='center', va='center', fontsize=13, 
                 bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.8))
        
        # --- 2. Global Legend (Placed next to it on the right at x=0.62) ---
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='center', bbox_to_anchor=(0.62, -0.05), ncol=2, 
                   fontsize=13, frameon=True, edgecolor="gray", borderpad=0.5)
        
        # Format and save the SINGLE figure
        fig.suptitle(f"Combined RDM Stability Over Time (F & N)\n{setting_key.replace('_', ' | ')}", 
                     fontsize=16, fontweight='bold', y=1.05)
        
        plt.subplots_adjust(wspace=0.05)
        save_path = os.path.join(SAVE_DIR, f"Combined_RDM_{setting_key}.png")
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close(fig)
        print(f"Saved SINGLE combined figure: {save_path}")

if __name__ == "__main__":
    plot_combined_monkeys()