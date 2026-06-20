import pickle
import matplotlib.pyplot as plt
import numpy as np
import os

# --- 1. Configuration ---
window_size = 20   # 30ms window size (kept from your original script)
step_size = 10    # 10ms slide per window

# Point directly to the file where both monkeys were saved
PKL_PATH = f"/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/sliding_rdm/analyzed_rdm_euclidean_sum_{window_size}_{step_size}_N.pkl"
out_dir = "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/summary_sliding_window/sliding_rdm"

os.makedirs(out_dir, exist_ok=True)

MANUAL_Y_LIMITS = {
    ("euclidean", "Pearson", "Spearman"): (5, 25),
    ("Spearman", "Pearson", "Spearman"): (-0.1, 1.0),
    ("euclidean", "euclidean", "Spearman"): (0, 900),
    ("Spearman", "euclidean", "Spearman"): (-0.1, 1.0)
}

def get_upper_tri(mat):
    """Extracts all raw pairwise correlations from the matrix, excluding the diagonal."""
    iu = np.triu_indices(mat.shape[0], k=1)
    return mat[iu]

def get_significance_stars(pval):
    """Returns significance asterisks stacked vertically to prevent horizontal overlap."""
    if np.isnan(pval): return ""
    if pval < 0.001: return "*\n*\n*"
    if pval < 0.01:  return "*\n*"
    if pval < 0.05:  return "*"
    return ""

def plot_raw_rdm_correlations():
    # --- 2. Load Data ---
    with open(PKL_PATH, 'rb') as f:
        data = pickle.load(f)

    # --- 3. Extract Raw Correlations, Grouped by Monkey, Setting & Norm Mode ---
    # Dictionary structure: settings_data[monkey][setting_str] = {...}
    settings_data = {}
    
    for item in data:
        # Dynamically extract monkey ID from the saved data
        monkey = item.get('monkey', 'Unknown')
        
        if monkey not in settings_data:
            settings_data[monkey] = {}

        window_id = item['window_id']
        time_ms = window_id * step_size
        
        rdm_sum = item.get('analyzed_rdm_sum')
        trend_tests = item.get('result', [])
        setting = item.get('setting', {})
        norm_mode = item.get('norm_mode', 'unknown')
        
        if not rdm_sum:
            continue

        # Create setting identifier and setting tuple for Y-limit lookup
        setting_str = f"norm_{norm_mode}_metric_{setting.get('rdm_metric', 'u')}_compare_{setting.get('rdm_compare_mode', 'u')}_mode_{setting.get('rdm_mode', 'u')}"
        setting_tuple = (setting.get('rdm_compare_mode', 'u'), setting.get('rdm_metric', 'u'), setting.get('rdm_mode', 'u'))
        
        if setting_str not in settings_data[monkey]:
            settings_data[monkey][setting_str] = {'V1': {}, 'V4': {}, 'IT': {}, 'setting_tuple': setting_tuple}

        # Map p-values for this window by ROI (trend_tests outputs tuple: (monkey, roi, stat, pval, perms))
        pval_lookup = {roi: pval for (test_monkey, roi, stat, pval, perms) in trend_tests}

        for roi in ['V1', 'V4', 'IT']:
            if roi not in rdm_sum:
                continue
                
            sim_mat = rdm_sum[roi]['sim_mat']
            raw_corrs = get_upper_tri(sim_mat)
            raw_corrs = raw_corrs[np.isfinite(raw_corrs)] 
            
            if len(raw_corrs) == 0:
                continue
            
            # Using 5th and 95th percentiles instead of absolute min/max
            settings_data[monkey][setting_str][roi][window_id] = {
                'time_ms': time_ms,
                'mean': np.mean(raw_corrs),
                'lower': np.percentile(raw_corrs, 5),   
                'upper': np.percentile(raw_corrs, 95),  
                'pval': pval_lookup.get(roi, np.nan)    
            }
    
    # --- 4. Plotting iteratively for each monkey and setting ---
    for monkey, monkey_settings in settings_data.items():
        print(f"\n--- Generating plots for Monkey {monkey} ---")
        
        for setting_str, roi_data in monkey_settings.items():
            is_eucl_compare = 'compare_euclidean' in setting_str.lower()
            setting_tuple = roi_data['setting_tuple']
            y_lims = MANUAL_Y_LIMITS.get(setting_tuple, None)
            
            # Decide if we share the Y axis based on the user's manual limits config
            if isinstance(y_lims, tuple):
                share_y = True  
            elif isinstance(y_lims, dict):
                share_y = False 
            else:
                share_y = not is_eucl_compare 
            
            fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), sharey=share_y)
            rois = ['V1', 'V4', 'IT']
            colors = {'V1': '#1f77b4', 'V4': '#2ca02c', 'IT': '#ff7f0e'} 

            for ax, roi in zip(axes, rois):
                windows = sorted(roi_data[roi].keys())
                if not windows:
                    ax.set_visible(False)
                    continue

                times = [roi_data[roi][w]['time_ms'] for w in windows]
                means = [roi_data[roi][w]['mean'] for w in windows]
                lowers = [roi_data[roi][w]['lower'] for w in windows]
                uppers = [roi_data[roi][w]['upper'] for w in windows]

                # Shaded area for raw correlation spread (5th to 95th percentile)
                ax.fill_between(times, lowers, uppers, color=colors[roi], alpha=0.2, label='Raw Corrs (5th-95th Pct)')
                
                # Solid line for mean correlation
                ax.plot(times, means, color=colors[roi], linewidth=2.5, marker='o', markersize=4, label='Mean Value')

                # Add Significance Stars (Vertically Stacked)
                for w_idx, w in enumerate(windows):
                    pval = roi_data[roi][w]['pval']
                    stars = get_significance_stars(pval)
                    if stars:
                        ax.annotate(stars, 
                                    xy=(times[w_idx], uppers[w_idx]), 
                                    xytext=(0, 5), 
                                    textcoords="offset points", 
                                    ha='center', va='bottom', 
                                    fontsize=11, fontweight='bold', color='black',
                                    linespacing=0.6)

                # Formatting
                ax.set_title(f'{roi}', fontsize=14, fontweight='bold')
                ax.set_xlabel('Window Start Time (ms)', fontsize=12)
                ax.grid(True, linestyle='--', alpha=0.5)
                
                # --- Apply manual Y Limits OR Auto-scale Euclidean ---
                if y_lims:
                    if isinstance(y_lims, dict) and roi in y_lims:
                        ax.set_ylim(y_lims[roi])
                    elif isinstance(y_lims, tuple):
                        ax.set_ylim(y_lims)
                else:
                    if is_eucl_compare:
                        ymin, ymax = ax.get_ylim()
                        y_range = ymax - ymin
                        ax.set_ylim(ymin, ymax + 0.4 * y_range)

                # Labeling
                if roi == 'V1' or not share_y:
                    if is_eucl_compare:
                        ax.set_ylabel('Raw RDM Pairwise Distance', fontsize=12)
                    else:
                        ax.set_ylabel('Raw RDM Pairwise Similarity', fontsize=12)
                
                # Legend placement
                if roi == 'V1':
                    ax.legend(loc='upper left' if is_eucl_compare else 'upper right', frameon=False)

            # Make the title readable by parsing the setting string
            clean_title_str = setting_str.replace('_', ' ').replace('norm', 'Norm:').replace('metric', '| RDM Metric:').replace('compare', '| Compare:').replace('mode', '| Mode:')
            
            # Explicitly label the monkey in the plot title
            fig.suptitle(f'Monkey {monkey} | Sliding Window: Overall RDM Stability Over Time\n({clean_title_str})', fontsize=15, y=0.96)
            
            # Add Significance Ribbon
            fig.text(0.5, 0.02, '* p < 0.05   |   ** p < 0.01   |   *** p < 0.001', 
                     ha='center', va='center', fontsize=12, 
                     bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='gray', alpha=0.8))

            # Adjust layout to fit title and ribbon
            plt.tight_layout(rect=[0, 0.08, 1, 0.90])
            
            # Save figure with dynamic monkey ID in the filename
            save_path = os.path.join(out_dir, f'sliding_plot_{setting_str}_{window_size}-{step_size}_monkey_{monkey}.png')
            plt.savefig(save_path, dpi=300)
            plt.close(fig)
            print(f"Saved plot to: {save_path}")

if __name__ == '__main__':
    plot_raw_rdm_correlations()