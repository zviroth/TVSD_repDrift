import pickle
import matplotlib.pyplot as plt
import numpy as np
import os

# --- 1. Configuration ---
monkey_ID = "N"
PKL_PATH = f"/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/summary_sliding_window/analyzed_vec_sum_30-10_{monkey_ID}.pkl"
STEP_SIZE = 10    # 10ms slide per window

# Manually assign Y-axis limits for each specific setting.
# Key format: (vec_type, vec_mode) -> e.g., ("PV", "Pearson")
# Value format: 
#    - A tuple: (ymin, ymax) -> Applies the same range to V1, V4, and IT (sharey=True).
#    - A dict: {'V1': (y1, y2), 'V4': (y1, y2), 'IT': (y1, y2)} -> Different ranges per ROI (sharey=False).
#    - None -> Auto-scales.
MANUAL_Y_LIMITS = {
    ("PV", "Pearson"): (-0.1, 1.0),
    ("TV", "Pearson"): (-0.1, 1.0),
    ("PV", "Spearman"): (-0.1, 1.0),
    ("TV", "Spearman"): (-0.1, 1.0)
}

def get_upper_tri(mat):
    """Extracts all raw pairwise correlations from a 2D matrix, excluding the diagonal."""
    iu = np.triu_indices(mat.shape[0], k=1)
    return mat[iu]

def get_significance_stars(pval):
    """Returns significance asterisks stacked vertically to prevent horizontal overlap."""
    if np.isnan(pval): return ""
    if pval < 0.001: return "*\n*\n*"
    if pval < 0.01:  return "*\n*"
    if pval < 0.05:  return "*"
    return ""

def extract_raw_vals(vec_results, vec_type, roi):
    """Safely extracts raw PV/TV values from the specific TVSD dictionary structure."""
    if roi not in vec_results:
        return np.array([])
        
    roi_data = vec_results[roi]
    
    # Target the exact keys from your debug output
    target_key = 'pv_vals_by_gap' if vec_type == 'PV' else 'tuning_vals_by_gap'
    
    if target_key not in roi_data:
        return np.array([])
        
    vals = roi_data[target_key]
    flat_vals = []
    
    def process_element(v):
        """Helper to safely flatten arrays or extract upper triangles of correlation matrices."""
        v_arr = np.array(v)
        # If it's a 2D square matrix, ONLY take the upper triangle to avoid the 1.0 diagonal!
        if v_arr.ndim == 2 and v_arr.shape[0] == v_arr.shape[1]:
            return get_upper_tri(v_arr)
        else:
            return v_arr.flatten()

    # Extract the data based on its container type
    if isinstance(vals, dict):
        for gap, v in vals.items():
            if str(gap) == '0' or gap == 0:
                continue
            flat_vals.extend(process_element(v))
            
    elif isinstance(vals, (list, tuple, np.ndarray)):
        if isinstance(vals, np.ndarray) and vals.ndim == 2 and vals.shape[0] == vals.shape[1]:
            flat_vals.extend(process_element(vals))
        else:
            for v in vals:
                flat_vals.extend(process_element(v))

    try:
        flat_vals = np.array(flat_vals, dtype=float)
    except (ValueError, TypeError):
        return np.array([])
    
    if flat_vals.size == 0:
        return np.array([])
        
    flat_vals = flat_vals[np.isfinite(flat_vals)]
    
    return flat_vals


def plot_raw_vector_correlations():
    # --- 2. Load Data ---
    if not os.path.exists(PKL_PATH):
        print(f"Error: Could not find pickle file at {PKL_PATH}")
        return

    with open(PKL_PATH, 'rb') as f:
        data = pickle.load(f)

    # --- 3. Extract Raw Correlations, Grouped by PV/TV, Setting & Norm Mode ---
    # Structure: settings_data[vec_type][setting_str][roi][window_id] = {...}
    settings_data = {'PV': {}, 'TV': {}}
    
    for item in data:
        window_id = item.get('window_id')
        time_ms = window_id * STEP_SIZE
        
        # In analysis.py, 'stats' contains [pv_stats, tv_stats]
        stats_list = item.get('stats', [[], []])
        pv_stats = stats_list[0] if len(stats_list) > 0 else []
        tv_stats = stats_list[1] if len(stats_list) > 1 else []
        
        vec_results = item.get('result', {})
        setting = item.get('setting', {})
        norm_mode = item.get('norm_mode', 'unknown')
        vec_mode = setting.get('vec_mode', 'unknown')
        
        if not vec_results:
            continue

        setting_str = f"norm_{norm_mode}_mode_{vec_mode}"
        setting_tuple_pv = ("PV", vec_mode)
        setting_tuple_tv = ("TV", vec_mode)

        # Initialize setting dicts if not present
        if setting_str not in settings_data['PV']:
            settings_data['PV'][setting_str] = {'V1': {}, 'V4': {}, 'IT': {}, 'setting_tuple': setting_tuple_pv}
            settings_data['TV'][setting_str] = {'V1': {}, 'V4': {}, 'IT': {}, 'setting_tuple': setting_tuple_tv}

        # Map p-values for this window
        pval_lookups = {
            'PV': {roi: pval for (roi, metric, stat, pval, perms) in pv_stats},
            'TV': {roi: pval for (roi, metric, stat, pval, perms) in tv_stats}
        }

        # Extract data for both PV and TV across ROIs
        for vec_type in ['PV', 'TV']:
            for roi in ['V1', 'V4', 'IT']:
                
                raw_corrs = extract_raw_vals(vec_results, vec_type, roi)
                if len(raw_corrs) == 0:
                    continue
                
                settings_data[vec_type][setting_str][roi][window_id] = {
                    'time_ms': time_ms,
                    'mean': np.mean(raw_corrs),
                    'lower': np.percentile(raw_corrs, 5),   
                    'upper': np.percentile(raw_corrs, 95),  
                    'pval': pval_lookups[vec_type].get(roi, np.nan)    
                }

    # --- 4. Plotting a separate figure for each vec_type & setting ---
    out_dir = os.path.dirname(PKL_PATH)
    os.makedirs(os.path.join(out_dir, "sliding_plots"), exist_ok=True)
    
    for vec_type in ['PV', 'TV']:
        for setting_str, roi_data in settings_data[vec_type].items():
            
            # Skip if there's no extracted data
            if not any(roi_data[roi] for roi in ['V1', 'V4', 'IT']):
                continue
                
            setting_tuple = roi_data['setting_tuple']
            y_lims = MANUAL_Y_LIMITS.get(setting_tuple, None)
            
            # Decide if we share the Y axis based on the user's manual limits config
            if isinstance(y_lims, tuple):
                share_y = True  
            elif isinstance(y_lims, dict):
                share_y = False 
            else:
                share_y = True # Default for PV/TV is to share (since both correlate -1 to 1)
            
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
                    print("pval:", pval)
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
                
                # Apply manual Y Limits OR Auto-scale
                if y_lims:
                    if isinstance(y_lims, dict) and roi in y_lims:
                        ax.set_ylim(y_lims[roi])
                    elif isinstance(y_lims, tuple):
                        ax.set_ylim(y_lims)
                else:
                    # Provide slight 15% headroom for vertical stars auto-scaling
                    ymin, ymax = ax.get_ylim()
                    y_range = ymax - ymin
                    ax.set_ylim(ymin, ymax + 0.15 * y_range)

                # Labeling
                if roi == 'V1' or not share_y:
                    ax.set_ylabel(f'Raw {vec_type} Pairwise Similarity', fontsize=12)
                
                # Legend placement
                if roi == 'V1':
                    ax.legend(loc='upper right', frameon=False)

            # Make the title readable
            clean_title_str = setting_str.replace('_', ' ').replace('norm', 'Norm:').replace('mode', '| Mode:')
            fig.suptitle(f'Sliding Window: {vec_type} Stability Over Time\n({clean_title_str})', fontsize=15, y=0.96)
            
            # Add Significance Ribbon
            fig.text(0.5, 0.02, '* p < 0.05   |   ** p < 0.01   |   *** p < 0.001', 
                     ha='center', va='center', fontsize=12, 
                     bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='gray', alpha=0.8))

            plt.tight_layout(rect=[0, 0.08, 1, 0.90])
            
            # Save figure into a subfolder
            save_path = os.path.join(out_dir, "sliding_vec", f'sliding_plot_{vec_type}_{setting_str}_{window_size}-{step_size}_{monkey_ID}.png')
            plt.savefig(save_path, dpi=300)
            plt.close(fig)
            print(f"Saved plot to: {save_path}")

if __name__ == '__main__':
    plot_raw_vector_correlations()