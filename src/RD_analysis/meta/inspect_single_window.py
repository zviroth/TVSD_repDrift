import pickle
import matplotlib.pyplot as plt
import numpy as np
import os
import sys

# Bootstrap: this file lives 1 level under RD_analysis/ (meta/), so add
# RD_analysis/ to sys.path to import the plain, top-level path_config.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import path_config

def get_null_mean_lines(mat, n_reps=30, n_lines=100):
    """
    Takes the raw matrix, permutes it n_lines times, and extracts the mean line 
    for each permutation to visualize the null distribution trends.
    """
    # If the matrix is 3D (imgs, reps, reps), average across images first for the mean line
    if mat.ndim == 3:
        mat = np.nanmean(mat, axis=0)
        
    null_lines = []
    for _ in range(n_lines):
        perm = np.random.permutation(n_reps)
        # Shuffle the matrix symmetrically
        p_mat = mat[np.ix_(perm, perm)]
        # Calculate the mean for each gap (1 to 29)
        means = [np.nanmean(np.diag(p_mat, k=g)) for g in range(1, n_reps)]
        null_lines.append(means)
        
    return null_lines

def replot_specific_window(pkl_path, target_monkey, target_window, save_path):
    print(f"Loading data from {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        raw_data = pickle.load(f)
        
    # 1. Find the exact dictionary for our target monkey and window
    target_item = None
    for item in raw_data:
        if item['monkey'] == target_monkey and item['window_id'] == target_window:
            target_item = item
            break
            
    if target_item is None:
        print(f"❌ Could not find data for Monkey {target_monkey}, Window {target_window}")
        return

    print(f"✅ Found data! Reconstructing plot for Window {target_window}...")

    # Extract the data
    result_dict = target_item['result']
    pv_stats_list = target_item['stats'][0]  
    tv_stats_list = target_item['stats'][1]  
    
    # Map stats for easy lookup
    pv_stats_map = {s[0]: {"stat": s[2], "pval": s[3], "perms": s[4]} for s in pv_stats_list}
    tv_stats_map = {s[0]: {"stat": s[2], "pval": s[3], "perms": s[4]} for s in tv_stats_list}
    
    mode = target_item['setting'].get('vec_mode', 'Spearman')
    rois = ["V1", "V4", "IT"]
    n_reps = 30 # Standard repetitions
    
    # 2. Setup the Plot Canvas (4 rows)
    fig, axes = plt.subplots(nrows=4, ncols=len(rois), figsize=(max(12, 4.4 * len(rois)), 16.0))
    
    for r_idx, roi in enumerate(rois):
        if roi not in result_dict:
            continue
            
        ax_pv_scatter = axes[0, r_idx]
        ax_pv_hist = axes[1, r_idx]
        ax_tv_scatter = axes[2, r_idx]
        ax_tv_hist = axes[3, r_idx]
        
        roi_data = result_dict[roi]
        
        # Drop gap=0 for the scatter plot
        gaps = roi_data['gaps'][1:]
        pv_mean_by_gap = roi_data['pv_mean_by_gap'][1:]
        tuning_mean_by_gap = roi_data['tuning_mean_by_gap'][1:]
        pv_vals_by_gap = roi_data['pv_vals_by_gap']
        tuning_vals_by_gap = roi_data['tuning_vals_by_gap']
        
        # --- NEW: Generate Null Trend Lines (100 samples) ---
        null_pv_lines = get_null_mean_lines(roi_data['pv_mat'], n_reps=n_reps, n_lines=100)
        null_tv_lines = get_null_mean_lines(roi_data['tuning_mat'], n_reps=n_reps, n_lines=100)
        
        # ---------------------------------------------------------
        # ROW 0 & 2: SCATTER PLOTS WITH RED NULL LINES
        # ---------------------------------------------------------
        pv_stat = pv_stats_map.get(roi, {}).get("stat", 0)
        pv_p = pv_stats_map.get(roi, {}).get("pval", 1.0)
        tv_stat = tv_stats_map.get(roi, {}).get("stat", 0)
        tv_p = tv_stats_map.get(roi, {}).get("pval", 1.0)
        
        stat_label_pv = f"Perm {mode}={pv_stat:.3f}, p={pv_p:.3g}"
        stat_label_tuning = f"Perm {mode}={tv_stat:.3f}, p={tv_p:.3g}"

        # Plot Scatter Dots
        for g in gaps:
            pv_arr = np.asarray(pv_vals_by_gap[g], dtype=float)
            tu_arr = np.asarray(tuning_vals_by_gap[g], dtype=float)

            xj_pv = np.random.normal(g, 0.02, size=len(pv_arr))
            xj_tu_only = np.random.normal(g, 0.02, size=len(tu_arr))
            ax_pv_scatter.scatter(xj_pv, pv_arr, alpha=0.18, color="tab:blue", s=20, zorder=1)
            ax_tv_scatter.scatter(xj_tu_only, tu_arr, alpha=0.22, color="gray", s=22, zorder=1)

        # Plot Null Lines (Faint Red)
        for i, null_line in enumerate(null_pv_lines):
            # Only add the label to the first line so it doesn't clutter the legend
            lbl = "Null trend samples" if i == 0 else None
            ax_pv_scatter.plot(gaps, null_line, color="red", alpha=0.08, linewidth=1, label=lbl, zorder=2)
            
        for i, null_line in enumerate(null_tv_lines):
            lbl = "Null trend samples" if i == 0 else None
            ax_tv_scatter.plot(gaps, null_line, color="red", alpha=0.08, linewidth=1, label=lbl, zorder=2)

        # Plot Observed Mean Lines (Bold, on top of everything)
        ax_pv_scatter.plot(gaps, pv_mean_by_gap, "o-", color="blue", linewidth=2.5, markersize=6, label="Observed PV mean", zorder=3)
        ax_tv_scatter.plot(gaps, tuning_mean_by_gap, "o-", color="darkorange", linewidth=2.5, markersize=6, label="Observed TV mean", zorder=3)
        
        # Formatting PV Scatter
        ax_pv_scatter.set_title(f"{roi} PV Scatter")
        if r_idx == 0: ax_pv_scatter.set_ylabel("PV Correlation")
        ax_pv_scatter.set_ylim(0.0, 0.5)
        ax_pv_scatter.grid(alpha=0.2)
        ax_pv_scatter.text(0.98, 0.05, stat_label_pv, transform=ax_pv_scatter.transAxes, ha='right', va='bottom',
                           fontsize=8, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        ax_pv_scatter.legend(frameon=True, fontsize=9, loc="upper right", framealpha=0.8)

        # Formatting TV Scatter
        ax_tv_scatter.set_title(f"{roi} Tuning Scatter")
        ax_tv_scatter.set_xlabel("Repetition Gap")
        if r_idx == 0: ax_tv_scatter.set_ylabel("Tuning Correlation")
        ax_tv_scatter.set_ylim(-0.1, 0.1)
        ax_tv_scatter.grid(alpha=0.2)
        ax_tv_scatter.text(0.98, 0.05, stat_label_tuning, transform=ax_tv_scatter.transAxes, ha='right', va='bottom',
                           fontsize=8, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        ax_tv_scatter.legend(frameon=True, fontsize=9, loc="upper right", framealpha=0.8)

        # ---------------------------------------------------------
        # ROW 1 & 3: NULL DISTRIBUTION HISTOGRAMS
        # ---------------------------------------------------------
        # PV Null Plot
        if roi in pv_stats_map and pv_stats_map[roi]["perms"] is not None:
            perms_pv = np.array(pv_stats_map[roi]["perms"])
            calc_pv_p = (np.sum(perms_pv <= pv_stat) + 1) / (len(perms_pv) + 1)
            
            ax_pv_hist.hist(perms_pv, bins=30, alpha=0.6, color="black", edgecolor="black", linewidth=0.5)
            ax_pv_hist.axvline(pv_stat, color="tab:blue", linewidth=3, label=f"Obs={pv_stat:.3f} (p={calc_pv_p:.4f})")
            ax_pv_hist.axvline(np.quantile(perms_pv, 0.05), color="red", linestyle="--", linewidth=2, label="α=0.05 (Left-tail)")
            
            ax_pv_hist.set_title(f"{roi} PV Null Dist (N={len(perms_pv)})")
            if r_idx == 0: ax_pv_hist.set_ylabel("Count")
            ax_pv_hist.legend(frameon=False, fontsize=8)
            ax_pv_hist.grid(alpha=0.2)

        # TV Null Plot
        if roi in tv_stats_map and tv_stats_map[roi]["perms"] is not None:
            perms_tv = np.array(tv_stats_map[roi]["perms"])
            calc_tv_p = (np.sum(perms_tv <= tv_stat) + 1) / (len(perms_tv) + 1)
            
            ax_tv_hist.hist(perms_tv, bins=30, alpha=0.6, color="black", edgecolor="black", linewidth=0.5)
            ax_tv_hist.axvline(tv_stat, color="darkorange", linewidth=3, label=f"Obs={tv_stat:.3f} (p={calc_tv_p:.4f})")
            ax_tv_hist.axvline(np.quantile(perms_tv, 0.05), color="red", linestyle="--", linewidth=2, label="α=0.05 (Left-tail)")
            
            ax_tv_hist.set_title(f"{roi} Tuning Null Dist (N={len(perms_tv)})")
            ax_tv_hist.set_xlabel(f"Permuted {mode}")
            if r_idx == 0: ax_tv_hist.set_ylabel("Count")
            ax_tv_hist.legend(frameon=False, fontsize=8)
            ax_tv_hist.grid(alpha=0.2)

    fig.suptitle(f"Reconstructed: {mode} stability test & Null Distributions - Monkey {target_monkey} (Window {target_window})", fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.show()
    print(f"🎉 Successfully rendered reconstructed plot with Null Trends!")

# ==========================================
# Run the function
# ==========================================
if __name__ == "__main__":
    window_ID = 6  # Change this to the desired window ID
    PKL_PATH = f'{path_config.DATA_ROOT}/analysis/sliding_vecs/analyzed_vec_sum_30_10_F.pkl'
    SAVE_PATH = f'{path_config.DATA_ROOT}/analysis/sliding_vecs/single_window_insp/reconstructed_vec_analysis_F_window{window_ID}.png'
    
    replot_specific_window(
        pkl_path=PKL_PATH, 
        target_monkey='F', 
        target_window=window_ID, 
        save_path=SAVE_PATH
    )