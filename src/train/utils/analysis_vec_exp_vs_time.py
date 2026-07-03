import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from matplotlib.lines import Line2D

# --- 1. Import Internal Functions ---
try:
    from src.train.utils.permutation import compute_and_perm_test_vecs, _upper_triangle_excluding_diag
except ImportError:
    try:
        from permutation import compute_and_perm_test_vecs, _upper_triangle_excluding_diag
    except ImportError:
        raise ImportError("Could not import internal utilities. Check your PYTHONPATH.")

# --- Configuration ---
PKL_PATH = "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/no-window/vecs/analyzed_vec_sum_FN.pkl"
SAVE_BASE_DIR = "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/exp_vs_time/vecs"

TARGET_ROIS = ['V1', 'V4', 'IT']
N_DAYS = 4
N_PERMUTATIONS = 1000

# Options: "majority" (votes) or "strict" (drops mixed repetitions)
SPLIT_MODE = "majority" 

def extract_gap_stats(sim_mat):
    """Extract mean and 5-95 percentiles for each time gap from a square matrix."""
    n = sim_mat.shape[0]
    gaps = list(range(1, n))
    means = []
    lowers = []
    uppers = []
    
    for g in gaps:
        vals = np.diag(sim_mat, k=g)
        vals = vals[np.isfinite(vals)]  # Drop NaNs
        
        if len(vals) > 0:
            means.append(np.mean(vals))
            lowers.append(np.percentile(vals, 5))
            uppers.append(np.percentile(vals, 95))
        else:
            means.append(np.nan)
            lowers.append(np.nan)
            uppers.append(np.nan)
            
    return gaps, means, lowers, uppers

def get_day_splits(monkey, split_mode="majority"):
    """
    Extracts real day splits from the raw test trials data.
    split_mode:
        - 'majority': Assigns repetition to the day where the majority of images were recorded.
        - 'strict': Only assigns repetition if ALL images in that repetition share the exact same day.
    """
    raw_path = f"/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/test_data/monkey_{monkey}/test_trials_full_data_monkey_{monkey}.pkl"
    
    print(f"    -> Extracting real day mappings from {raw_path} (Mode: {split_mode})...")
    with open(raw_path, 'rb') as f:
        raw_data = pickle.load(f)
        
    # Collect all day IDs associated with each repetition index (0-29)
    rep_to_days = defaultdict(list)
    for tr in raw_data:
        rep_idx = int(tr['allmat_row'][3]) - 1  # Convert 1-30 to 0-29
        day_id = int(tr['day_id'])
        rep_to_days[rep_idx].append(day_id)
        
    # Apply chosen algorithm
    day_to_reps = defaultdict(list)
    for rep_idx in range(30):
        if not rep_to_days[rep_idx]:
            continue
        days = rep_to_days[rep_idx]
        
        if split_mode == "majority":
            majority_day = max(set(days), key=days.count)
            day_to_reps[majority_day].append(rep_idx)
            
        elif split_mode == "strict":
            unique_days = set(days)
            if len(unique_days) == 1:
                # Perfect purity: exactly 1 day present
                pure_day = list(unique_days)[0]
                day_to_reps[pure_day].append(rep_idx)
            else:
                # Create a quick tally for the console warning
                tally = {day: days.count(day) for day in unique_days}
                print(f"       [Strict Mode] Dropping mixed Repetition {rep_idx} - Split: {tally}")
        
    # Sort the days and return the lists of repetitions
    sorted_days = sorted(day_to_reps.keys())
    day_splits = [day_to_reps[d] for d in sorted_days]
    
    print(f"    -> Real Day Splits for Monkey {monkey}: {[len(s) for s in day_splits]} reps per day respectively.")
    return day_splits

def run_time_resolution_analysis(full_pv_mat, full_tv_mat, monkey):
    """Takes 30x30 matrices and runs both Within-Day and Across-Day stability."""
    day_splits = get_day_splits(monkey, split_mode=SPLIT_MODE)
    n_actual_days = len(day_splits)
    
    pv_within_res, tv_within_res = [], []
    
    # --- A. WITHIN-DAY ANALYSIS ---
    for day_idx, reps in enumerate(day_splits):
        if len(reps) < 2: continue
        
        day_pv = full_pv_mat[np.ix_(reps, reps)]
        day_tv = full_tv_mat[np.ix_(reps, reps)]
        
        pv_s, pv_p, _, tv_s, tv_p, _ = compute_and_perm_test_vecs(
            pv_mat_pre=day_pv, 
            tuning_mat_pre=day_tv, 
            n_permutations=N_PERMUTATIONS, 
            stat_mode="spearman",
            show_progress=False
        )
        
        gaps_p, means_p, lowers_p, uppers_p = extract_gap_stats(day_pv)
        gaps_t, means_t, lowers_t, uppers_t = extract_gap_stats(day_tv)
        
        # day_idx + 1 assumes the sorted days list lines up (1, 2, 3, 4)
        pv_within_res.append({'day': day_idx + 1, 'n_reps': len(reps), 'gaps': gaps_p, 'means': means_p, 'lowers': lowers_p, 'uppers': uppers_p, 'pval': pv_p})
        tv_within_res.append({'day': day_idx + 1, 'n_reps': len(reps), 'gaps': gaps_t, 'means': means_t, 'lowers': lowers_t, 'uppers': uppers_t, 'pval': tv_p})
        
    # --- B. ACROSS-DAY ANALYSIS ---
    across_pv_mat = np.zeros((n_actual_days, n_actual_days))
    across_tv_mat = np.zeros((n_actual_days, n_actual_days))
    
    for i in range(n_actual_days):
        for j in range(n_actual_days):
            pv_block = full_pv_mat[np.ix_(day_splits[i], day_splits[j])]
            tv_block = full_tv_mat[np.ix_(day_splits[i], day_splits[j])]
            
            if i == j:
                across_pv_mat[i, j] = np.nanmean(_upper_triangle_excluding_diag(pv_block))
                across_tv_mat[i, j] = np.nanmean(_upper_triangle_excluding_diag(tv_block))
            else:
                across_pv_mat[i, j] = np.nanmean(pv_block)
                across_tv_mat[i, j] = np.nanmean(tv_block)
                
    pv_s_acc, pv_p_acc, _, tv_s_acc, tv_p_acc, _ = compute_and_perm_test_vecs(
        pv_mat_pre=across_pv_mat, 
        tuning_mat_pre=across_tv_mat, 
        n_permutations=N_PERMUTATIONS, 
        stat_mode="spearman",
        show_progress=False
    )
    
    g_p_acc, m_p_acc, l_p_acc, u_p_acc = extract_gap_stats(across_pv_mat)
    g_t_acc, m_t_acc, l_t_acc, u_t_acc = extract_gap_stats(across_tv_mat)
    
    pv_across_res = {'gaps': g_p_acc, 'means': m_p_acc, 'lowers': l_p_acc, 'uppers': u_p_acc, 'pval': pv_p_acc}
    tv_across_res = {'gaps': g_t_acc, 'means': m_t_acc, 'lowers': l_t_acc, 'uppers': u_t_acc, 'pval': tv_p_acc}
    
    return pv_within_res, pv_across_res, tv_within_res, tv_across_res

def get_asterisks(p_val):
    if np.isnan(p_val): return 'ns'
    if p_val < 0.001: return '***'
    elif p_val < 0.01: return '**'
    elif p_val < 0.05: return '*'
    return 'ns'

# --- 3. Plotting Logic ---
def plot_resolution_stability(window_id, metric_name, vec_type, monkey_data_dict):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    cmap_F = plt.cm.Blues(np.linspace(0.4, 1.0, N_DAYS))
    cmap_N = plt.cm.Oranges(np.linspace(0.4, 1.0, N_DAYS))
    cmaps = {'F': cmap_F, 'N': cmap_N}
    base_colors = {'F': '#1f77b4', 'N': '#ff7f0e'}
    
    for col, roi in enumerate(TARGET_ROIS):
        ax_in = axes[0, col]
        ax_acc = axes[1, col]
        
        for monkey in ['F', 'N']:
            if monkey not in monkey_data_dict or roi not in monkey_data_dict[monkey]:
                continue
                
            roi_data = monkey_data_dict[monkey][roi]
            within_res = roi_data['within']
            across_res = roi_data['across']
            
            # --- Top Row: Within-Day ---
            for day_idx, day_res in enumerate(within_res):
                # Safeguard against having more days than expected
                c_idx = min(day_idx, len(cmaps[monkey]) - 1)
                c = cmaps[monkey][c_idx]
                
                ast = get_asterisks(day_res['pval'])
                label = f"Monkey-{monkey} Day {day_res['day']} (n={day_res['n_reps']}) : {ast}"
                
                ax_in.plot(day_res['gaps'], day_res['means'], marker='o', color=c, 
                           linewidth=2, markersize=5, label=label)
                ax_in.fill_between(day_res['gaps'], day_res['lowers'], day_res['uppers'], 
                                   color=c, alpha=0.15)
                
            # --- Bottom Row: Across-Day ---
            ast_acc = get_asterisks(across_res['pval'])
            label_acc = f"Monkey {monkey} : {ast_acc}"
            c_base = base_colors[monkey]
            
            ax_acc.plot(across_res['gaps'], across_res['means'], marker='D', color=c_base, 
                        linewidth=2.5, markersize=8, label=label_acc)
            ax_acc.fill_between(across_res['gaps'], across_res['lowers'], across_res['uppers'], 
                                color=c_base, alpha=0.15)
                
        # Formatting for Within-Day axes
        ax_in.set_title(f"{roi} - Within Day", fontweight='bold', fontsize=14)
        ax_in.set_xlabel("Repetition Gap (Trials)", fontsize=11)
        ax_in.set_ylim(0.0, 0.75)
        ax_in.grid(True, linestyle='--', alpha=0.5)
        
        # Formatting for Across-Day axes
        ax_acc.set_title(f"{roi} - Across Day", fontweight='bold', fontsize=14)
        ax_acc.set_xlabel("Day Gap", fontsize=11)
        if 'across' in roi_data:
            ax_acc.set_xticks(roi_data['across']['gaps'])
        ax_acc.set_ylim(0.0, 0.75)
        ax_acc.grid(True, linestyle='--', alpha=0.5)
        
        # Legends
        ax_in.legend(fontsize=9, loc='lower left', framealpha=0.9, ncol=2)
        ax_acc.legend(fontsize=11, loc='lower left', framealpha=0.9)
        
    axes[0, 0].set_ylabel(f"{vec_type} Correlation", fontsize=12)
    axes[1, 0].set_ylabel(f"{vec_type} Correlation", fontsize=12)
    
    # Global Explainer Ribbon
    fig.text(0.5, 0.02, "* p < 0.05   |   ** p < 0.01   |   *** p < 0.001", 
             ha='center', va='center', fontsize=13, 
             bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.8))
             
    fig.suptitle(f"{vec_type} Stability: Within-Day vs Across-Day (Monkeys F & N)\nWindow {window_id} | Metric: {metric_name} | Split Mode: {SPLIT_MODE.capitalize()}", 
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.94])
    
    os.makedirs(SAVE_BASE_DIR, exist_ok=True)
    
    save_path = os.path.join(SAVE_BASE_DIR, f"Combined_{vec_type}_Resolution_{SPLIT_MODE}_Win{window_id}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {save_path}")

# --- 4. Main Execution ---
def main():
    print(f"Loading data from {PKL_PATH}...")
    with open(PKL_PATH, 'rb') as f:
        raw_data = pickle.load(f)
        
    analysis_queue = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(dict))))
    
    for item in raw_data:
        monkey = item.get('monkey')
        window_id = item.get('window_id', 0)
        setting = item.get('setting', {})
        metric_name = setting.get('vec_metric', 'Unknown')
        
        result_dict = item.get('result', {})
        
        for roi in TARGET_ROIS:
            if roi not in result_dict: continue
            
            roi_data = result_dict[roi]
            
            if 'pv_mat' in roi_data and 'tuning_mat' in roi_data:
                pv_w, pv_a, tv_w, tv_a = run_time_resolution_analysis(roi_data['pv_mat'], roi_data['tuning_mat'], monkey)

                analysis_queue[metric_name][window_id]['PV'][monkey][roi] = {'within': pv_w, 'across': pv_a}
                analysis_queue[metric_name][window_id]['TV'][monkey][roi] = {'within': tv_w, 'across': tv_a}

    for metric, windows in analysis_queue.items():
        for window_id, vec_types in windows.items():
            for vec_type, monkey_data_dict in vec_types.items():
                plot_resolution_stability(window_id, metric, vec_type, monkey_data_dict)

if __name__ == "__main__":
    main()