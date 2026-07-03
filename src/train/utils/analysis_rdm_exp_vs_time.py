import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from matplotlib.lines import Line2D

# --- 1. Import Internal Functions ---
try:
    from src.train.utils.rdm import permutation_test_on_rdm
    from src.train.utils.permutation import _upper_triangle_excluding_diag
except ImportError:
    try:
        from rdm import permutation_test_on_rdm
        from permutation import _upper_triangle_excluding_diag
    except ImportError:
        raise ImportError("Could not import internal utilities. Check your PYTHONPATH.")

# --- Configuration ---
PKL_PATH = "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/no-window/rdm/analyzed_rdm_sum_FN.pkl"
SAVE_BASE_DIR = "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/exp_vs_time/rdm"

TARGET_ROIS = ['V1', 'V4', 'IT']
N_PERMUTATIONS = 1000

# Options: "majority" (votes) or "strict" (drops mixed repetitions)
SPLIT_MODE = "strict" 

def extract_gap_stats(sim_mat, reps=None, mixed_reps=None):
    """Extract mean and 5-95 percentiles, and flag if the gap includes mixed data."""
    n = sim_mat.shape[0]
    gaps = list(range(1, n))
    means, lowers, uppers, is_mixed_gap = [], [], [], []
    
    for g in gaps:
        vals = []
        gap_mixed = False
        
        # Manually extract the diagonal to check the original repetitions
        for i in range(n - g):
            j = i + g
            val = sim_mat[i, j]
            if np.isfinite(val):
                vals.append(val)
                # Check if this specific pair includes any mixed repetitions
                if reps is not None and mixed_reps is not None:
                    if reps[i] in mixed_reps or reps[j] in mixed_reps:
                        gap_mixed = True
        
        if len(vals) > 0:
            means.append(np.mean(vals))
            lowers.append(np.percentile(vals, 5))
            uppers.append(np.percentile(vals, 95))
            is_mixed_gap.append(gap_mixed)
        else:
            means.append(np.nan)
            lowers.append(np.nan)
            uppers.append(np.nan)
            is_mixed_gap.append(False)
            
    return gaps, means, lowers, uppers, is_mixed_gap

def get_day_splits(monkey, split_mode="majority"):
    """Extracts day splits and tracks which original repetitions were mixed."""
    raw_path = f"/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/test_data/monkey_{monkey}/test_trials_full_data_monkey_{monkey}.pkl"
    
    print(f"    -> Extracting real day mappings from {raw_path} (Mode: {split_mode})...")
    with open(raw_path, 'rb') as f:
        raw_data = pickle.load(f)
        
    rep_to_days = defaultdict(list)
    for tr in raw_data:
        rep_idx = int(tr['allmat_row'][3]) - 1  
        day_id = int(tr['day_id'])
        rep_to_days[rep_idx].append(day_id)
        
    day_to_reps = defaultdict(list)
    mixed_reps = set()
    
    for rep_idx in range(30):
        if not rep_to_days[rep_idx]:
            continue
        days = rep_to_days[rep_idx]
        unique_days = set(days)
        
        # Track globally if this repetition spanned multiple days
        if len(unique_days) > 1:
            mixed_reps.add(rep_idx)
        
        if split_mode == "majority":
            majority_day = max(unique_days, key=days.count)
            day_to_reps[majority_day].append(rep_idx)
            
        elif split_mode == "strict":
            if len(unique_days) == 1:
                pure_day = list(unique_days)[0]
                day_to_reps[pure_day].append(rep_idx)
            else:
                tally = {day: days.count(day) for day in unique_days}
                print(f"       [Strict Mode] Dropping mixed Repetition {rep_idx} - Split: {tally}")
        
    sorted_days = sorted(day_to_reps.keys())
    day_splits = [day_to_reps[d] for d in sorted_days]
    
    print(f"    -> Real Day Splits for Monkey {monkey}: {[len(s) for s in day_splits]} reps per day respectively.")
    return day_splits, mixed_reps

def run_time_resolution_analysis(full_sim_mat, monkey, rdm_compare_mode):
    day_splits, mixed_reps = get_day_splits(monkey, split_mode=SPLIT_MODE)
    n_days = len(day_splits)
    
    within_res = []
    
    # --- A. WITHIN-DAY ANALYSIS ---
    for day_idx, reps in enumerate(day_splits):
        if len(reps) < 2: continue
        
        day_sim = full_sim_mat[np.ix_(reps, reps)]
        
        stat, pval, _ = permutation_test_on_rdm(
            roi_data_masked=np.array([]), 
            n_permutations=N_PERMUTATIONS, 
            rdm_compare_mode=rdm_compare_mode,
            stat_mode="spearman",
            sim_mat=day_sim,
            show_progress=False
        )
        
        gaps, means, lowers, uppers, mixed_flags = extract_gap_stats(day_sim, reps, mixed_reps)
        within_res.append({
            'day': day_idx + 1, 'n_reps': len(reps), 'gaps': gaps, 'means': means, 
            'lowers': lowers, 'uppers': uppers, 'mixed_flags': mixed_flags, 'pval': pval
        })

    # --- B. ACROSS-DAY ANALYSIS ---
    across_sim_mat = np.zeros((n_days, n_days))
    
    for i in range(n_days):
        for j in range(n_days):
            block = full_sim_mat[np.ix_(day_splits[i], day_splits[j])]
            if i == j:
                across_sim_mat[i, j] = np.nanmean(_upper_triangle_excluding_diag(block))
            else:
                across_sim_mat[i, j] = np.nanmean(block)
                
    stat_acc, pval_acc, _ = permutation_test_on_rdm(
        roi_data_masked=np.array([]), 
        n_permutations=N_PERMUTATIONS, 
        rdm_compare_mode=rdm_compare_mode,
        stat_mode="spearman",
        sim_mat=across_sim_mat,
        show_progress=False
    )
    
    g_acc, m_acc, l_acc, u_acc, _ = extract_gap_stats(across_sim_mat)
    across_res = {'gaps': g_acc, 'means': m_acc, 'lowers': l_acc, 'uppers': u_acc, 'pval': pval_acc}
    
    return within_res, across_res, n_days

def get_asterisks(p_val):
    if np.isnan(p_val): return 'ns'
    if p_val < 0.001: return '***'
    elif p_val < 0.01: return '**'
    elif p_val < 0.05: return '*'
    return 'ns'

# --- 3. Plotting Logic ---
def plot_resolution_stability(window_id, setting_str, rdm_compare_mode, monkey_data_dict):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    cmap_F = plt.cm.Blues(np.linspace(0.4, 1.0, 4))
    cmap_N = plt.cm.Oranges(np.linspace(0.4, 1.0, 4))
    cmaps = {'F': cmap_F, 'N': cmap_N}
    base_colors = {'F': '#1f77b4', 'N': '#ff7f0e'}
    
    is_euclidean = rdm_compare_mode.lower() == 'euclidean'
    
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
                c_idx = min(day_idx, len(cmaps[monkey]) - 1)
                c = cmaps[monkey][c_idx]
                
                ast = get_asterisks(day_res['pval'])
                label = f"M-{monkey} Day {day_res['day']} (n={day_res['n_reps']}) : {ast}"
                
                ax_in.plot(day_res['gaps'], day_res['means'], marker='o', color=c, 
                           linewidth=2, markersize=5, label=label)
                ax_in.fill_between(day_res['gaps'], day_res['lowers'], day_res['uppers'], 
                                   color=c, alpha=0.15)
                
                # Plot RED rings around the averaged dots that include mixed data
                mixed_gaps = [g for g, is_mixed in zip(day_res['gaps'], day_res['mixed_flags']) if is_mixed]
                mixed_means = [m for m, is_mixed in zip(day_res['means'], day_res['mixed_flags']) if is_mixed]
                
                if mixed_gaps:
                    ax_in.scatter(mixed_gaps, mixed_means, facecolors='none', edgecolors='red', 
                                  linewidths=1.5, s=60, zorder=5)
                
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
        ax_in.grid(True, linestyle='--', alpha=0.5)
        
        # Formatting for Across-Day axes
        ax_acc.set_title(f"{roi} - Across Day", fontweight='bold', fontsize=14)
        ax_acc.set_xlabel("Day Gap", fontsize=11)
        if 'across' in roi_data:
            ax_acc.set_xticks(roi_data['across']['gaps'])
        ax_acc.grid(True, linestyle='--', alpha=0.5)
        
        # Dynamic Limits based on Metric type
        if is_euclidean:
            ax_in.set_ylim(0, 250)
            ax_acc.set_ylim(0, 250)
        else:
            ax_in.set_ylim(-0.1, 0.75)
            ax_acc.set_ylim(-0.1, 0.75)
        
        leg_loc = 'upper left' if is_euclidean else 'lower left'
        ax_in.legend(fontsize=9, loc=leg_loc, framealpha=0.9, ncol=2)
        ax_acc.legend(fontsize=11, loc=leg_loc, framealpha=0.9)
        
    y_label = 'RDM Euclidean Distance' if is_euclidean else f'RDM {rdm_compare_mode} Correlation'
    axes[0, 0].set_ylabel(y_label, fontsize=12)
    axes[1, 0].set_ylabel(y_label, fontsize=12)
    
    # Global Explainer Ribbon
    fig.text(0.5, 0.02, "* p < 0.05   |   ** p < 0.01   |   *** p < 0.001   |   (Red Rings = Mean includes mixed days)", 
             ha='center', va='center', fontsize=13, 
             bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.8))
             
    fig.suptitle(f"RDM Stability: Within-Day vs Across-Day (Monkeys F & N)\nWindow {window_id} | {setting_str} | Split Mode: {SPLIT_MODE.capitalize()}", 
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.94])
    
    safe_setting_str = setting_str.replace(" | ", "_").replace(":", "-").replace(" ", "")
    save_dir = os.path.join(SAVE_BASE_DIR, safe_setting_str)
    os.makedirs(save_dir, exist_ok=True)
    
    save_path = os.path.join(save_dir, f"Combined_RDM_Resolution_{SPLIT_MODE}_Win{window_id}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {save_path}")

# --- 4. Main Execution ---
def main():
    print(f"Loading data from {PKL_PATH}...")
    with open(PKL_PATH, 'rb') as f:
        raw_data = pickle.load(f)
        
    analysis_queue = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    
    for item in raw_data:
        monkey = item.get('monkey')
        window_id = item.get('window_id', 0)
        setting = item.get('setting', {})
        
        rdm_compare_mode = setting.get('rdm_compare_mode', 'Unknown')
        rdm_metric = setting.get('rdm_metric', 'Unknown')
        rdm_mode = setting.get('rdm_mode', 'Unknown')
        
        setting_str = f"Build: {rdm_metric} | Compare: {rdm_compare_mode} | Mode: {rdm_mode}"
        
        analyzed_rdm_sum = item.get('analyzed_rdm_sum', {})
        
        for roi in TARGET_ROIS:
            if roi not in analyzed_rdm_sum: continue
            
            roi_data = analyzed_rdm_sum[roi]
            
            if 'sim_mat' in roi_data:
                w_res, a_res, _ = run_time_resolution_analysis(roi_data['sim_mat'], monkey, rdm_compare_mode)
                
                analysis_queue[setting_str][window_id][monkey][roi] = {
                    'within': w_res, 
                    'across': a_res,
                    'compare_mode': rdm_compare_mode
                }

    for setting_str, windows in analysis_queue.items():
        for window_id, monkey_data_dict in windows.items():
            first_monkey = list(monkey_data_dict.keys())[0]
            first_roi = list(monkey_data_dict[first_monkey].keys())[0]
            compare_mode = monkey_data_dict[first_monkey][first_roi]['compare_mode']
            
            plot_resolution_stability(window_id, setting_str, compare_mode, monkey_data_dict)

if __name__ == "__main__":
    main()