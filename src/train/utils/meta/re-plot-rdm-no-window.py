import pickle
import matplotlib.pyplot as plt
import numpy as np
import os
from collections import defaultdict

# --- Configuration ---
PKL_PATH = '/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/no-window/rdm/analyzed_rdm_sum_FN.pkl'
SAVE_DIR = '/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/no-window/rdm/combined_plots'
os.makedirs(SAVE_DIR, exist_ok=True)

TARGET_ROIS = ['V1', 'V4', 'IT']
COLORS = {'F': '#1f77b4', 'N': '#ff7f0e'}  # Blue for F, Orange for N

MANUAL_Y_LIMITS = {
    ("euclidean", "Pearson", "Spearman"): (0, 30),
    ("Spearman", "Pearson", "Spearman"): (0.3, 0.8),
    ("euclidean", "euclidean", "Spearman"): (30, 230),
    ("Spearman", "euclidean", "Spearman"): (0.3, 0.8)
}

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

def plot_gapwise_monkeys():
    structured_data = load_and_restructure_data(PKL_PATH)

    if not structured_data:
        print("Error: No data found. Check pickle path.")
        return

    for setting_tuple, rois_data in structured_data.items():
        compare, metric, mode = setting_tuple
        setting_label = f"Build-{metric} | Compare-{compare} | Mode-{mode}"
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
        is_euclidean = compare.lower() == "euclidean"
        
        for ax, roi in zip(axes, TARGET_ROIS):
            monkey_data = rois_data.get(roi, {})
            
            for monkey in ['F', 'N']:
                if monkey not in monkey_data:
                    continue
                
                # Fetch data and p-value for this specific monkey and ROI
                gap_data = monkey_data[monkey].get('gaps', {})
                pval = monkey_data[monkey].get('pval', 1.0)
                
                gaps = sorted(gap_data.keys())
                if not gaps:
                    continue
                    
                means = [gap_data[g]['mean'] for g in gaps]
                lower = [gap_data[g]['ci_lower'] for g in gaps]
                upper = [gap_data[g]['ci_upper'] for g in gaps]
                
                # Format the legend label to include the asterisks
                ast = get_asterisks(pval) or "no significance"
                legend_label = f'Monkey {monkey} : {ast}'
                
                ax.plot(gaps, means, label=legend_label, color=COLORS[monkey], marker='o', markersize=5, linewidth=2.5)
                ax.fill_between(gaps, lower, upper, color=COLORS[monkey], alpha=0.15)
                
            # Format subplot
            ax.set_title(roi, fontweight='bold', fontsize=14)
            ax.set_xlabel('Repetition Gap', fontsize=12)
            ax.grid(True, linestyle='--', alpha=0.5)
            
            if setting_tuple in MANUAL_Y_LIMITS:
                ax.set_ylim(MANUAL_Y_LIMITS[setting_tuple])
            else:
                ax.set_ylim(0, 250) if is_euclidean else ax.set_ylim(-0.1, 0.75)
                
            # Add the legend directly inside each subplot (since asterisks vary by ROI)
            ax.legend(loc='lower left', fontsize=11, framealpha=0.9)
            
        # --- NEW: Dynamic Y-Axis Label ---
        y_label = 'Euclidean Distance' if is_euclidean else f'{compare} Correlation'
        axes[0].set_ylabel(y_label, fontsize=12)
        
        # Global Explainer Ribbon at the bottom
        fig.text(0.5, -0.05, "* p < 0.05   |   ** p < 0.01   |   *** p < 0.001", 
                 ha='center', va='center', fontsize=13, 
                 bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.8))
        
        fig.suptitle(f"Overall RDM Stability Over Elapsed Time (F & N)\n{setting_label}", 
                     fontsize=16, fontweight='bold', y=1.05)
        
        safe_filename = setting_label.replace(' | ', '_').replace('-', '_')
        save_path = os.path.join(SAVE_DIR, f"Combined_Gapwise_Shaded_RDM_{safe_filename}.png")
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        plt.close(fig)
        print(f"Saved: {save_path}")

if __name__ == "__main__":
    plot_gapwise_monkeys()