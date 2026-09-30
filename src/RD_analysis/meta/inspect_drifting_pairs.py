import pickle
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
from matplotlib.lines import Line2D
from collections import defaultdict

# Bootstrap: this file lives 1 level under RD_analysis/ (meta/), so add
# RD_analysis/ to sys.path to import the plain, top-level path_config.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import path_config

# --- 1. Import Internal Functions (Required for Heatmap) ---
try:
    from MUA_analysis.src.RD_analysis.pairwise_corr import _pairwise_corr
    from MUA_analysis.src.RD_analysis.permutation import _time_gap_matrix
except ImportError:
    try:
        from MUA_analysis.src.RD_analysis.pairwise_corr import _pairwise_corr
        from MUA_analysis.src.RD_analysis.permutation import _time_gap_matrix
    except ImportError:
        print("Warning: Could not import internal utilities. Heatmap function will fail if run.")

# --- 2. Configuration ---
# Toggle between 'no-window' and 'sliding'
DATA_MODE = 'sliding-window'

if DATA_MODE == 'no-window':
    PKL_PATH = f"{path_config.DATA_ROOT}/analysis/no-window/rdm/analyzed_rdm_sum_FN.pkl"
    SAVE_DIR = f"{path_config.DATA_ROOT}/analysis/no-window/rdm/subtraction_plots"
else:
    PKL_PATH = f"{path_config.DATA_ROOT}/analysis/sliding_rdm/analyzed_rdm_sum_30_10_FN.pkl"
    SAVE_DIR = f"{path_config.DATA_ROOT}/analysis/sliding_rdm/subtraction_plots"

TARGET_ROIS = ['V1', 'V4', 'IT']
COLORS = {'F': '#1f77b4', 'N': '#ff7f0e'}  

# 'signed' (Rep_B - Rep_A) or 'abs' (|Rep_B - Rep_A|)
MODE = 'signed' 

# Toggles for which plots to generate
RUN_LINE_PLOT = True   # Generates the Mean +/- 5-95% Shading across gaps
RUN_HEATMAP = False    # Generates the 100x100 Image-by-Image Spearman Heatmap

def _upper_triangle_excluding_diag(mat):
    """Extracts all pairwise values from a 2D matrix, excluding the diagonal."""
    iu = np.triu_indices(mat.shape[0], k=1)
    return mat[iu]

def load_and_group_data(pkl_path):
    print(f"Loading data from {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        raw_data = pickle.load(f)
        
    # Structure: [rdm_metric][window_id][roi][monkey] = rdms_array
    structured_data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    
    for item in raw_data:
        monkey = item.get('monkey')
        window_id = item.get('window_id', 0)
        setting = item.get('setting', {})
        
        rdm_metric = setting.get('rdm_metric', 'Unknown')
        
        analyzed_sum = item.get('analyzed_rdm_sum', {})
        for roi in TARGET_ROIS:
            if roi in analyzed_sum:
                rdms = analyzed_sum[roi].get('rdms', [])
                if rdms:
                    if monkey not in structured_data[rdm_metric][window_id][roi]:
                        structured_data[rdm_metric][window_id][roi][monkey] = np.array(rdms)
                        
    return structured_data

# --- Plot 1: Line Plot with 5-95% Shading ---
def plot_subtraction_window(metric_data, rdm_metric, window_id, mode='signed'):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

    for ax, roi in zip(axes, TARGET_ROIS):
        roi_data = metric_data.get(roi, {})
        
        for monkey in ['F', 'N']:
            rdms = roi_data.get(monkey)
            if rdms is None:
                continue
            
            n_reps = rdms.shape[0]
            gaps = list(range(1, n_reps))
            mean_by_gap, lower_by_gap, upper_by_gap = [], [], []
            
            # Loop through every time gap
            for g in gaps:
                gap_vals = []
                
                # Loop through every valid pair of repetitions separated by gap 'g'
                for i in range(n_reps - g):
                    j = i + g
                    
                    # 1. Pure Subtraction: RDM at Rep B minus RDM at Rep A
                    delta_rdm = rdms[j] - rdms[i]
                    if mode == 'abs':
                        delta_rdm = np.abs(delta_rdm)
                    
                    # 2. Extract the upper triangle and take the mean delta for this specific pair
                    mean_delta = np.nanmean(_upper_triangle_excluding_diag(delta_rdm))
                    gap_vals.append(mean_delta)
                
                gap_vals = np.array(gap_vals)
                gap_vals = gap_vals[np.isfinite(gap_vals)]
                
                # 3. Calculate mean and 5th-95th percentiles
                if len(gap_vals) > 0:
                    mean_by_gap.append(np.mean(gap_vals))
                    lower_by_gap.append(np.percentile(gap_vals, 5))
                    upper_by_gap.append(np.percentile(gap_vals, 95))
                else:
                    mean_by_gap.append(np.nan)
                    lower_by_gap.append(np.nan)
                    upper_by_gap.append(np.nan)
            
            # 4. Plot the solid mean line and the shaded percentiles
            ax.plot(gaps, mean_by_gap, marker='o', color=COLORS[monkey], linewidth=2.5, markersize=5, label=f"Monkey {monkey}")
            ax.fill_between(gaps, lower_by_gap, upper_by_gap, color=COLORS[monkey], alpha=0.15)

        # Formatting
        ax.set_title(roi, fontweight='bold', fontsize=14)
        ax.set_xlabel('Repetition Gap', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.5)

        if rdm_metric.lower() == 'pearson':
            ax.set_ylim(-0.0007, 0.0007)   # Adjust these numbers for Euclidean!
        
        # If signed, add a thick line at 0 (No Drift)
        if mode == 'signed':
            ax.axhline(0, color='black', linestyle='-', linewidth=1.5, alpha=0.6, zorder=1)
            
    # Custom Legend
    custom_lines = [Line2D([0], [0], color=COLORS['F'], lw=2.5, marker='o'),
                    Line2D([0], [0], color=COLORS['N'], lw=2.5, marker='o')]
    
    fig.legend(custom_lines, ['Monkey F', 'Monkey N'], loc='center', 
               bbox_to_anchor=(0.5, -0.05), ncol=2, fontsize=13, 
               frameon=True, edgecolor="gray", borderpad=0.5)
    
    # Y-Axis Labeling
    y_label = 'Mean Absolute Δ Distance' if mode == 'abs' else f'Δ Distance (RDM_Future - RDM_Past)'
    axes[0].set_ylabel(y_label, fontsize=12)
    
    # Global Title
    fig.suptitle(f"Elapsed-Time Subtraction Drift | Window {window_id}\n(Mode: {mode.capitalize()} Difference | RDM Metric: {rdm_metric})", 
                 fontsize=16, fontweight='bold', y=1.05)
    
    # Close up the gaps between V1, V4, and IT
    plt.subplots_adjust(wspace=0.05)
    
    # Save into the subfolder
    metric_save_dir = os.path.join(SAVE_DIR, rdm_metric)
    os.makedirs(metric_save_dir, exist_ok=True)
    
    save_path = os.path.join(metric_save_dir, f"subtraction_trend_window_{window_id}_{mode}.png")
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f"Saved: {save_path}")

# --- Plot 2: Image-by-Image Spearman Heatmap ---
def plot_dual_gapwise_spearman_heatmap(metric_data, rdm_metric, window_id, mode='signed'):
    fig, axes = plt.subplots(2, 3, figsize=(20, 12), sharex=True, sharey=True)
    max_abs_rho = 0.7  
    im = None 

    for row_idx, monkey in enumerate(['F', 'N']):
        for col_idx, roi in enumerate(TARGET_ROIS):
            ax = axes[row_idx, col_idx]

            rdms = metric_data.get(roi, {}).get(monkey)
            if rdms is None:
                ax.set_visible(False)
                continue

            n_reps, n_images, _ = rdms.shape
            
            # Calculate Elapsed Time Gaps
            gap_mat = _time_gap_matrix(n_reps)
            iu_reps = np.triu_indices(n_reps, k=1)
            rep_A, rep_B = iu_reps[0], iu_reps[1]
            gaps = gap_mat[iu_reps]
            
            # Calculate RDM differences
            if mode == 'abs':
                delta_rdms = np.abs(rdms[rep_B] - rdms[rep_A])
            elif mode == 'signed':
                delta_rdms = rdms[rep_B] - rdms[rep_A]
            
            # Calculate Correlation per image pair
            spearman_matrix = np.full((n_images, n_images), np.nan)
            iu_imgs = np.triu_indices(n_images, k=1)
            
            for i, j in zip(iu_imgs[0], iu_imgs[1]):
                delta_trajectory = delta_rdms[:, i, j]
                rho = _pairwise_corr(gaps, delta_trajectory, mode='spearman')
                spearman_matrix[i, j] = rho
                spearman_matrix[j, i] = rho

            # Plotting Heatmap
            im = ax.imshow(spearman_matrix, cmap='coolwarm', vmin=-max_abs_rho, vmax=max_abs_rho, origin='upper')
            
            ax.set_title(f"Monkey {monkey} | {roi}", fontsize=14, fontweight='bold')
            if row_idx == 1:
                ax.set_xlabel('Image ID (0-99)', fontsize=12)
            if col_idx == 0:
                ax.set_ylabel('Image ID (0-99)', fontsize=12)

    if im is not None:
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.04)
        cbar.set_label('Spearman Correlation (Δ Distance vs. Gap Size)', rotation=270, labelpad=20)

    fig.suptitle(f"Elapsed-Time Drift Heatmap | Window {window_id} ({rdm_metric})\nBlue = Distance getting smaller (Collapsing), Red = Distance getting larger (Expanding)", 
                 fontsize=18, fontweight='bold', y=0.98)
    
    metric_save_dir = os.path.join(SAVE_DIR, "Heatmaps", rdm_metric)
    os.makedirs(metric_save_dir, exist_ok=True)
    
    save_path = os.path.join(metric_save_dir, f"drift_heatmap_window_{window_id}_{mode}.png")
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f"Saved: {save_path}")

# --- Main Execution ---
if __name__ == "__main__":
    structured_data = load_and_group_data(PKL_PATH)

    for rdm_metric, windows_data in structured_data.items():
        print(f"\nProcessing RDM Metric: {rdm_metric}")
        
        for window_id, metric_data in windows_data.items():
            
            if RUN_LINE_PLOT:
                plot_subtraction_window(metric_data, rdm_metric, window_id, mode=MODE)
                
            if RUN_HEATMAP:
                plot_dual_gapwise_spearman_heatmap(metric_data, rdm_metric, window_id, mode=MODE)
                
    print(f"\nAll operations finished. Outputs saved to {SAVE_DIR}")