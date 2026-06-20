# import pickle
# import matplotlib.pyplot as plt
# import numpy as np
# import os

# # --- 1. Import Internal Functions ---
# try:
#     from src.train.utils.Spearman import _pairwise_corr
#     from src.train.utils.permutation import _time_gap_matrix
# except ImportError:
#     try:
#         from Spearman import _pairwise_corr
#         from permutation import _time_gap_matrix
#     except ImportError:
#         raise ImportError("Could not import internal utilities. Check your PYTHONPATH.")

# # --- 2. Configuration ---
# PKL_PATH = "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/sliding_rdm/analyzed_rdm_euclidean_sum_20_10_FN.pkl"
# SAVE_DIR = "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/no-abs-inspect"
# os.makedirs(SAVE_DIR, exist_ok=True)

# TARGET_MONKEYS = ['F', 'N']
# TARGET_ROIS = ['V1', 'V4', 'IT']
# mode = 'signed'  # Options: 'abs' or 'signed'

# # Target settings
# TARGET_METRIC = 'euclidean'
# TARGET_COMPARE = 'euclidean'

# def plot_dual_gapwise_spearman_heatmap(data, TARGET_WINDOW=10):
#     print(f"Generating plot for Window {TARGET_WINDOW}...")

#     # Set up the figure for a 2x3 grid (Rows: Monkeys, Cols: ROIs)
#     fig, axes = plt.subplots(2, 3, figsize=(20, 12), sharex=True, sharey=True)
#     max_abs_rho = 0.7  

#     im = None 

#     for row_idx, monkey in enumerate(TARGET_MONKEYS):
#         for col_idx, roi in enumerate(TARGET_ROIS):
#             ax = axes[row_idx, col_idx]

#             # 1. Find the target data for this monkey and ROI
#             target_rdms = None
#             for item in data:
#                 if item.get('monkey') != monkey or item.get('window_id') != TARGET_WINDOW:
#                     continue
                    
#                 setting = item.get('setting', {})
#                 if setting.get('rdm_metric') == TARGET_METRIC and setting.get('rdm_compare_mode') == TARGET_COMPARE:
#                     analyzed_sum = item.get('analyzed_rdm_sum', {})
#                     if roi in analyzed_sum:
#                         target_rdms = analyzed_sum[roi].get('rdms', [])
#                     break

#             if not target_rdms:
#                 ax.set_visible(False)
#                 continue

#             # 2. Stack RDMs
#             stacked_rdms = np.array(target_rdms)
#             n_reps, n_images, _ = stacked_rdms.shape
            
#             # 3. Calculate Elapsed Time Gaps
#             gap_mat = _time_gap_matrix(n_reps)
#             iu_reps = np.triu_indices(n_reps, k=1)
#             rep_A, rep_B = iu_reps[0], iu_reps[1]
#             gaps = gap_mat[iu_reps]
            
#             # Calculate RDM differences
#             if mode == 'abs':
#                 delta_rdms = np.abs(stacked_rdms[rep_B] - stacked_rdms[rep_A])
#             elif mode == 'signed':
#                 delta_rdms = stacked_rdms[rep_B] - stacked_rdms[rep_A]
            
#             # 4. Calculate Correlation
#             spearman_matrix = np.full((n_images, n_images), np.nan)
#             iu_imgs = np.triu_indices(n_images, k=1)
            
#             for i, j in zip(iu_imgs[0], iu_imgs[1]):
#                 delta_trajectory = delta_rdms[:, i, j]
#                 rho = _pairwise_corr(gaps, delta_trajectory, mode='spearman')
#                 spearman_matrix[i, j] = rho
#                 spearman_matrix[j, i] = rho

#             # 5. Plotting on the specific axis
#             im = ax.imshow(spearman_matrix, cmap='coolwarm', vmin=-max_abs_rho, vmax=max_abs_rho, origin='upper')
            
#             # Axis formatting
#             ax.set_title(f"Monkey {monkey} | {roi}", fontsize=14, fontweight='bold')
#             if row_idx == 1:
#                 ax.set_xlabel('Image ID (0-99)', fontsize=12)
#             if col_idx == 0:
#                 ax.set_ylabel('Image ID (0-99)', fontsize=12)

#     # 6. Add a single shared colorbar to the right of the grid
#     if im is not None:
#         cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.04)
#         cbar.set_label('Spearman Correlation (Δ Distance vs. Gap Size)', rotation=270, labelpad=20)

#     # Global Formatting
#     fig.suptitle(f"Elapsed-Time Drift Heatmap | Window {TARGET_WINDOW}\nBlue = Distance gets smaller (Collapsing), Red = Distance gets larger (Expanding)", 
#                  fontsize=18, fontweight='bold', y=0.98)
    
#     # Save the figure
#     save_path = os.path.join(SAVE_DIR, f"drift_window_{TARGET_WINDOW}_All_ROIs.png")
#     plt.savefig(save_path, bbox_inches='tight')
#     plt.close(fig)

# if __name__ == "__main__":
#     print(f"Loading data once from {PKL_PATH}...")
#     with open(PKL_PATH, 'rb') as f:
#         loaded_data = pickle.load(f)

#     # Loop through all 18 windows and pass the pre-loaded data
#     for window in range(0, 18):
#         plot_dual_gapwise_spearman_heatmap(data=loaded_data, TARGET_WINDOW=window)
        
#     print(f"All figures saved to {SAVE_DIR}")



import pickle
import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib.lines import Line2D
from collections import defaultdict

# --- Configuration ---
PKL_PATH = "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/sliding_rdm/analyzed_rdm_sum_20_10_FN.pkl"
SAVE_DIR = "/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/sliding_rdm/subtraction_plots"

TARGET_ROIS = ['V1', 'V4', 'IT']
COLORS = {'F': '#1f77b4', 'N': '#ff7f0e'}  # Blue for F, Orange for N

# Options: 'signed' (Rep_B - Rep_A) or 'abs' (|Rep_B - Rep_A|)
MODE = 'signed' 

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
        window_id = item.get('window_id')
        setting = item.get('setting', {})
        
        # We only care about how the RDM was built for pure subtraction
        rdm_metric = setting.get('rdm_metric', 'Unknown')
        
        analyzed_sum = item.get('analyzed_rdm_sum', {})
        for roi in TARGET_ROIS:
            if roi in analyzed_sum:
                rdms = analyzed_sum[roi].get('rdms', [])
                if rdms:
                    # Only save it if we don't already have it (prevents duplicates from compare_mode)
                    if monkey not in structured_data[rdm_metric][window_id][roi]:
                        structured_data[rdm_metric][window_id][roi][monkey] = np.array(rdms)
                        
    return structured_data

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
            mean_by_gap = []
            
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
                    
                    # 2. Extract the upper triangle and take the mean delta
                    mean_delta = np.nanmean(_upper_triangle_excluding_diag(delta_rdm))
                    gap_vals.append(mean_delta)
                
                gap_vals = np.array(gap_vals)
                mean_by_gap.append(np.nanmean(gap_vals))
                
                # 3. Scatter plot the pure subtraction points (with horizontal jitter)
                x_jitter = np.random.normal(g, 0.05, size=len(gap_vals))
                ax.scatter(x_jitter, gap_vals, alpha=0.15, color=COLORS[monkey], s=20, edgecolors='none')
            
            # 4. Plot the solid mean line
            ax.plot(gaps, mean_by_gap, marker='o', color=COLORS[monkey], linewidth=2.5, label=f"Monkey {monkey}")

        # Formatting
        ax.set_title(roi, fontweight='bold', fontsize=14)
        ax.set_xlabel('Repetition Gap', fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.5)
        
        # If signed, add a thick line at 0 (No Drift)
        if mode == 'signed':
            ax.axhline(0, color='black', linestyle='-', linewidth=1.5, alpha=0.6)
            
    # Custom Legend to avoid showing the scattered dots
    custom_lines = [Line2D([0], [0], color=COLORS['F'], lw=2.5, marker='o'),
                    Line2D([0], [0], color=COLORS['N'], lw=2.5, marker='o')]
    axes[0].legend(custom_lines, ['Monkey F', 'Monkey N'], loc='best', fontsize=11)
    
    # Y-Axis Labeling
    y_label = 'Mean Absolute Δ Distance' if mode == 'abs' else 'Mean Signed Δ Distance (Rep B - Rep A)'
    axes[0].set_ylabel(y_label, fontsize=12)
    
    # Force strict Y-axis limits
    if rdm_metric.lower() == 'euclidean':
        axes[0].set_ylim(-5, 3)
    else:
        axes[0].set_ylim(-0.05, 0.01)

    # Global Title
    fig.suptitle(f"Elapsed-Time Subtraction Drift | Window {window_id}\n(Mode: {mode.capitalize()} Difference | RDM Metric: {rdm_metric})", 
                 fontsize=16, fontweight='bold', y=1.05)
    
    # Create the metric-specific subfolder
    metric_save_dir = os.path.join(SAVE_DIR, rdm_metric)
    os.makedirs(metric_save_dir, exist_ok=True)
    
    # Save into the subfolder
    save_path = os.path.join(metric_save_dir, f"subtraction_drift_window_{window_id}_{mode}.png")
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f"Saved: {save_path}")

if __name__ == "__main__":
    structured_data = load_and_group_data(PKL_PATH)

    # Loop through all metrics (e.g., 'euclidean', 'Pearson') and windows
    for rdm_metric, windows_data in structured_data.items():
        print(f"\nProcessing RDM Metric: {rdm_metric}")
        
        for window_id, metric_data in windows_data.items():
            plot_subtraction_window(metric_data, rdm_metric, window_id, mode=MODE)
            
    print(f"\nAll figures saved to metric-specific subfolders in {SAVE_DIR}")