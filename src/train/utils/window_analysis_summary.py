import os
import glob
import pickle
import re
import numpy as np
import matplotlib.pyplot as plt
import logging

logger = logging.getLogger(__name__)

def plot_time_course_significance(stats_dir, monkey_id, rois=('V1', 'V4', 'IT')):
    """
    Plots p-values vs. threshold (holm_alpha) over time windows for PV, Tuning Vector, and RDM.
    Red points   = Statistically significant (p <= holm_alpha)
    Grey points  = Not significant (p > holm_alpha)
    Blue x marks = Threshold p-value (holm_alpha)
    """
    metrics = ['PV', 'Tuning', 'RDM']
    
    # Create subplot grid
    fig, axes = plt.subplots(
        nrows=len(metrics), 
        ncols=len(rois), 
        figsize=(5.0 * len(rois), 3.5 * len(metrics)), 
        sharex=True,
        sharey=True # Share Y-axis since they are all probability space [0, 1]
    )
    axes = np.atleast_2d(axes)

    # Accumulate data including pvals and holm_alphas
    data = {m: {r: {'windows': [], 'pvals': [], 'sigs': [], 'holm_alphas': []} for r in rois} for m in metrics}

    # 1. Read PV and Tuning Vector stats
    pv_tv_files = glob.glob(os.path.join(stats_dir, f"*{monkey_id}*pv-tv_stats.pkl"))
    for f in pv_tv_files:
        match = re.search(r'window(\d+)', os.path.basename(f))
        if not match: continue
        win_id = int(match.group(1))
        
        with open(f, 'rb') as pkl_f:
            stats = pickle.load(pkl_f)
            for res in stats:
                if res.get('monkey') == monkey_id:
                    m = res.get('metric') 
                    r = res.get('roi')
                    if r in rois and m in metrics:
                        data[m][r]['windows'].append(win_id)
                        data[m][r]['pvals'].append(res['pval']) # Grabbing pval instead of stat_val
                        data[m][r]['sigs'].append(res['significant'] == 'HB-significant')
                        data[m][r]['holm_alphas'].append(res['holm_alpha'])

    # 2. Read RDM stats
    rdm_files = glob.glob(os.path.join(stats_dir, "*rdm_stats.pkl"))
    for f in rdm_files:
        match = re.search(r'window(\d+)', os.path.basename(f))
        if not match: continue
        win_id = int(match.group(1))
        
        with open(f, 'rb') as pkl_f:
            stats = pickle.load(pkl_f)
            for res in stats:
                if res.get('monkey') == monkey_id:
                    r = res.get('roi')
                    if r in rois:
                        data['RDM'][r]['windows'].append(win_id)
                        data['RDM'][r]['pvals'].append(res['pval']) # Grabbing pval instead of stat_val
                        data['RDM'][r]['sigs'].append(res['significant'] == 'HB-significant')
                        data['RDM'][r]['holm_alphas'].append(res['holm_alpha'])

    # 3. Plotting the parsed data
    for row, metric in enumerate(metrics):
        for col, roi in enumerate(rois):
            ax = axes[row, col]
            
            win_data = data[metric][roi]['windows']
            if not win_data:
                ax.set_visible(False) 
                continue
                
            # Sort the data sequentially by window ID
            sort_idx = np.argsort(win_data)
            windows = np.array(win_data)[sort_idx]
            pvals = np.array(data[metric][roi]['pvals'])[sort_idx]
            sigs = np.array(data[metric][roi]['sigs'])[sort_idx]
            alphas = np.array(data[metric][roi]['holm_alphas'])[sort_idx]
            
            # Plot the actual p-values
            ax.plot(windows, pvals, color='black', alpha=0.3, zorder=1)
            colors = ['red' if s else 'grey' for s in sigs]
            ax.scatter(windows, pvals, c=colors, s=50, zorder=3, edgecolors='black', linewidth=0.5, label='Actual p-value')
            
            # Plot the threshold alphas on the exact same axis
            ax.plot(windows, alphas, color='blue', linestyle=':', alpha=0.6, zorder=1)
            ax.scatter(windows, alphas, color='blue', marker='x', s=45, zorder=2, label='Threshold p (\u03B1)')
            
            # Set Y-axis limits to valid probability range
            ax.set_ylim(-0.05, 1.05)
            
            # Axis labels and titles formatting
            if row == 0:
                ax.set_title(f"ROI: {roi}", fontsize=13, fontweight='bold')
            if col == 0:
                ax.set_ylabel(f"{metric}\n(p-value)", fontsize=11)
            if row == len(metrics) - 1:
                ax.set_xlabel("Time Window ID", fontsize=11)
                
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_xticks(windows)
            
            # Add a legend only to the top left subplot to keep it clean
            if row == 0 and col == 0:
                ax.legend(loc='upper right', fontsize=8, framealpha=0.9)

            ax.set_ylim(0, 0.1)

    fig.suptitle(f"Time Course Significance (P-Values) - Monkey {monkey_id}", fontsize=15, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    # Save the output
    save_path = os.path.join(stats_dir, f"time_course_pvals_monkey_{monkey_id}.png")
    os.makedirs(stats_dir, exist_ok=True)
    fig.savefig(save_path, dpi=300)
    logger.info(f"Saved time course p-value plot to {save_path}")
    plt.close(fig)

settings = [{'mode':'Spearman', 'subfolder': 'moving_window_n4_per-window-correction', 'split_corr_factor': 1},
            {'mode':'Spearman', 'subfolder': 'moving_window_n4_global-correction', 'split_corr_factor': 4},
            {'mode':'Pearson', 'subfolder': 'moving_window_n4_per-window-correction', 'split_corr_factor': 1},
            {'mode':'Pearson', 'subfolder': 'moving_window_n4_global-correction', 'split_corr_factor': 4}]

for setting in settings:
    stats_directory = f'/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/{setting["mode"]}-based/{setting["subfolder"]}/stats'

    # Call the new plotting function
    plot_time_course_significance(
        stats_dir=stats_directory, 
        monkey_id='F', 
        rois=['V1', 'V4', 'IT']
    )