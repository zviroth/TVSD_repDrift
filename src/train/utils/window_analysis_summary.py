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
    Plots p-values vs. threshold (holm_alpha) over time windows for PV, TV, and RDM.
    Red points   = Statistically significant (p <= holm_alpha)
    Grey points  = Not significant (p > holm_alpha)
    Blue x marks = Threshold p-value (holm_alpha)
    """
    metrics = ['PV', 'TV', 'RDM']
    
    # Create subplot grid (3 rows x 3 columns)
    fig, axes = plt.subplots(
        nrows=len(metrics), 
        ncols=len(rois), 
        figsize=(5.0 * len(rois), 3.5 * len(metrics)), 
        sharex=True,
        sharey=True
    )
    axes = np.atleast_2d(axes)

    # Accumulate data (Added 'stat_vals' to check the raw slope/corr values)
    data = {m: {r: {'windows': [], 'pvals': [], 'sigs': [], 'holm_alphas': [], 'stat_vals': []} for r in rois} for m in metrics}

    # Helper function to parse the files
    # Helper function to parse the files
    def process_files(file_pattern, metric_name):
        files = glob.glob(os.path.join(stats_dir, file_pattern))
        for f in files:
            match = re.search(r'_window(\d+)\.pkl$', os.path.basename(f))
            if not match: continue
            win_id = int(match.group(1))
            
            with open(f, 'rb') as pkl_f:
                stats = pickle.load(pkl_f)
                for res in stats:
                    # Removed the hack! Everything uses the correct keys now.
                    actual_monkey = res.get('monkey')
                    actual_roi = res.get('roi')
                    
                    if actual_monkey == monkey_id and actual_roi in rois:
                        data[metric_name][actual_roi]['windows'].append(win_id)
                        data[metric_name][actual_roi]['pvals'].append(res['pval']) 
                        data[metric_name][actual_roi]['sigs'].append(res['significant'] == 'HB-significant')
                        data[metric_name][actual_roi]['holm_alphas'].append(res['holm_alpha'])
                        data[metric_name][actual_roi]['stat_vals'].append(res.get('stat_val', np.nan))

    # 1. Read the newly split PV and TV stats
    process_files(f"*{monkey_id}*_PV_stats_window*.pkl", 'PV')
    process_files(f"*{monkey_id}*_TV_stats_window*.pkl", 'TV')
    
    # 2. Read RDM stats
    process_files(f"*rdm_stats_window*.pkl", 'RDM')

    print(f"\n{'='*80}\nData Summary for Monkey {monkey_id} | Dir: {os.path.basename(stats_dir)}\n{'='*80}")
    for metric in metrics:
        print(f"\n--- Metric: {metric} ---")
        for roi in rois:
            win_data = data[metric][roi]['windows']
            if not win_data:
                continue
            
            # Sort everything to print sequentially
            sort_idx = np.argsort(win_data)
            windows = np.array(win_data)[sort_idx]
            pvals = np.array(data[metric][roi]['pvals'])[sort_idx]
            alphas = np.array(data[metric][roi]['holm_alphas'])[sort_idx]
            stat_vals = np.array(data[metric][roi]['stat_vals'])[sort_idx]
            sigs = np.array(data[metric][roi]['sigs'])[sort_idx]
            
            print(f"  ROI: {roi}")
            for w, p, a, s, sig in zip(windows, pvals, alphas, stat_vals, sigs):
                sig_str = "*SIGNIFICANT*" if sig else "ns"
                print(f"    Window {w:2d} | stat_val: {s:8.4f} | p-val: {p:8.4g} | threshold: {a:8.4g} | {sig_str}")
    print(f"{'='*80}\n")
    # =====================================================================


    # 3. Plotting the parsed data
    for row, metric in enumerate(metrics):
        for col, roi in enumerate(rois):
            ax = axes[row, col]
            
            win_data = data[metric][roi]['windows']
            if not win_data:
                ax.set_visible(False) 
                continue
                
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
            
            # Set Y-axis limits strictly for p-value zoomed view
            ax.set_ylim(-0.01, 0.1)
            
            if row == 0:
                ax.set_title(f"ROI: {roi}", fontsize=13, fontweight='bold')
            if col == 0:
                ax.set_ylabel(f"{metric}\n(p-value)", fontsize=11)
            if row == len(metrics) - 1:
                ax.set_xlabel("Time Window ID", fontsize=11)
                
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.set_xticks(windows)
            
            if row == 0 and col == 0:
                ax.legend(loc='upper right', fontsize=8, framealpha=0.9)

    fig.suptitle(f"Time Course Significance (P-Values) - Monkey {monkey_id}", fontsize=15, y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    save_path = os.path.join(stats_dir, f"time_course_pvals_monkey_{monkey_id}.png")
    os.makedirs(stats_dir, exist_ok=True)
    fig.savefig(save_path, dpi=300)
    logger.info(f"Saved time course p-value plot to {save_path}")
    plt.close(fig)

if __name__ == "__main__":
    settings = [{'mode':'Spearman'}, {'mode':'Pearson'}]

    for setting in settings:
        # stats_directory = f'/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/{setting["mode"]}-based/stats'
        stats_directory = f'/Users/chanyu/Dropbox/NeuroData2025-2027/BIU/Lab/TVSD_analysis/Data/analysis/{setting["mode"]}-based/stats'

        # Call the plotting function for Monkey F
        plot_time_course_significance(
            stats_dir=stats_directory, 
            monkey_id='F', 
            rois=['V1', 'V4', 'IT']
        )