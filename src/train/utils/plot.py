import os
import numpy as np
import matplotlib.pyplot as plt
import logging
import pickle
try:
    from src.train.utils.Spearman import (
        compute_gapwise_correlation_from_repetitions, spearman_trend_test
    )
except ImportError:
    try:
        from .Spearman import compute_gapwise_correlation_from_repetitions, spearman_trend_test
    except ImportError:
        from Spearman import compute_gapwise_correlation_from_repetitions, spearman_trend_test

try:
    from MUA_analysis.src.train.utils.multiple_testing import holm_bonferroni_correction
except ImportError:
    try:
        from .multiple_testing import holm_bonferroni_correction
    except ImportError:
        from MUA_analysis.src.train.utils.multiple_testing import holm_bonferroni_correction

try:
    from src.train.utils.permutation import compute_and_perm_test_vecs
except ImportError:
    try:
        from .permutation import compute_and_perm_test_vecs
    except ImportError:
        from permutation import compute_and_perm_test_vecs

from src.train.utils.rdm import (
    compute_and_compare_rdm,
    permutation_test_on_rdm,
)

logger = logging.getLogger(__name__)


def RDM_analysis(
    monkey_to_roi_data_masked,
    save_path,
    rois=("V1", "V4", "IT"),
    monkey_order=("F", "N"),
    mode="slope",
    n_permutations=1000,
    rdm_metric="Pearson",
    rdm_compare_mode="Spearman",
):
    fig, axes = plt.subplots(
        nrows=len(monkey_order),
        ncols=len(rois),
        figsize=(4.8 * len(rois), 3.8 * len(monkey_order)),
        sharex=True,
        sharey=True,
    )
    axes = np.atleast_2d(axes)

    trend_tests = []
    analyzed_rdm_sum = {}

    for m_idx, monkey in enumerate(monkey_order):
        roi_to_data = monkey_to_roi_data_masked.get(monkey, {})
        for r_idx, roi in enumerate(rois):
            ax = axes[m_idx, r_idx]
            if roi not in roi_to_data:
                ax.set_visible(False)
                continue

            roi_data_masked = roi_to_data[roi] #get ROI data: should be (n_images, n_reps, n_neurons)?
            n_images, n_reps, n_neurons = roi_data_masked.shape
            
            
            gaps, rdm_vals_by_gap, rdm_mean_by_gap, sim_mat, rdms = compute_and_compare_rdm(
                roi_data_masked, 
                rdm_metric=rdm_metric,
                rdm_compare_mode=rdm_compare_mode 
            )
            analyzed_rdm_sum[roi] = {'gaps': gaps, 'rdm_vals_by_gap': rdm_vals_by_gap, 'rdm_mean_by_gap': rdm_mean_by_gap, 'sim_mat': sim_mat, 'rdms': rdms}


            # Exclude gap=0 and convert mean similarity to dissimilarity for plotting
            gaps = gaps[1:]
            rdm_mean_by_gap = np.array(rdm_mean_by_gap[1:])
            stat_mode = str(mode).strip()
            
            # Pass the sim_mat directly into the permutation test!
            rdm_stat, rdm_p, perm_stats = permutation_test_on_rdm(
                roi_data_masked,
                n_permutations=n_permutations,
                rdm_metric=rdm_metric,
                rdm_compare_mode=rdm_compare_mode,
                stat_mode=stat_mode,
                sim_mat=sim_mat,
            )
            
            stat_label = f"Perm {stat_mode}={rdm_stat:.3f}, p={rdm_p:.3g}"
            trend_tests.append((monkey, roi, rdm_stat, rdm_p, perm_stats))

            for g in gaps:
                arr = np.asarray(rdm_vals_by_gap[g], dtype=float)
                arr = arr[np.isfinite(arr)]
                if arr.size == 0:
                    continue
                xj = np.random.normal(g, 0.02, size=arr.size)
                ax.scatter(xj, arr, alpha=0.2, color="gray", s=20)

            ax.plot(
                gaps,
                rdm_mean_by_gap,
                "o-",
                color="tab:purple",
                linewidth=2.2,
                markersize=6,
                label="Mean RDM corr",
            )
            ax.set_title(f"Monkey {monkey} | {roi} (imgs={n_images}, reps={n_reps}, neurons={n_neurons})")
            ax.grid(alpha=0.2)
            if m_idx == len(monkey_order) - 1:
                ax.set_xlabel("Repetition Gap")
            if r_idx == 0:
                ax.set_ylabel(f"{rdm_compare_mode} (RDM upper-triangle)")
            ax.text(
                0.98,
                0.05,
                stat_label,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3),
            )
            if rdm_compare_mode.lower() == "euclidean":
                ax.set_ylim(0.0, 250)
            else:
                ax.set_ylim(0.0, 0.7)
            
    axes[0, 0].legend(frameon=False, fontsize=9)

    fig.suptitle(
        f"RDM permutation stability test: {rdm_metric}-defined RDMs, compared with {rdm_compare_mode}, perm={stat_mode}",
        fontsize=13,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved RDM elapsed-time subplot figure: {save_path}")

    return trend_tests, analyzed_rdm_sum

def correct_and_plot_rdm_analysis(
        trend_tests_list, 
        save_path, 
        mode="slope", 
        monkey_order=("F", "N"), 
        rois=("V1", "V4", "IT"), 
        rdm_compare_mode="Spearman",
        multi_p_correction=True,
        original_p_threshold=0.05,
        norm_mode=None):

    stat_mode = str(mode).strip()

    # 1. Collect all p-values
    pvals_all = []
    for trend_tests in trend_tests_list:
        pvals_all.extend([t[3] for t in trend_tests]) 
    
    print(f"[RDM][correction={multi_p_correction}] multi statistical test correction - trend_tests: ", len(trend_tests_list), len(pvals_all))
    alpha_dict = {}
    flat_idx = 0
    
    if multi_p_correction: #[Optional]: if correction necessary
        reject, alpha_rank, _ = holm_bonferroni_correction(
            pvals_all,
            alpha=original_p_threshold,
            n_tests=len(pvals_all),
        )

        for window_id, trend_tests in enumerate(trend_tests_list):
            for monkey, roi, stat_val, pval, _ in trend_tests:
                alpha_dict[(window_id, monkey, roi)] = (alpha_rank[flat_idx], reject[flat_idx])
                flat_idx += 1
    else: #if no correction, just assign the original p value and significance based on 0.05 threshold
        for window_id, trend_tests in enumerate(trend_tests_list):
            for monkey, roi, stat_val, pval, _ in trend_tests:
                is_reject = pval < original_p_threshold
                alpha_dict[(window_id, monkey, roi)] = (original_p_threshold, is_reject)


    for window_id, trend_tests in enumerate(trend_tests_list):
        stats_results = []
        for monkey, roi, stat_val, pval, _ in trend_tests:
            # Safely fetch the exact mapped alpha and significance
            alpha, is_reject = alpha_dict[(window_id, monkey, roi)]
            if multi_p_correction:
                sig = "HB-significant" if is_reject else "HB-ns"
            else:
                sig = "significant" if is_reject else "ns"

            logger.info(
                f"[RDM PermTest][{monkey}][{roi}, win={window_id}, norm={norm_mode}] {stat_mode}={stat_val:.4f}, "
                f"p={pval:.4g},alpha={alpha:.4g}, {sig}"
            )
            stats_results.append({
                'monkey': monkey, 'stat_mode': stat_mode, 'roi': roi, 
                'stat_val': stat_val, 'pval': pval, 
                'alpha':alpha, 'significant': sig
            })

        stats_dir = os.path.join(os.path.dirname(save_path), "stats")
        os.makedirs(stats_dir, exist_ok=True)
        stats_pkl_path = os.path.join(stats_dir, os.path.basename(save_path).replace('.png', f'_rdm_stats_window{window_id}.pkl'))
        with open(stats_pkl_path, 'wb') as f:
            pickle.dump(stats_results, f)

        # --- PLOT PART ---
        fig_dist, axes_dist = plt.subplots(
            nrows=len(monkey_order), ncols=len(rois),
            figsize=(4.8 * len(rois), 3.8 * len(monkey_order)),
            sharex=True, sharey=True,
        )
        axes_dist = np.atleast_2d(axes_dist)
        trend_map = {(m, r): (s, p, perms) for m, r, s, p, perms in trend_tests}
        
        for m_idx, monkey in enumerate(monkey_order):
            for r_idx, roi in enumerate(rois):
                axd = axes_dist[m_idx, r_idx]
                key = (monkey, roi)
                if key not in trend_map:
                    axd.set_visible(False)
                    continue
                    
                stat_val, _pval, perm_slopes = trend_map[key]
                if perm_slopes is None or len(perm_slopes) == 0:
                    axd.set_visible(False)
                    continue
                    
                # Safely fetch the exact mapped alpha for the plot!
                alpha, _ = alpha_dict[(window_id, monkey, roi)]
                
                axd.hist(perm_slopes, bins=30, alpha=0.6, color="black", edgecolor="black", linewidth=0.5)
                label_stat = "slope" if stat_mode.lower() == "slope" else "corr"
                axd.axvline(stat_val, color="tab:orange", linewidth=3, label=f"Observed {label_stat}={stat_val:.5f}")
                
                if np.isfinite(alpha):
                    # --- CRITICAL FIX 2: Dynamic Left/Right tail quantile ---
                    if rdm_compare_mode.lower() == "euclidean":
                        threshold_val = np.quantile(perm_slopes, 1.0 - alpha)
                        tail_label = "right-tail"
                    else:
                        threshold_val = np.quantile(perm_slopes, alpha)
                        tail_label = "left-tail"
                        
                    axd.axvline(
                        threshold_val, color="red", linestyle="--", linewidth=2,
                        label=f"[correction={multi_p_correction}]{tail_label} α={alpha:.4f} ({label_stat}={threshold_val:.5f})",
                    )
                
                axd.set_title(f"Monkey {monkey} | {roi}", fontsize=10)
                if m_idx == len(monkey_order) - 1:
                    axd.set_xlabel("Slope" if stat_mode.lower() == "slope" else "Correlation")
                if r_idx == 0:
                    axd.set_ylabel("Count")
                axd.grid(alpha=0.2)
                axd.legend(frameon=False, fontsize=8)

        fig_dist.suptitle(f"RDM permutation null distributions ({stat_mode})", fontsize=13)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        
        # Cleaned up the file naming slightly here too
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig_dist.savefig(save_path, dpi=300)
        plt.close(fig_dist)


def _compute_correlation_stats(roi_data_masked):
    n_images, n_reps, _ = roi_data_masked.shape  # (images, reps, electrodes)
    correlations_by_gap = {gap: [] for gap in range(n_reps)}

    for img_idx in range(n_images):
        rep_vectors = roi_data_masked[img_idx]  # (n_reps, n_electrodes)
        corr_matrix = np.corrcoef(rep_vectors)  # (n_reps, n_reps)
        for gap in range(n_reps):
            gap_corrs = np.diag(corr_matrix, k=gap)
            correlations_by_gap[gap].extend(gap_corrs)

    gaps = list(range(1, n_reps))
    mean_corr_by_gap = [np.nanmean(correlations_by_gap[gap]) for gap in gaps]
    return gaps, correlations_by_gap, mean_corr_by_gap


def _plot_correlation_analysis(roi_data_masked, title_suffix, save_path):
    n_images, _, _ = roi_data_masked.shape
    gaps, correlations_by_gap, mean_corr_by_gap = _compute_correlation_stats(roi_data_masked)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for gap in gaps:
        x_jitter = np.random.normal(gap, 0.02, size=len(correlations_by_gap[gap]))
        ax.scatter(x_jitter, correlations_by_gap[gap], alpha=0.1, color='gray', s=20)
    
    ax.errorbar(gaps, mean_corr_by_gap, fmt='o-', color='blue', label='Mean correlation', capsize=5, markersize=8)
    ax.set_xlabel('Repetition Gap')
    ax.set_ylabel('Correlation Value')
    ax.set_title(f'Population Vector Correlations - {title_suffix} (n_images={n_images})')
    ax.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    logger.info(f"Plotted correlation analysis for {title_suffix}")


def PV_tuning_vec_analysis(
    monkey_ID,
    roi_to_data_masked,
    manual_category,
    save_path,
    mode=None,
    vec_metric="Pearson",
    exclude=None,
    n_permutations=1000
):
    if exclude is None:
        exclude = []
    exclude_set = {str(x).strip().lower() for x in exclude}
    keep_indices = [i for i, c in enumerate(manual_category) if str(c).strip().lower() not in exclude_set]
    if len(keep_indices) == 0:
        logger.warning(f"No images left after exclude={exclude} for monkey {monkey_ID}.")
        return

    rois = list(roi_to_data_masked.keys())
    fig, axes = plt.subplots(
        nrows=2,
        ncols=len(rois),
        figsize=(max(12, 4.4 * len(rois)), 8.0),
        sharex="col",
    )
    if len(rois) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    trend_tests_pv = []
    trend_tests_tv = []

    analyzed_vec_sum = {}
    for r_idx, roi in enumerate(rois):
        ax_top = axes[0, r_idx]
        ax_tuning = axes[1, r_idx]
        roi_data_masked = roi_to_data_masked[roi][keep_indices, :]
        n_images, n_reps, n_neurons = roi_data_masked.shape

        gaps, pv_vals_by_gap, tuning_vals_by_gap, pv_mean_by_gap, tuning_mean_by_gap, pv_mat, tuning_mat = (
            compute_gapwise_correlation_from_repetitions(roi_data_masked, mode=vec_metric)
        )
        
        analyzed_vec_sum[roi] = {
            'gaps': gaps,
            'pv_vals_by_gap': pv_vals_by_gap,
            'tuning_vals_by_gap': tuning_vals_by_gap,
            'pv_mean_by_gap': pv_mean_by_gap,
            'tuning_mean_by_gap': tuning_mean_by_gap,
            'pv_mat': pv_mat,
            'tuning_mat': tuning_mat,
            'meta': {'model': mode, 'vec_metric': vec_metric}
        }

        stat_mode = str(mode).strip()
        pv_stat, pv_p, pv_perm, tuning_stat, tuning_p, tuning_perm, pv_null_lines, tuning_null_lines = compute_and_perm_test_vecs(
            roi_data_masked, 
            corr_mode="Pearson", 
            n_permutations=n_permutations,
            stat_mode=stat_mode, 
            return_null_lines=True
        )
        
        trend_tests_pv.append((roi, "PV", pv_stat, pv_p, pv_perm))
        trend_tests_tv.append((roi, "Tuning", tuning_stat, tuning_p, tuning_perm))
        stat_label_pv = f"Perm {stat_mode}={pv_stat:.3f}, p={pv_p:.3g}"
        stat_label_tuning = f"Perm {stat_mode}={tuning_stat:.3f}, p={tuning_p:.3g}"

        # for plot remove gap 0
        gaps = gaps[1:]
        pv_mean_by_gap = pv_mean_by_gap[1:]
        tuning_mean_by_gap = tuning_mean_by_gap[1:]

        n_lines_to_plot = min(100, len(pv_null_lines))
        for idx in range(n_lines_to_plot):
            lbl_pv = "Null trend samples" if idx == 0 else None
            lbl_tv = "Null trend samples" if idx == 0 else None
            ax_top.plot(gaps, pv_null_lines[idx], color="red", alpha=0.08, linewidth=1, zorder=1, label=lbl_pv)
            ax_tuning.plot(gaps, tuning_null_lines[idx], color="red", alpha=0.08, linewidth=1, zorder=1, label=lbl_tv)

        # Plot raw scatter dots
        for g_idx, g in enumerate(gaps):
            pv_arr = np.asarray(pv_vals_by_gap[g], dtype=float)
            tu_arr = np.asarray(tuning_vals_by_gap[g], dtype=float)

            xj_pv = np.random.normal(g, 0.02, size=len(pv_arr))
            xj_tu_only = np.random.normal(g, 0.02, size=len(tu_arr))
            ax_top.scatter(xj_pv, pv_arr, alpha=0.18, color="tab:blue", s=20, zorder=2)
            ax_tuning.scatter(xj_tu_only, tu_arr, alpha=0.22, color="gray", s=22, zorder=2)

        # Plot the bold observed mean lines on top (zorder=3)
        ax_top.plot(gaps, pv_mean_by_gap, "o-", color="blue", linewidth=2.5, markersize=6, label="Observed PV mean", zorder=3)
        ax_top.set_title(f"{roi} PV | imgs={n_images}, reps={n_reps}, neurons={n_neurons}")
        if r_idx == 0:
            ax_top.set_ylabel("PV Correlation")
        ax_top.set_ylim(0.0, 0.4)
        ax_top.grid(alpha=0.2)
        ax_top.text(0.98, 0.05, stat_label_pv, transform=ax_top.transAxes, ha='right', va='bottom',
                    fontsize=8, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        ax_top.legend(frameon=True, framealpha=0.8, fontsize=9, loc="upper right")

        # Plot the bold observed tuning mean lines on top (zorder=3)
        ax_tuning.plot(gaps, tuning_mean_by_gap, "o-", color="darkorange", linewidth=2.5, markersize=6, label="Observed Tuning mean", zorder=3)
        ax_tuning.set_title(f"{roi} Tuning | imgs={n_images}, reps={n_reps}, neurons={n_neurons}")
        ax_tuning.set_xlabel("Repetition Gap")
        if r_idx == 0:
            ax_tuning.set_ylabel("Tuning Correlation")
        ax_tuning.set_ylim(-0.1, 0.1)
        ax_tuning.grid(alpha=0.2)
        ax_tuning.text(0.98, 0.05, stat_label_tuning, transform=ax_tuning.transAxes, ha='right', va='bottom',
                       fontsize=8, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        ax_tuning.legend(frameon=True, framealpha=0.8, fontsize=9, loc="upper right")

    fig.suptitle(
            f"{mode} stability test - PV vs Tuning over elapsed time - Monkey {monkey_ID} "
            f"(exclude={sorted(exclude_set)})",
            fontsize=13,
        )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved tuning-curve correlation subplot figure for monkey {monkey_ID}: {save_path}")
    
    return trend_tests_pv, trend_tests_tv, analyzed_vec_sum
    
def correct_and_plot_vector_analysis(
        trend_tests_list,
        rois,
        monkey_ID,
        save_path,
        mode="slope",
        vec_type='PV',
        exclude_set=[],
        multi_p_correction=True,
        original_p_threshold=0.05,
        norm_mode=None
    ):

    stat_mode = str(mode).strip()
    
    # 1. summarize all p-values
    pvals_all = []
    for trend_tests in trend_tests_list:
        pvals_all.extend([t[3] for t in trend_tests]) 
    
    logger.info(f"[{vec_type}][correction={multi_p_correction}] summarize statistical tests: {len(trend_tests_list)}, {len(pvals_all)}")
    
    alpha_dict = {}
    flat_idx = 0

    #calculate the corrected p value for each test
    if multi_p_correction: #[Optional]: if correction necessary
        reject, alpha_rank, _ = holm_bonferroni_correction(
            pvals_all,
            alpha=original_p_threshold,
            n_tests=len(pvals_all),
        )
        
        for window_id, trend_tests in enumerate(trend_tests_list):
            for roi, metric, stat_val, pval, _ in trend_tests:
                # PV/TV trend_tests format: (roi, "PV", pv_stat, pv_p, pv_perm)
                alpha_dict[(window_id, roi)] = (alpha_rank[flat_idx], reject[flat_idx])
                flat_idx += 1
    else: #if no correction, just assign the original p value and significance based on 0.05 threshold
        for window_id, trend_tests in enumerate(trend_tests_list):
            for roi, metric, stat_val, pval, _ in trend_tests:
                is_reject = pval < original_p_threshold
                alpha_dict[(window_id, roi)] = (original_p_threshold, is_reject)


    for window_id, trend_tests in enumerate(trend_tests_list):
        stats_results = []
        for roi, metric, stat_val, pval, _ in trend_tests:

            alpha, is_reject = alpha_dict[(window_id, roi)]
            if multi_p_correction:
                sig = "HB-significant" if is_reject else "HB-ns"
            else:
                sig = "significant" if is_reject else "ns"
            
            # Using monkey_ID directly since it isn't in the PV/TV tuple
            logger.info(
                f"[{vec_type} PermTest][{monkey_ID}][{roi}, win={window_id}, norm={norm_mode}] {stat_mode}={stat_val:.4f}, "
                f"p={pval:.4g}, alpha={alpha:.4g}, {sig}"
            )
            stats_results.append({
                'monkey': monkey_ID, 'stat_mode': stat_mode, 'roi': roi, 
                'stat_val': stat_val, 'pval': pval, 
                'alpha': alpha, 'significant': sig
            })
        
        # Save Pickle 
        stats_dir = os.path.join(os.path.dirname(save_path), "stats")
        os.makedirs(stats_dir, exist_ok=True)
        stats_pkl_path = os.path.join(stats_dir, os.path.basename(save_path).replace('.png', f'_stats.pkl'))
        with open(stats_pkl_path, 'wb') as f:
            pickle.dump(stats_results, f)
        logger.info(f"Saved {vec_type} stats_results pickle: {stats_pkl_path}")

        # --- PLOT PART ---
        fig_dist, axes_dist = plt.subplots(nrows=1, ncols=len(rois), figsize=(max(12, 4.4 * len(rois)), 4.0))
        axes_dist = np.atleast_2d(axes_dist)
        
        trend_map = {r: (m, s, p, perms) for r, m, s, p, perms in trend_tests}
        
        for roi_col_idx, roi in enumerate(rois):
            if roi not in trend_map:
                axes_dist[0, roi_col_idx].set_visible(False)
                continue
                
            metric, stat_val, pval, perm_stats = trend_map[roi]
            
            if perm_stats is None or len(perm_stats) == 0:
                axes_dist[0, roi_col_idx].set_visible(False)
                continue
                
            # Safely fetch the exact mapped alpha for the plot!
            alpha, _ = alpha_dict[(window_id, roi)]
            
            ax_dist = axes_dist[0, roi_col_idx]
            ax_dist.hist(perm_stats, bins=30, alpha=0.6, color="black", edgecolor="black", linewidth=0.5)
            
            label_stat = "slope" if mode.lower() == "slope" else "corr"
            ax_dist.axvline(stat_val, color="tab:orange", linewidth=3, label=f"Observed {label_stat}={stat_val:.4f}")
            
            if np.isfinite(alpha):
                # PV and TV are always left-tailed tests
                threshold_val = np.quantile(perm_stats, alpha)
                ax_dist.axvline(
                    threshold_val,
                    color="red",
                    linestyle="--",
                    linewidth=2,
                    label=f"[correction={multi_p_correction}] left-tail α={alpha:.4f} ({threshold_val:.4f})",
                )
            
            ax_dist.set_xlabel("Slope" if mode.lower() == "slope" else "Correlation", fontsize=9)
            ax_dist.set_ylabel("Count", fontsize=9)
            ax_dist.set_title(f"{roi} {metric} | Null distribution (N={len(perm_stats)})", fontsize=10)
            ax_dist.legend(frameon=False, fontsize=8)
            ax_dist.grid(alpha=0.2)
            ax_dist.set_ylim(0, 120)
        
        fig_dist.suptitle(
            f"{vec_type} Permutation null distributions ({mode}) - Monkey {monkey_ID} (exclude={sorted(exclude_set)})",
            fontsize=13,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig_dist.savefig(save_path, dpi=300)
        plt.close(fig_dist)
        logger.info(f"Saved {vec_type} permutation distribution plots: {save_path}")