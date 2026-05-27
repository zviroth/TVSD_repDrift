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
    from src.train.utils.multiple_testing import holm_bonferroni_correction
except ImportError:
    try:
        from .multiple_testing import holm_bonferroni_correction
    except ImportError:
        from multiple_testing import holm_bonferroni_correction

try:
    from src.train.utils.permutation import permutation_test_on_slope
except ImportError:
    try:
        from .permutation import permutation_test_on_slope
    except ImportError:
        from permutation import permutation_test_on_slope

try:
    from src.train.utils.rdm import (
        compute_gapwise_rdm_correlation_from_repetitions,
        permutation_test_on_rdm_slope,
        build_rdm_similarity_matrix_from_repetitions,
    )
except ImportError:
    try:
        from .rdm import (
            compute_gapwise_rdm_correlation_from_repetitions,
            permutation_test_on_rdm_slope,
            build_rdm_similarity_matrix_from_repetitions,
        )
    except ImportError:
        from rdm import (
            compute_gapwise_rdm_correlation_from_repetitions, 
            permutation_test_on_rdm_slope,
            build_rdm_similarity_matrix_from_repetitions,
        )

logger = logging.getLogger(__name__)


def RDM_analysis(
    monkey_to_roi_data_masked,
    save_path,
    roi_order=("V1", "V4", "IT"),
    monkey_order=("F", "N"),
    mode="slope",
    n_permutations=1000,
    split_corr_factor=1
):
    fig, axes = plt.subplots(
        nrows=len(monkey_order),
        ncols=len(roi_order),
        figsize=(4.8 * len(roi_order), 3.8 * len(monkey_order)),
        sharex=True,
        sharey=True,
    )
    axes = np.atleast_2d(axes)

    trend_tests = []
    for m_idx, monkey in enumerate(monkey_order):
        roi_to_data = monkey_to_roi_data_masked.get(monkey, {})
        for r_idx, roi in enumerate(roi_order):
            ax = axes[m_idx, r_idx]
            if roi not in roi_to_data:
                ax.set_visible(False)
                continue

            roi_data_masked = roi_to_data[roi] #get ROI data: should be (n_images, n_reps, n_neurons)?
            n_images, n_reps, n_neurons = roi_data_masked.shape
            gaps, rdm_vals_by_gap, rdm_mean_by_gap, _ = (
                compute_gapwise_rdm_correlation_from_repetitions(roi_data_masked)
            )

            # [Important] - exclude gap=0
            gaps = gaps[1:]
            rdm_mean_by_gap = rdm_mean_by_gap[1:]
            stat_mode = str(mode).strip()
            sim_mat = build_rdm_similarity_matrix_from_repetitions(roi_data_masked)
            rdm_stat, rdm_p, perm_stats = permutation_test_on_rdm_slope(
                roi_data_masked,
                n_permutations=n_permutations,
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
                ax.set_ylabel(f"{stat_mode} corr (RDM upper-triangle)" if stat_mode.lower() in ("pearson","spearman") else "Slope")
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

    axes[0, 0].legend(frameon=False, fontsize=9)
    if len(trend_tests) > 0:
        pvals = [t[3] for t in trend_tests]
        print(f"[RDM] multi statistical test correction - trend_tests: ", len(trend_tests))
        reject, alpha_rank, _ = holm_bonferroni_correction(
            pvals,
            alpha=0.05,
            n_tests=len(trend_tests)*split_corr_factor,
        )
        stats_results = []
        for i, (monkey, roi, stat_val, pval, _) in enumerate(trend_tests):
            sig = "HB-significant" if reject[i] else "HB-ns"
            logger.info(
                f"[RDM PermTest][{monkey}][{roi}] {stat_mode}={stat_val:.4f}, "
                f"p={pval:.4g}, holm_alpha={alpha_rank[i]:.4g}, {sig}"
            )
            stats_results.append({'monkey': monkey, 'stat_mode': stat_mode, 'roi': roi, 'stat_val': stat_val, 'pval': pval, 'holm_alpha': alpha_rank[i], 'significant': sig})
        
        stats_dir = os.path.join(os.path.dirname(save_path), "stats")
        os.makedirs(stats_dir, exist_ok=True)
        stats_pkl_path = os.path.join(stats_dir, os.path.basename(save_path).replace('.png', '_rdm_stats.pkl'))
        with open(stats_pkl_path, 'wb') as f:
            pickle.dump(stats_results, f)
        logger.info(f"Saved RDM stats_results pickle: {stats_pkl_path}")

        fig_dist, axes_dist = plt.subplots(
            nrows=len(monkey_order),
            ncols=len(roi_order),
            figsize=(4.8 * len(roi_order), 3.8 * len(monkey_order)),
            sharex=True,
            sharey=True,
        )
        axes_dist = np.atleast_2d(axes_dist)
        trend_map = {(m, r): (s, p, perms) for m, r, s, p, perms in trend_tests}
        for m_idx, monkey in enumerate(monkey_order):
            for r_idx, roi in enumerate(roi_order):
                axd = axes_dist[m_idx, r_idx]
                key = (monkey, roi)
                if key not in trend_map:
                    axd.set_visible(False)
                    continue
                stat_val, _pval, perm_slopes = trend_map[key]
                if perm_slopes is None or len(perm_slopes) == 0:
                    axd.set_visible(False)
                    continue
                test_idx = next(i for i, t in enumerate(trend_tests) if t[0] == monkey and t[1] == roi)
                holm_alpha = alpha_rank[test_idx]
                axd.hist(perm_slopes, bins=30, alpha=0.6, color="black", edgecolor="black", linewidth=0.5)
                label_stat = "slope" if stat_mode.lower() == "slope" else "corr"
                axd.axvline(stat_val, color="tab:orange", linewidth=3, label=f"Observed {label_stat}={stat_val:.5f}")
                if np.isfinite(holm_alpha):
                    threshold_val = np.quantile(perm_slopes, holm_alpha)
                    axd.axvline(
                        threshold_val,
                        color="red",
                        linestyle="--",
                        linewidth=2,
                        label=f"Holm left-tail α={holm_alpha:.4f} ({label_stat}={threshold_val:.5f})", #corrected alpha value, calculated threshold slope value based on alpha(p value space)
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
        dist_path = save_path.replace(".png", "_distributions.png")
        os.makedirs(os.path.dirname(dist_path), exist_ok=True)
        fig_dist.savefig(dist_path, dpi=300)
        plt.close(fig_dist)
        logger.info(f"Saved RDM permutation distribution plots: {dist_path}")

    fig.suptitle(
        f"RDM permutation stability test ({mode}) over elapsed time",
        fontsize=13,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    logger.info(f"Saved RDM elapsed-time subplot figure: {save_path}")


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
    mode="slope",
    exclude=None,
    n_permutations=1000,
    split_corr_factor=1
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

    trend_tests = []

    for r_idx, roi in enumerate(rois):
        ax_top = axes[0, r_idx]
        ax_tuning = axes[1, r_idx]
        roi_data_masked = roi_to_data_masked[roi][keep_indices, :]
        n_images, n_reps, n_neurons = roi_data_masked.shape

        gaps, pv_vals_by_gap, tuning_vals_by_gap, pv_mean_by_gap, tuning_mean_by_gap = (
            compute_gapwise_correlation_from_repetitions(roi_data_masked, mode="Pearson")
        )

        gaps = gaps[1:]
        pv_mean_by_gap = pv_mean_by_gap[1:]
        tuning_mean_by_gap = tuning_mean_by_gap[1:]

        stat_mode = str(mode).strip()
        pv_stat, pv_p, pv_perm, tuning_stat, tuning_p, tuning_perm = permutation_test_on_slope(
            roi_data_masked,
            corr_mode="Pearson", #correlation matric among PV and TV, not those values and time gaps
            n_permutations=n_permutations,
            stat_mode=stat_mode, #here the one used to test the relatinship between PV/TV and time gap
        )
        trend_tests.append((roi, "PV", pv_stat, pv_p, pv_perm))
        trend_tests.append((roi, "Tuning", tuning_stat, tuning_p, tuning_perm))
        stat_label_pv = f"Perm {stat_mode}={pv_stat:.3f}, p={pv_p:.3g}"
        stat_label_tuning = f"Perm {stat_mode}={tuning_stat:.3f}, p={tuning_p:.3g}"

        for g in gaps:
            pv_arr = np.asarray(pv_vals_by_gap[g], dtype=float)
            tu_arr = np.asarray(tuning_vals_by_gap[g], dtype=float)

            xj_pv = np.random.normal(g, 0.02, size=len(pv_arr))
            xj_tu_only = np.random.normal(g, 0.02, size=len(tu_arr))
            ax_top.scatter(xj_pv, pv_arr, alpha=0.18, color="tab:blue", s=20)
            ax_tuning.scatter(xj_tu_only, tu_arr, alpha=0.22, color="gray", s=22)

        ax_top.plot(gaps, pv_mean_by_gap, "o-", color="tab:blue", linewidth=2, markersize=6, label="PV mean")
        ax_top.set_title(f"{roi} PV | imgs={n_images}, reps={n_reps}, neurons={n_neurons}")
        if r_idx == 0:
            ax_top.set_ylabel("PV Correlation")
        ax_top.set_ylim(0.0, 0.7)
        ax_top.grid(alpha=0.2)
        ax_top.text(0.98, 0.05, stat_label_pv, transform=ax_top.transAxes, ha='right', va='bottom',
                    fontsize=8, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        ax_top.legend(frameon=False, fontsize=9)

        ax_tuning.plot(gaps, tuning_mean_by_gap, "o-", color="tab:orange", linewidth=2.2, markersize=6, label="Tuning mean")
        ax_tuning.set_title(f"{roi} Tuning | imgs={n_images}, reps={n_reps}, neurons={n_neurons}")
        ax_tuning.set_xlabel("Repetition Gap")
        if r_idx == 0:
            ax_tuning.set_ylabel("Tuning Correlation")
        ax_tuning.set_ylim(0.0, 0.7)
        ax_tuning.grid(alpha=0.2)
        ax_tuning.text(0.98, 0.05, stat_label_tuning, transform=ax_tuning.transAxes, ha='right', va='bottom',
                       fontsize=8, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        ax_tuning.legend(frameon=False, fontsize=9)

    pvals = [t[3] for t in trend_tests]
    print(f"[PV,TV] multi statistical test corrections - trend_tests: ", len(trend_tests))
    reject, alpha_rank, order = holm_bonferroni_correction(pvals, alpha=0.05, n_tests=len(trend_tests)*split_corr_factor)
    stats_results = []
    for i, (roi, metric, stat_val, pval, perm_stats) in enumerate(trend_tests):
        sig = "HB-significant" if reject[i] else "HB-ns"
        stat_type = "slope" if mode.lower() == "slope" else "corr"
        logger.info(
            f"[{mode}Test][{monkey_ID}][{roi}][{metric}] "
            f"{stat_type}={stat_val:.4f}, p={pval:.4g}, holm_alpha={alpha_rank[i]:.4g}, {sig}"
        )
        stats_results.append({'monkey': monkey_ID, 'mode':mode, 'metric': metric, 'roi': roi, 'stat_val': stat_val, 'pval': pval, 'holm_alpha': alpha_rank[i], 'significant': sig})
        
    stats_dir = os.path.join(os.path.dirname(save_path), "stats")
    os.makedirs(stats_dir, exist_ok=True)
    stats_pkl_path = os.path.join(stats_dir, os.path.basename(save_path).replace('.png', 'pv-tv_stats.pkl'))
    with open(stats_pkl_path, 'wb') as f:
        pickle.dump(stats_results, f)
    logger.info(f"Saved RDM stats_results pickle: {stats_pkl_path}")

    fig_dist, axes_dist = plt.subplots(nrows=2, ncols=len(rois), figsize=(max(12, 4.4 * len(rois)), 8.0))
    if len(rois) == 1:
        axes_dist = np.array([[axes_dist[0]], [axes_dist[1]]])
    
    for roi_col_idx, roi in enumerate(rois):
        pv_entry = trend_tests[2 * roi_col_idx]
        tuning_entry = trend_tests[2 * roi_col_idx + 1]
        
        for row_idx, entry in enumerate([pv_entry, tuning_entry]):
            roi_name, metric, stat_val, pval, perm_stats = entry
            if perm_stats is None or len(perm_stats) == 0:
                continue
            test_idx = 2 * roi_col_idx + row_idx
            holm_alpha = alpha_rank[test_idx]
            
            ax_dist = axes_dist[row_idx, roi_col_idx]
            ax_dist.hist(perm_stats, bins=30, alpha=0.6, color="black", edgecolor="black", linewidth=0.5)
            label_stat = "slope" if mode.lower() == "slope" else "corr"
            ax_dist.axvline(stat_val, color="tab:orange", linewidth=3, label=f"Observed {label_stat}={stat_val:.4f}")
            
            if np.isfinite(holm_alpha):
                threshold_val = np.quantile(perm_stats, holm_alpha)
                ax_dist.axvline(
                    threshold_val,
                    color="red",
                    linestyle="--",
                    linewidth=2,
                    label=f"Holm left-tail α={holm_alpha:.4f} ({threshold_val:.4f})",
                )
            
            ax_dist.set_xlabel("Slope" if mode.lower() == "slope" else "Correlation", fontsize=9)
            ax_dist.set_ylabel("Count", fontsize=9)
            ax_dist.set_title(f"{roi_name} {metric} | Null distribution (N=1000)", fontsize=10)
            ax_dist.legend(frameon=False, fontsize=8)
            ax_dist.grid(alpha=0.2)
    
    fig_dist.suptitle(
        f"Permutation null distributions ({mode}) - {monkey_ID} (exclude={sorted(exclude_set)})",
        fontsize=13,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    dist_path = save_path.replace(".png", "_distributions.png")
    os.makedirs(os.path.dirname(dist_path), exist_ok=True)
    fig_dist.savefig(dist_path, dpi=300)
    plt.close(fig_dist)
    logger.info(f"Saved permutation distribution plots: {dist_path}")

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