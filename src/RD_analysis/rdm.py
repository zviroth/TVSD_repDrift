import os
import pickle
import logging
import numpy as np
import matplotlib.pyplot as plt

try:
    from MUA_analysis.src.RD_analysis.pairwise_corr import _pairwise_corr
except ImportError:
    try:
        from .pairwise_corr import _pairwise_corr
    except ImportError:
        from MUA_analysis.src.RD_analysis.pairwise_corr import _pairwise_corr

try:
    from MUA_analysis.src.RD_analysis.permutation import _time_gap_matrix, _slope_from_matrices, _print_progress
except ImportError:
    try:
        from .permutation import _time_gap_matrix, _slope_from_matrices, _print_progress
    except ImportError:
        from MUA_analysis.src.RD_analysis.permutation import _time_gap_matrix, _slope_from_matrices, _print_progress

try:
    from MUA_analysis.src.RD_analysis.holm_bonferroni import holm_bonferroni_correction
except ImportError:
    try:
        from .holm_bonferroni import holm_bonferroni_correction
    except ImportError:
        from MUA_analysis.src.RD_analysis.holm_bonferroni import holm_bonferroni_correction

logger = logging.getLogger(__name__)

def build_rdms(roi_data_masked: np.ndarray, metric: str = "Pearson"):
    """
    roi_data_masked shape: (n_images, n_reps, n_neurons)
    outut: A list containing 30 separate RDMs
    """

    def compute_rdm(rep_matrix, metric=metric):
        n_images = rep_matrix.shape[0]
        rdm = np.full((n_images, n_images), np.nan, dtype=float)

        for i in range(n_images):
            for j in range(i, n_images):
                # Pass the dynamic metric instead of hardcoded Pearson: ["Pearson", "Spearman", "Euclidean"]
                val = _pairwise_corr(rep_matrix[i, :], rep_matrix[j, :], mode=metric)
                
                if np.isfinite(val):
                    # If correlation, convert to dissimilarity. If distance, use as-is.
                    if metric.strip().lower() in ["pearson", "spearman"]:
                        dissimilarity = 1.0 - val
                    elif metric.strip().lower() == "euclidean":
                        # print("Using Euclidean distance as RDM metric. Use the raw values without flipping")
                        dissimilarity = val
                else:
                    dissimilarity = np.nan
                    
                rdm[i, j] = dissimilarity
                rdm[j, i] = dissimilarity
        
        return rdm

    if roi_data_masked.ndim != 3:
        raise ValueError(
            f"roi_data_masked must be 3D (n_images, n_reps, n_neurons), got {roi_data_masked.shape}"
        )

    _, n_reps, _ = roi_data_masked.shape
    rdms = []
    for rep_idx in range(n_reps):
        rep_matrix = roi_data_masked[:, rep_idx, :]
        rdms.append(compute_rdm(rep_matrix, metric=metric))
    return rdms


def _upper_triangle_excluding_diag(mat: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(mat.shape[0], k=1)
    return mat[iu]

def compute_and_compare_rdm(
    roi_data_masked: np.ndarray, 
    rdm_metric: str = "Pearson", 
    rdm_compare_mode: str = "Spearman"
):
    """
    Unified function to build RDMs, the similarity matrix, and gap-wise correlations.
    Calculates pairwise correlations only once to save computation time.
    
    Returns:
        gaps, rdm_corr_vals_by_gap, rdm_corr_mean_by_gap, sim_mat, rdms
    """
    # 1. Build RDMs using the specified metric (Pearson or Euclidean)
    rdms = build_rdms(roi_data_masked, metric=rdm_metric)
    n_reps = len(rdms)
    rdm_vecs = [_upper_triangle_excluding_diag(rdm) for rdm in rdms]

    # 2. Build the Similarity Matrix
    sim_mat = np.full((n_reps, n_reps), np.nan, dtype=float)
    for i in range(n_reps):
        for j in range(i, n_reps):
            # Correlate the RDM vectors
            rho = _pairwise_corr(rdm_vecs[i], rdm_vecs[j], mode=rdm_compare_mode)
            sim_mat[i, j] = rho
            sim_mat[j, i] = rho

    # 3. Extract Gap-wise arrays directly from the matrix diagonals
    rdm_corr_vals_by_gap = {gap: [] for gap in range(n_reps)}
    for gap in range(n_reps):
        # The k-th diagonal of sim_mat gives exactly the values for time gap = k
        gap_vals = np.diag(sim_mat, k=gap).tolist()
        rdm_corr_vals_by_gap[gap] = gap_vals

    gaps = list(range(n_reps))
    rdm_corr_mean_by_gap = [
        np.nanmean(np.asarray(rdm_corr_vals_by_gap[g], dtype=float)) for g in gaps
    ]

    return gaps, rdm_corr_vals_by_gap, rdm_corr_mean_by_gap, sim_mat, rdms

def permutation_test_on_rdm(
    roi_data_masked: np.ndarray,
    n_permutations: int = 1000,
    rng=None,
    show_progress: bool = True,
    rdm_metric: str = "Pearson",
    rdm_compare_mode: str = "Spearman",
    stat_mode: str = "slope",
    sim_mat: np.ndarray = None,
):
    """
    Mantel-style permutation test for RDM elapsed-time slope.
    1) Build frozen repetition similarity matrix from RDM vectors.
    2) Build time-gap matrix.
    3) Permute gap matrix rows/cols with identical index order.
    4) Compute slope from upper-triangle pairs.
    5) Left-tailed p-value from null slope distribution.
    """
    if sim_mat is None and roi_data_masked.ndim != 3:
        raise ValueError(
            f"roi_data_masked must be 3D (n_images, n_reps, n_neurons), got {roi_data_masked.shape}"
        )
    if sim_mat is None:
        _, n_reps, _ = roi_data_masked.shape  # (n_images, n_reps, n_neurons)
    else:
        if sim_mat.ndim != 2 or sim_mat.shape[0] != sim_mat.shape[1]:
            raise ValueError(f"sim_mat must be square (n_reps, n_reps), got {sim_mat.shape}")
        n_reps = sim_mat.shape[0]

    if isinstance(rng, np.random.Generator):
        gen = rng
    else:
        gen = np.random.default_rng(rng)

    if sim_mat is None:
        _, _, _, sim_mat, _ = compute_and_compare_rdm(
            roi_data_masked, 
            rdm_metric=rdm_metric,       # The metric used to build the RDMs
            rdm_compare_mode=rdm_compare_mode # The metric used to compare the RDMs
        )  # output: (n_reps, n_reps)
    
    gap_mat = _time_gap_matrix(n_reps) #output: (30,30)
    stat_mode_l = str(stat_mode).strip().lower()
    if stat_mode_l == "slope":
        true_stat = _slope_from_matrices(sim_mat, gap_mat)  # calculate true slope
    elif stat_mode_l in ("pearson", "spearman"):
        true_stat = _pairwise_corr(
            _upper_triangle_excluding_diag(gap_mat),
            _upper_triangle_excluding_diag(sim_mat),
            mode=stat_mode_l,
        )
    else:
        raise ValueError(f"stat_mode must be 'slope', 'Pearson', or 'Spearman', got {stat_mode}")

    if not np.isfinite(true_stat):
        return np.nan, np.nan, np.array([])

    perm_stats = []
    update_every = max(1, n_permutations // 5)
    for i in range(1, n_permutations + 1):
        perm = gen.permutation(n_reps) # define random order repetition ids
        gap_perm = gap_mat[np.ix_(perm, perm)] #assign the generated repetition ids for both rows and columns
        if stat_mode_l == "slope":
            s = _slope_from_matrices(sim_mat, gap_perm)  # based on shuffled gap matrix and original Spearman corrs.
        else:
            s = _pairwise_corr(
                _upper_triangle_excluding_diag(gap_perm),
                _upper_triangle_excluding_diag(sim_mat),
                mode=stat_mode_l,
            )
        if np.isfinite(s):  # Keeps only valid stats (not NaN/Inf) in the null distribution
            perm_stats.append(s)
        # show progress bar
        if show_progress and (i % update_every == 0 or i == n_permutations):
            _print_progress("RDM Permutation", i, n_permutations)

    perm_stats = np.asarray(perm_stats, dtype=float)
    if perm_stats.size > 0:
        if rdm_compare_mode.lower() == "euclidean":
            # Distance increases over time -> Positive Slope Expected -> Right-tailed test
            k = np.sum(perm_stats >= true_stat)
        else:
            # Similarity decreases over time -> Negative Slope Expected -> Left-tailed test
            k = np.sum(perm_stats <= true_stat)
            
        B = perm_stats.size
        pval = (k + 1) / (B + 1)
    else:
        pval = np.nan
    
    return float(true_stat), float(pval), perm_stats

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
