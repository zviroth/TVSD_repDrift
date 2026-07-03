import numpy as np

try:
    from src.train.utils.Spearman import _pairwise_corr
except ImportError:
    try:
        from .Spearman import _pairwise_corr
    except ImportError:
        from Spearman import _pairwise_corr

try:
    from src.train.utils.permutation import _time_gap_matrix, _slope_from_matrices, _print_progress
except ImportError:
    try:
        from .permutation import _time_gap_matrix, _slope_from_matrices, _print_progress
    except ImportError:
        from permutation import _time_gap_matrix, _slope_from_matrices, _print_progress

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