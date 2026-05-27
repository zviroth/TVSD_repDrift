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


def compute_rdm_from_repetition(rep_matrix: np.ndarray) -> np.ndarray:
    """
    Build image-by-image RDM for one repetition.
    rep_matrix shape: (n_images, n_neurons)
    RDM[i, j] = 1 - Pearson(rep_matrix[i, :], rep_matrix[j, :])
    """
    if rep_matrix.ndim != 2:
        raise ValueError(f"rep_matrix must be 2D (n_images, n_neurons), got {rep_matrix.shape}")

    n_images = rep_matrix.shape[0]
    rdm = np.full((n_images, n_images), np.nan, dtype=float)

    for i in range(n_images):
        for j in range(i, n_images):
            rho = _pairwise_corr(rep_matrix[i, :], rep_matrix[j, :], mode="Pearson")
            dissimilarity = 1.0 - rho if np.isfinite(rho) else np.nan
            rdm[i, j] = dissimilarity
            rdm[j, i] = dissimilarity

    np.fill_diagonal(rdm, 0.0)
    return rdm


def build_rdms_over_repetitions(roi_data_masked: np.ndarray):
    """
    roi_data_masked shape: (n_images, n_reps, n_neurons)
    Returns a list of n_reps RDMs, each (n_images, n_images).
    """
    if roi_data_masked.ndim != 3:
        raise ValueError(
            f"roi_data_masked must be 3D (n_images, n_reps, n_neurons), got {roi_data_masked.shape}"
        )

    _, n_reps, _ = roi_data_masked.shape
    rdms = []
    for rep_idx in range(n_reps):
        rep_matrix = roi_data_masked[:, rep_idx, :]
        rdms.append(compute_rdm_from_repetition(rep_matrix))
    return rdms


def _upper_triangle_excluding_diag(mat: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(mat.shape[0], k=1)
    return mat[iu]


def compute_gapwise_rdm_correlation_from_repetitions(roi_data_masked: np.ndarray):
    """
    1) Build one RDM per repetition (n_reps total).
    2) Flatten upper triangle (k=1) of each RDM.
    3) For each repetition gap, correlate upper-triangle vectors by Spearman.

    Returns:
        gaps, rdm_corr_vals_by_gap, rdm_corr_mean_by_gap, rdms
    """
    rdms = build_rdms_over_repetitions(roi_data_masked)
    n_reps = len(rdms)
    rdm_vecs = [_upper_triangle_excluding_diag(rdm) for rdm in rdms]

    rdm_corr_vals_by_gap = {gap: [] for gap in range(n_reps)}
    for gap in range(n_reps):
        for start in range(0, n_reps - gap):
            end = start + gap
            rho = _pairwise_corr(rdm_vecs[start], rdm_vecs[end], mode="Spearman")
            rdm_corr_vals_by_gap[gap].append(rho)

    gaps = list(range(n_reps))
    rdm_corr_mean_by_gap = [
        np.nanmean(np.asarray(rdm_corr_vals_by_gap[g], dtype=float)) for g in gaps
    ]
    return gaps, rdm_corr_vals_by_gap, rdm_corr_mean_by_gap, rdms


def build_rdm_similarity_matrix_from_repetitions(roi_data_masked: np.ndarray) -> np.ndarray:
    """
    Build repetition-by-repetition similarity matrix from RDM upper-triangle vectors.
    sim_mat[i, j] = Spearman( vec(RDM_i upper), vec(RDM_j upper) )
    """
    rdms = build_rdms_over_repetitions(roi_data_masked) #define RDM for each repetition
    n_reps = len(rdms)
    rdm_vecs = [_upper_triangle_excluding_diag(rdm) for rdm in rdms] #take upper triangle of RDM, above each diagonal
    sim_mat = np.full((n_reps, n_reps), np.nan, dtype=float)

    for i in range(n_reps):
        for j in range(i, n_reps):
            rho = _pairwise_corr(rdm_vecs[i], rdm_vecs[j], mode="Spearman") #calculate Spearman correlation among all RDM vectors from all repetitons
            sim_mat[i, j] = rho
            sim_mat[j, i] = rho
    return sim_mat #(30,30)


def permutation_test_on_rdm_slope(
    roi_data_masked: np.ndarray,
    n_permutations: int = 1000,
    rng=None,
    show_progress: bool = True,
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
        sim_mat = build_rdm_similarity_matrix_from_repetitions(roi_data_masked)  # output: (n_reps, n_reps)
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
    update_every = max(1, n_permutations // 200)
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
        k = np.sum(perm_stats <= true_stat)
        B = perm_stats.size
        pval = (k + 1) / (B + 1)
    else:
        pval = np.nan
    
    return float(true_stat), float(pval), perm_stats