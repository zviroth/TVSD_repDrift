import numpy as np
import sys
from scipy.stats import linregress
from scipy.stats import spearmanr, pearsonr


def compute_slope_from_linear_fit(gaps, values):
    """
    Compute slope of linear fit through gaps and values.
    Returns slope (float), or np.nan if fit fails.
    """
    gaps_arr = np.asarray(gaps, dtype=float)
    values_arr = np.asarray(values, dtype=float)
    m = np.isfinite(gaps_arr) & np.isfinite(values_arr)
    
    if np.sum(m) < 2:
        return np.nan
    
    result = linregress(gaps_arr[m], values_arr[m])
    return float(result.slope)


def _pairwise_corr(a, b, mode):
    mode_l = str(mode).strip().lower()
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if np.sum(m) < 2:
        return np.nan
    if mode_l == "spearman":
        rho, _ = spearmanr(a[m], b[m], nan_policy="omit")
    elif mode_l == "pearson":
        rho, _ = pearsonr(a[m], b[m])
    else:
        raise ValueError(f"corr_mode must be 'Pearson' or 'Spearman', got {mode}")
    return float(rho) if np.isfinite(rho) else np.nan


def _build_pv_tuning_matrices(roi_data_masked, corr_mode):
    n_images, n_reps, n_neurons = roi_data_masked.shape
    pv_mat = np.full((n_reps, n_reps), np.nan, dtype=float)
    tuning_mat = np.full((n_reps, n_reps), np.nan, dtype=float)

    for i in range(n_reps):
        A = roi_data_masked[:, i, :]  # (images, rep i, neurons)
        for j in range(i, n_reps):
            B = roi_data_masked[:, j, :]  # (images, rep j, neurons)

            pv_vals = []
            for img_idx in range(n_images):
                #calculate Pearson correlation among PVs from different repetitions, for the same image idx
                rho = _pairwise_corr(A[img_idx, :], B[img_idx, :], corr_mode)
                if np.isfinite(rho):
                    pv_vals.append(rho)

            #average across images for the same pair of repetitions
            pv_ij = np.nanmean(pv_vals) if len(pv_vals) > 0 else np.nan

            tuning_vals = []
            for neuron_idx in range(n_neurons):
                #calculate Pearson correlation among TV from different repetitions, for the same neuron idx
                rho = _pairwise_corr(A[:, neuron_idx], B[:, neuron_idx], corr_mode)
                if np.isfinite(rho):
                    tuning_vals.append(rho)
            
            #average across electrodes for the same pair of repetititons
            tuning_ij = np.nanmean(tuning_vals) if len(tuning_vals) > 0 else np.nan

            #register for repetition pair index, do the same with all repetition idx pairs
            pv_mat[i, j] = pv_mat[j, i] = pv_ij
            tuning_mat[i, j] = tuning_mat[j, i] = tuning_ij
    
    return pv_mat, tuning_mat


def _time_gap_matrix(n_reps):
    idx = np.arange(n_reps, dtype=float)
    return np.abs(idx[:, None] - idx[None, :])


def _upper_triangle_excluding_diag(mat):
    iu = np.triu_indices(mat.shape[0], k=1)
    return mat[iu]


def _slope_from_matrices(neural_mat, gap_mat):
    y = _upper_triangle_excluding_diag(neural_mat)  # neural similarity
    x = _upper_triangle_excluding_diag(gap_mat)     # time gap
    return compute_slope_from_linear_fit(x, y)


def _print_progress(prefix, current, total, width=28):
    if total <= 0:
        return
    ratio = current / total
    filled = int(width * ratio)
    bar = "#" * filled + "." * (width - filled)
    msg = f"\r{prefix} [{bar}] {current}/{total} ({ratio*100:5.1f}%)"
    print(msg, end="", file=sys.stdout, flush=True)
    if current == total:
        print("", file=sys.stdout, flush=True)


def compute_and_perm_test_vecs(
    roi_data_masked=None,
    corr_mode="Pearson",
    n_permutations=1000,
    rng=None,
    show_progress=True,
    stat_mode="slope",
    pv_mat_pre=None,
    tuning_mat_pre=None,
    return_null_lines=False, # <-- NEW ARGUMENT
):
    """
    Mantel-style permutation test.
    Accepts EITHER raw roi_data_masked OR precomputed pv_mat/tuning_mat.
    """
    if isinstance(rng, np.random.Generator):
        gen = rng
    else:
        gen = np.random.default_rng(rng)

    # 1. Use precomputed matrices if provided, otherwise build them
    if pv_mat_pre is not None and tuning_mat_pre is not None:
        pv_mat = pv_mat_pre
        tuning_mat = tuning_mat_pre
        n_reps = pv_mat.shape[0]
    else:
        if roi_data_masked is None or roi_data_masked.ndim != 3:
            raise ValueError("Must provide either valid 3D roi_data_masked OR precomputed matrices.")
        _, n_reps, _ = roi_data_masked.shape
        pv_mat, tuning_mat = _build_pv_tuning_matrices(roi_data_masked, corr_mode=corr_mode)

    gap_mat = _time_gap_matrix(n_reps)
    stat_mode_l = str(stat_mode).strip().lower()
    
    if stat_mode_l == "slope":
        pv_stat = _slope_from_matrices(pv_mat, gap_mat)
        tuning_stat = _slope_from_matrices(tuning_mat, gap_mat)
    elif stat_mode_l in ("pearson", "spearman"):
        pv_stat = _pairwise_corr(
            _upper_triangle_excluding_diag(gap_mat),
            _upper_triangle_excluding_diag(pv_mat),
            mode=stat_mode_l,
        )
        tuning_stat = _pairwise_corr(
            _upper_triangle_excluding_diag(gap_mat),
            _upper_triangle_excluding_diag(tuning_mat),
            mode=stat_mode_l,
        )
    else:
        raise ValueError(f"stat_mode must be 'slope', 'Pearson', or 'Spearman', got {stat_mode}")

    if np.isnan(pv_stat) or np.isnan(tuning_stat):
        return np.nan, np.nan, np.array([]), np.nan, np.nan, np.array([]), [], []

    pv_perm_stats = []
    tuning_perm_stats = []
    pv_null_lines = []     # <-- NEW LIST
    tuning_null_lines = [] # <-- NEW LIST
    
    update_every = max(1, n_permutations // 5) 
    
    for i in range(1, n_permutations + 1):
        perm = gen.permutation(n_reps)
        gap_perm = gap_mat[np.ix_(perm, perm)] 
        
        if stat_mode_l == "slope":
            pv_s = _slope_from_matrices(pv_mat, gap_perm)
            tu_s = _slope_from_matrices(tuning_mat, gap_perm)
        else:
            pv_s = _pairwise_corr(
                _upper_triangle_excluding_diag(gap_perm),
                _upper_triangle_excluding_diag(pv_mat),
                mode=stat_mode_l,
            )
            tu_s = _pairwise_corr(
                _upper_triangle_excluding_diag(gap_perm),
                _upper_triangle_excluding_diag(tuning_mat),
                mode=stat_mode_l,
            )
            
        if np.isfinite(pv_s):
            pv_perm_stats.append(pv_s)
        if np.isfinite(tu_s):
            tuning_perm_stats.append(tu_s)
            
        # --- NEW: Extract the exact lines used for this permutation ---
        if return_null_lines:
            mask_upper = np.triu_indices(n_reps, k=1)
            gap_upper = gap_perm[mask_upper]
            pv_upper = pv_mat[mask_upper]
            tu_upper = tuning_mat[mask_upper]
            
            # Calculate the mean correlation for each permuted gap (1 to 29)
            pv_line = [np.nanmean(pv_upper[gap_upper == g]) for g in range(1, n_reps)]
            tu_line = [np.nanmean(tu_upper[gap_upper == g]) for g in range(1, n_reps)]
            pv_null_lines.append(pv_line)
            tuning_null_lines.append(tu_line)
            
        if show_progress and (i % update_every == 0 or i == n_permutations):
            _print_progress("Permutation", i, n_permutations)

    pv_perm_stats = np.asarray(pv_perm_stats, dtype=float)
    tuning_perm_stats = np.asarray(tuning_perm_stats, dtype=float)

    if pv_perm_stats.size > 0:
        k_pv = np.sum(pv_perm_stats <= pv_stat)
        pv_p = (k_pv + 1) / (pv_perm_stats.size + 1)
    else:
        print("Warning: No valid tuning permutation statistics were computed.", file=sys.stderr)
        exit()

    if tuning_perm_stats.size > 0:
        k_tuning = np.sum(tuning_perm_stats <= tuning_stat)
        tuning_p = (k_tuning + 1) / (tuning_perm_stats.size + 1)
    else:
        print("Warning: No valid tuning permutation statistics were computed.", file=sys.stderr)
        exit()
    
    # --- NEW: Return 8 variables now ---
    return float(pv_stat), float(pv_p), pv_perm_stats, float(tuning_stat), float(tuning_p), tuning_perm_stats, np.array(pv_null_lines), np.array(tuning_null_lines)