import numpy as np
from scipy.stats import spearmanr, pearsonr

def _pairwise_corr(a: np.ndarray, b: np.ndarray, mode: str):
    mode_l = str(mode).strip().lower()
    if mode_l == "spearman":
        rho, _ = spearmanr(a, b, nan_policy="omit")
        return float(rho) if np.isfinite(rho) else np.nan
    if mode_l == "pearson":
        m = np.isfinite(a) & np.isfinite(b)
        if np.sum(m) < 2:
            return np.nan
        rho, _ = pearsonr(a[m], b[m])
        return float(rho) if np.isfinite(rho) else np.nan
    if mode_l == "euclidean":
        m = np.isfinite(a) & np.isfinite(b)
        if np.sum(m) < 1:  # Need at least 1 valid pair to compute distance
            return np.nan
        # Calculate Euclidean distance using the L2 norm
        dist = np.linalg.norm(a[m] - b[m])
        return float(dist)

    raise ValueError(f"mode must be 'Spearman', 'Pearson', or 'Euclidean', got {mode}")


def compute_gapwise_correlation_from_repetitions(roi_data_masked: np.ndarray, mode: str = "Spearman"):
    """
    Compute gap-wise correlation stability without chunking.
    Input shape: (n_images, n_reps, n_neurons)
    mode: 'Spearman' or 'Pearson'

    Returns:
        gaps, pv_vals_by_gap, tuning_vals_by_gap, pv_mean_by_gap, tuning_mean_by_gap, pv_mat, tuning_mat
    """
    if roi_data_masked.ndim != 3:
        raise ValueError(
            f"roi_data_masked must be 3D (n_images, n_reps, n_neurons), got {roi_data_masked.shape}"
        )

    n_images, n_reps, n_neurons = roi_data_masked.shape
    pv_vals_by_gap = {gap: [] for gap in range(n_reps)}
    tuning_vals_by_gap = {gap: [] for gap in range(n_reps)}
    
    # --- NEW: Initialize the full matrices ---
    pv_mat = np.full((n_reps, n_reps), np.nan)
    tuning_mat = np.full((n_reps, n_reps), np.nan)

    for gap in range(n_reps):
        for start in range(0, n_reps - gap):
            end = start + gap
            A = roi_data_masked[:, start, :]  # (images, neurons)
            B = roi_data_masked[:, end, :]    # (images, neurons)

            # PV correlation: per image, across neurons
            pv_per_image = []
            for img_idx in range(n_images):
                rho = _pairwise_corr(A[img_idx, :], B[img_idx, :], mode=mode)
                if np.isfinite(rho):
                    pv_per_image.append(rho)
            
            # --- NEW: Save to matrix ---
            pv_ij = np.nanmean(pv_per_image) if len(pv_per_image) > 0 else np.nan
            pv_vals_by_gap[gap].append(pv_ij)
            pv_mat[start, end] = pv_mat[end, start] = pv_ij

            # Tuning correlation: per neuron, across images
            tuning_per_neuron = []
            for neuron_idx in range(n_neurons):
                rho = _pairwise_corr(A[:, neuron_idx], B[:, neuron_idx], mode=mode)
                if np.isfinite(rho):
                    tuning_per_neuron.append(rho)
                    
            # --- NEW: Save to matrix ---
            tuning_ij = np.nanmean(tuning_per_neuron) if len(tuning_per_neuron) > 0 else np.nan
            tuning_vals_by_gap[gap].append(tuning_ij)
            tuning_mat[start, end] = tuning_mat[end, start] = tuning_ij

    gaps = list(range(n_reps))
    pv_mean_by_gap = [np.nanmean(pv_vals_by_gap[g]) for g in gaps]
    tuning_mean_by_gap = [np.nanmean(tuning_vals_by_gap[g]) for g in gaps]
    
    return gaps, pv_vals_by_gap, tuning_vals_by_gap, pv_mean_by_gap, tuning_mean_by_gap, pv_mat, tuning_mat


def spearman_trend_test(gaps, values):
    """
    Spearman trend test for monotonic change across elapsed-time gap.
    Returns (rho, pval).
    """
    x = np.asarray(gaps, dtype=float)
    y = np.asarray(values, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if np.sum(m) < 3:
        return np.nan, np.nan
    rho, pval = spearmanr(x[m], y[m], nan_policy="omit")
    return float(rho), float(pval)

