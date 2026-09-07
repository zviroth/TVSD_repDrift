import numpy as np

def holm_bonferroni_correction(p_values, alpha=0.05, n_tests=6):
    """
    Holm-Bonferroni correction with fixed total number of tests (N).
    Returns:
      reject (bool array),
      adjusted_alpha_per_rank (array),
      order (sorted index array)
    """
    p = np.asarray(p_values, dtype=float)
    valid = np.isfinite(p)
    reject = np.zeros_like(p, dtype=bool)
    adjusted_alpha_per_rank = np.full_like(p, np.nan, dtype=float)

    if np.sum(valid) == 0:
        return reject, adjusted_alpha_per_rank, np.array([], dtype=int)

    order = np.argsort(p[valid])
    valid_idx = np.where(valid)[0][order]

    # Assign Holm thresholds to all valid tests (for plotting/reporting).
    for rank, idx in enumerate(valid_idx):
        adjusted_alpha_per_rank[idx] = alpha / (n_tests - rank)

    # Step-down rejection decision.
    for idx in valid_idx:
        thresh = adjusted_alpha_per_rank[idx]
        if p[idx] <= thresh:
            reject[idx] = True
        else:
            # once one fails in step-down, all later are non-significant
            break

    return reject, adjusted_alpha_per_rank, valid_idx
