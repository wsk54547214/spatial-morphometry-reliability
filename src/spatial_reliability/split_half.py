"""Within-slide random and PC1 spatial split-half reliability methods."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from .metrics import subset_summary_median


def pc1_spatial_partition(coords: np.ndarray) -> np.ndarray:
    """Assign fields into two equal halves (0/1) along coordinate PC1.

    Uses a deterministic sign convention (max-abs loading positive) so the
    canonical partition is reproducible across platforms.
    """
    xy = np.asarray(coords, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("coords must have shape (n_fields, 2)")
    centered = xy - xy.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    axis = vt[0]
    if abs(axis[1]) > abs(axis[0]):
        if axis[1] < 0:
            axis = -axis
    elif axis[0] < 0:
        axis = -axis
    proj = centered @ axis
    order = np.argsort(proj, kind="mergesort")
    labels = np.zeros(xy.shape[0], dtype=int)
    labels[order[xy.shape[0] // 2 :]] = 1
    return labels


def random_split_halves(
    field_values: np.ndarray,
    n_repeats: int = 10,
    seed: int = 20261220,
) -> tuple[np.ndarray, np.ndarray]:
    """Return paired random half summaries (h1, h2) over n_repeats splits."""
    vals = np.asarray(field_values, dtype=float)
    n = vals.size
    half = n // 2
    rng = np.random.default_rng(seed)
    h1 = np.empty(n_repeats, dtype=float)
    h2 = np.empty(n_repeats, dtype=float)
    for r in range(n_repeats):
        perm = rng.permutation(n)
        h1[r] = subset_summary_median(vals[perm[:half]])
        h2[r] = subset_summary_median(vals[perm[half : 2 * half]])
    return h1, h2


def pc1_split_halves(
    field_values: np.ndarray, coords: np.ndarray
) -> tuple[float, float]:
    """Return fixed PC1 spatial split-half summaries (h1, h2)."""
    vals = np.asarray(field_values, dtype=float)
    labels = pc1_spatial_partition(coords)
    return (
        subset_summary_median(vals[labels == 0]),
        subset_summary_median(vals[labels == 1]),
    )


def percentile_rank_drift(half1: np.ndarray, half2: np.ndarray) -> np.ndarray:
    """Return per-patient absolute percentile-rank drift (0-100 scale).

    Matches the frozen U1 definition using average-tie ranks converted to
    percentiles ``100 * (rank - 1) / (n - 1)`` across independent patients.
    """
    h1 = np.asarray(half1, dtype=float)
    h2 = np.asarray(half2, dtype=float)
    if h1.shape != h2.shape:
        raise ValueError("half1 and half2 must have identical shape")
    m = np.isfinite(h1) & np.isfinite(h2)
    out = np.full(h1.shape, np.nan, dtype=float)
    n_valid = int(m.sum())
    if n_valid <= 1:
        if n_valid == 1:
            out[m] = 0.0
        return out
    r1 = 100.0 * (rankdata(h1[m], method="average") - 1.0) / (n_valid - 1.0)
    r2 = 100.0 * (rankdata(h2[m], method="average") - 1.0) / (n_valid - 1.0)
    out[m] = np.abs(r1 - r2)
    return out


def equal_budget_region_contrast(
    field_values: np.ndarray,
    coords: np.ndarray,
    budget_per_half: int = 64,
    n_repeats: int = 100,
    seed: int = 20261220,
) -> dict[str, float]:
    """Compare cross-region vs within-region |Delta Y| at identical budget."""
    vals = np.asarray(field_values, dtype=float)
    labels = pc1_spatial_partition(coords)
    g0 = np.where(labels == 0)[0]
    g1 = np.where(labels == 1)[0]
    if min(g0.size, g1.size) < 2 * budget_per_half:
        raise ValueError("Not enough fields per PC1 half for requested budget.")
    rng = np.random.default_rng(seed)
    within = np.empty(n_repeats, dtype=float)
    cross = np.empty(n_repeats, dtype=float)
    for r in range(n_repeats):
        s0 = rng.choice(g0, size=2 * budget_per_half, replace=False)
        s1 = rng.choice(g1, size=2 * budget_per_half, replace=False)
        a0 = subset_summary_median(vals[s0[:budget_per_half]])
        a1 = subset_summary_median(vals[s0[budget_per_half:]])
        b0 = subset_summary_median(vals[s1[:budget_per_half]])
        b1 = subset_summary_median(vals[s1[budget_per_half:]])
        within[r] = 0.5 * (abs(a0 - a1) + abs(b0 - b1))
        cross[r] = 0.25 * (
            abs(a0 - b0) + abs(a0 - b1) + abs(a1 - b0) + abs(a1 - b1)
        )
    return {
        "within_mad": float(np.mean(within)),
        "cross_mad": float(np.mean(cross)),
        "extra_mad": float(np.mean(cross - within)),
    }
