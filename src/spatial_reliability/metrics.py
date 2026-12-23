"""Core nuclear area dispersion and concordance metrics."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def field_log_area_iqr(nuclear_areas: np.ndarray) -> float:
    """Compute field-level nuclear area dispersion: IQR_k(ln A_ijk)."""
    areas = np.asarray(nuclear_areas, dtype=float)
    areas = areas[np.isfinite(areas) & (areas > 0)]
    if areas.size == 0:
        return float("nan")
    ln_a = np.log(areas)
    return float(np.percentile(ln_a, 75) - np.percentile(ln_a, 25))


def subset_summary_median(field_values: np.ndarray) -> float:
    """Compute subset-level summary: Y_i(H) = median_{j in H}(y_ij)."""
    vals = np.asarray(field_values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan")
    return float(np.median(vals))


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation ignoring paired NaNs."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan")
    return float(spearmanr(x[m], y[m]).statistic)


def lin_ccc(x: np.ndarray, y: np.ndarray) -> float:
    """Lin's concordance correlation coefficient (CCC)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 3:
        return float("nan")
    mx, my = float(np.mean(x)), float(np.mean(y))
    vx, vy = float(np.var(x, ddof=1)), float(np.var(y, ddof=1))
    cov = float(np.cov(x, y, ddof=1)[0, 1])
    denom = vx + vy + (mx - my) ** 2
    return float("nan") if denom == 0 else float(2.0 * cov / denom)


def bland_altman(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Bland-Altman mean bias, SD, and 95% limits of agreement (A - B)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    diff = a[m] - b[m]
    bias = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    return {
        "n": int(diff.size),
        "bias": bias,
        "sd": sd,
        "loa_low": bias - 1.96 * sd,
        "loa_high": bias + 1.96 * sd,
        "mean_abs_diff": float(np.mean(np.abs(diff))),
        "median_abs_diff": float(np.median(np.abs(diff))),
    }
