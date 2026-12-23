"""Patient-level bootstrap inference (patient is the unit of inference)."""
from __future__ import annotations

import numpy as np
from .metrics import lin_ccc, safe_spearman


def patient_mean_bootstrap(
    values: np.ndarray,
    n_boot: int = 5000,
    seed: int = 20261220,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Percentile bootstrap CI for the mean across independent patients."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.mean(x[idx], axis=1)
    return {
        "n": int(n),
        "mean": float(np.mean(x)),
        "ci_low": float(np.percentile(boots, 100.0 * alpha / 2.0)),
        "ci_high": float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0))),
    }


def trimmed_mean_bootstrap(
    values: np.ndarray,
    trim_frac: float = 0.10,
    n_boot: int = 5000,
    seed: int = 20261220,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Percentile bootstrap CI for the symmetric trimmed mean."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    k = int(np.floor(n * trim_frac))
    def _trim(arr: np.ndarray) -> float:
        s = np.sort(arr)
        return float(np.mean(s[k : n - k])) if n > 2 * k else float(np.mean(s))
    rng = np.random.default_rng(seed)
    boots = np.array([_trim(x[rng.integers(0, n, size=n)]) for _ in range(n_boot)], dtype=float)
    return {
        "n": int(n),
        "trimmed_mean": _trim(x),
        "ci_low": float(np.percentile(boots, 100.0 * alpha / 2.0)),
        "ci_high": float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0))),
    }


def median_bootstrap(
    values: np.ndarray,
    n_boot: int = 5000,
    seed: int = 20261220,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Percentile bootstrap CI for the sample median across independent patients."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = np.median(x[idx], axis=1)
    return {
        "n": int(n),
        "median": float(np.median(x)),
        "ci_low": float(np.percentile(boots, 100.0 * alpha / 2.0)),
        "ci_high": float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0))),
    }


def paired_delta_rho_bootstrap(
    rand_h1: np.ndarray,
    rand_h2: np.ndarray,
    pc1_h1: np.ndarray,
    pc1_h2: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261220,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Patient-level paired bootstrap for random rho, PC1 rho, and Delta rho.

    ``rand_h1`` and ``rand_h2`` have shape ``(n_patients, n_repeats)``;
    ``pc1_h1`` and ``pc1_h2`` have shape ``(n_patients,)``.
    """
    rh1 = np.asarray(rand_h1, dtype=float)
    rh2 = np.asarray(rand_h2, dtype=float)
    ph1 = np.asarray(pc1_h1, dtype=float)
    ph2 = np.asarray(pc1_h2, dtype=float)
    n_pat, n_rep = rh1.shape
    obs_rand = float(np.mean([safe_spearman(rh1[:, r], rh2[:, r]) for r in range(n_rep)]))
    obs_pc1 = safe_spearman(ph1, ph2)
    obs_delta = obs_rand - obs_pc1

    rng = np.random.default_rng(seed)
    br = np.empty(n_boot, dtype=float)
    bp = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_pat, size=n_pat)
        br[b] = float(np.mean([safe_spearman(rh1[idx, r], rh2[idx, r]) for r in range(n_rep)]))
        bp[b] = safe_spearman(ph1[idx], ph2[idx])
    bd = br - bp
    lo, hi = 100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)
    return {
        "n": int(n_pat),
        "rho_random": obs_rand,
        "rho_random_ci_low": float(np.nanpercentile(br, lo)),
        "rho_random_ci_high": float(np.nanpercentile(br, hi)),
        "rho_pc1": obs_pc1,
        "rho_pc1_ci_low": float(np.nanpercentile(bp, lo)),
        "rho_pc1_ci_high": float(np.nanpercentile(bp, hi)),
        "delta_rho": obs_delta,
        "delta_rho_ci_low": float(np.nanpercentile(bd, lo)),
        "delta_rho_ci_high": float(np.nanpercentile(bd, hi)),
    }


def concordance_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 5000,
    seed: int = 20261220,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Patient-level bootstrap for Spearman rho, Lin's CCC, and mean |A - B|."""
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    m = np.isfinite(xa) & np.isfinite(xb)
    xa, xb = xa[m], xb[m]
    n = xa.size
    rng = np.random.default_rng(seed)
    brho = np.empty(n_boot, dtype=float)
    bccc = np.empty(n_boot, dtype=float)
    bmad = np.empty(n_boot, dtype=float)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        brho[k] = safe_spearman(xa[idx], xb[idx])
        bccc[k] = lin_ccc(xa[idx], xb[idx])
        bmad[k] = float(np.mean(np.abs(xa[idx] - xb[idx])))
    lo, hi = 100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)
    return {
        "n": int(n),
        "spearman_rho": safe_spearman(xa, xb),
        "spearman_ci_low": float(np.nanpercentile(brho, lo)),
        "spearman_ci_high": float(np.nanpercentile(brho, hi)),
        "lin_ccc": lin_ccc(xa, xb),
        "ccc_ci_low": float(np.nanpercentile(bccc, lo)),
        "ccc_ci_high": float(np.nanpercentile(bccc, hi)),
        "mean_abs_diff": float(np.mean(np.abs(xa - xb))),
        "mad_ci_low": float(np.nanpercentile(bmad, lo)),
        "mad_ci_high": float(np.nanpercentile(bmad, hi)),
    }


def held_out_bootstrap(
    s_mat: np.ndarray,
    w_mat: np.ndarray,
    y_ho_mat: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261220,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Patient-level bootstrap for held-out association D = rho_S - rho_W.

    Inputs have shape ``(n_patients, n_repeats)``.
    """
    sm = np.asarray(s_mat, dtype=float)
    wm = np.asarray(w_mat, dtype=float)
    ym = np.asarray(y_ho_mat, dtype=float)
    n_pat, n_rep = sm.shape
    obs_rs = float(np.nanmean([safe_spearman(sm[:, r], ym[:, r]) for r in range(n_rep)]))
    obs_rw = float(np.nanmean([safe_spearman(wm[:, r], ym[:, r]) for r in range(n_rep)]))
    obs_d = obs_rs - obs_rw

    rng = np.random.default_rng(seed)
    brs = np.empty(n_boot, dtype=float)
    brw = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_pat, size=n_pat)
        brs[b] = float(np.nanmean([safe_spearman(sm[idx, r], ym[idx, r]) for r in range(n_rep)]))
        brw[b] = float(np.nanmean([safe_spearman(wm[idx, r], ym[idx, r]) for r in range(n_rep)]))
    bd = brs - brw
    lo, hi = 100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)
    return {
        "n": int(n_pat),
        "rho_S": obs_rs,
        "rho_S_ci_low": float(np.nanpercentile(brs, lo)),
        "rho_S_ci_high": float(np.nanpercentile(brs, hi)),
        "rho_W": obs_rw,
        "rho_W_ci_low": float(np.nanpercentile(brw, lo)),
        "rho_W_ci_high": float(np.nanpercentile(brw, hi)),
        "D": obs_d,
        "D_ci_low": float(np.nanpercentile(bd, lo)),
        "D_ci_high": float(np.nanpercentile(bd, hi)),
    }
