"""Same-patient paired-slide W/S/B and held-out association estimators."""
from __future__ import annotations

import hashlib
import numpy as np
from .metrics import safe_spearman, subset_summary_median
from .split_half import pc1_spatial_partition


def _patient_hash_u64(patient_id: str) -> int:
    return int.from_bytes(hashlib.sha256(str(patient_id).encode("utf-8")).digest()[:8], "little")


def paired_slide_wsb(
    vals_a: np.ndarray,
    coords_a: np.ndarray,
    vals_b: np.ndarray,
    coords_b: np.ndarray,
    n_repeats: int = 100,
    seed: int = 20261220,
    patient_id: str | None = None,
    seed_mode: str = "simple",
    frozen_module: int = 7,
    frozen_cohort_code: int = 3,
) -> dict[str, float]:
    """Compute matched-budget W (random), S (PC1 spatial), and B (cross-slide).

    B averages all four cross-slide half-pair combinations without field-index
    matching across slides A and B.

    When ``seed_mode='frozen_seed_seq'`` and ``patient_id`` is provided, uses
    the exact per-repeat ``SeedSequence([seed, frozen_module, frozen_cohort_code,
    sha256_le64(patient_id), 1|2, r])`` stream for strict replay.
    """
    va = np.asarray(vals_a, dtype=float)
    vb = np.asarray(vals_b, dtype=float)
    ca = np.asarray(coords_a, dtype=float)
    cb = np.asarray(coords_b, dtype=float)

    la = pc1_spatial_partition(ca)
    lb = pc1_spatial_partition(cb)
    s_a = abs(subset_summary_median(va[la == 0]) - subset_summary_median(va[la == 1]))
    s_b = abs(subset_summary_median(vb[lb == 0]) - subset_summary_median(vb[lb == 1]))
    s_val = 0.5 * (s_a + s_b)

    na, nb = va.size, vb.size
    ha, hb = na // 2, nb // 2
    use_frozen = seed_mode == "frozen_seed_seq"
    if use_frozen and patient_id is None:
        raise ValueError("patient_id is required when seed_mode='frozen_seed_seq'.")
    ph = _patient_hash_u64(patient_id) if use_frozen else 0
    rng = None if use_frozen else np.random.default_rng(seed)

    w_rep = np.empty(n_repeats, dtype=float)
    b_rep = np.empty(n_repeats, dtype=float)
    for r in range(n_repeats):
        if use_frozen:
            pa = np.random.default_rng(
                np.random.SeedSequence([seed, frozen_module, frozen_cohort_code, ph, 1, r])
            ).permutation(na)
            pb = np.random.default_rng(
                np.random.SeedSequence([seed, frozen_module, frozen_cohort_code, ph, 2, r])
            ).permutation(nb)
        else:
            pa = rng.permutation(na)
            pb = rng.permutation(nb)
        a0 = subset_summary_median(va[pa[:ha]])
        a1 = subset_summary_median(va[pa[ha : 2 * ha]])
        b0 = subset_summary_median(vb[pb[:hb]])
        b1 = subset_summary_median(vb[pb[hb : 2 * hb]])
        w_rep[r] = 0.5 * (abs(a0 - a1) + abs(b0 - b1))
        b_rep[r] = 0.25 * (abs(a0 - b0) + abs(a0 - b1) + abs(a1 - b0) + abs(a1 - b1))

    w_val = float(np.mean(w_rep))
    b_val = float(np.mean(b_rep))
    return {
        "W": w_val,
        "S": float(s_val),
        "B": b_val,
        "B_minus_W": b_val - w_val,
        "S_minus_W": float(s_val) - w_val,
        "B_minus_S": b_val - float(s_val),
    }


def heterogeneity_summary(values: np.ndarray, trim_frac: float = 0.10) -> dict[str, float]:
    """Summarize right-skewed patient-level differences (mean, trimmed, median, LOO)."""
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    k = int(np.floor(n * trim_frac))
    xs = np.sort(x)
    trimmed = float(np.mean(xs[k : n - k])) if n > 2 * k else float(np.mean(xs))
    loo = np.array([(np.sum(x) - x[i]) / (n - 1) for i in range(n)], dtype=float)
    return {
        "n": int(n),
        "n_positive": int(np.sum(x > 0)),
        "prop_positive": float(np.mean(x > 0)) if n > 0 else float("nan"),
        "mean": float(np.mean(x)),
        "trimmed_mean_10pct": trimmed,
        "median": float(np.median(x)),
        "loo_min": float(np.min(loo)),
        "loo_max": float(np.max(loo)),
    }


def held_out_repeat_matrices(
    slide_a_vals: list[np.ndarray],
    slide_a_coords: list[np.ndarray],
    slide_b_vals: list[np.ndarray],
    n_repeats: int = 100,
    n_random_in_assess: int = 10,
    seed: int = 20261220,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(s_mat, w_mat, y_ho_mat)`` of shape ``(n_patients, n_repeats)``."""
    n_pat = len(slide_a_vals)
    rng = np.random.default_rng(seed)
    s_mat = np.empty((n_pat, n_repeats), dtype=float)
    w_mat = np.empty((n_pat, n_repeats), dtype=float)
    y_ho_mat = np.empty((n_pat, n_repeats), dtype=float)

    for r in range(n_repeats):
        for i in range(n_pat):
            va = np.asarray(slide_a_vals[i], dtype=float)
            ca = np.asarray(slide_a_coords[i], dtype=float)
            vb = np.asarray(slide_b_vals[i], dtype=float)
            lbl = pc1_spatial_partition(ca)
            g0 = np.where(lbl == 0)[0]
            g1 = np.where(lbl == 1)[0]
            p0 = rng.permutation(g0)
            p1 = rng.permutation(g1)
            m0, m1 = p0.size // 2, p1.size // 2
            assess0, ho0 = p0[:m0], p0[m0 : 2 * m0]
            assess1, ho1 = p1[:m1], p1[m1 : 2 * m1]
            s_mat[i, r] = abs(subset_summary_median(va[assess0]) - subset_summary_median(va[assess1]))
            assess_all = np.concatenate([assess0, assess1])
            wr = []
            for _ in range(n_random_in_assess):
                pa = rng.permutation(assess_all)
                hh = pa.size // 2
                wr.append(abs(subset_summary_median(va[pa[:hh]]) - subset_summary_median(va[pa[hh : 2 * hh]])))
            w_mat[i, r] = float(np.mean(wr))
            ho_all = np.concatenate([ho0, ho1])
            y_ho_mat[i, r] = abs(subset_summary_median(va[ho_all]) - subset_summary_median(vb))
    return s_mat, w_mat, y_ho_mat


def held_out_association(
    slide_a_vals: list[np.ndarray],
    slide_a_coords: list[np.ndarray],
    slide_b_vals: list[np.ndarray],
    n_repeats: int = 100,
    n_random_in_assess: int = 10,
    seed: int = 20261220,
) -> dict[str, float]:
    """Disjoint assessment vs held-out cross-slide association (D = rho_S - rho_W)."""
    s_mat, w_mat, y_ho_mat = held_out_repeat_matrices(
        slide_a_vals,
        slide_a_coords,
        slide_b_vals,
        n_repeats=n_repeats,
        n_random_in_assess=n_random_in_assess,
        seed=seed,
    )
    rho_s = [safe_spearman(s_mat[:, r], y_ho_mat[:, r]) for r in range(n_repeats)]
    rho_w = [safe_spearman(w_mat[:, r], y_ho_mat[:, r]) for r in range(n_repeats)]
    rs, rw = float(np.nanmean(rho_s)), float(np.nanmean(rho_w))
    return {"rho_S": rs, "rho_W": rw, "D_rho_S_minus_rho_W": rs - rw}
