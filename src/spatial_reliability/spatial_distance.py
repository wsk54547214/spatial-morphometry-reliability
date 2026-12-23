"""Continuous pairwise spatial distance quantile band and within-island analyses."""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist


def _filter_valid(field_values: np.ndarray, coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vals = np.asarray(field_values, dtype=float)
    xy = np.asarray(coords, dtype=float)
    m = np.isfinite(vals) & np.all(np.isfinite(xy), axis=1)
    return vals[m], xy[m]


def patient_distance_summary(
    field_values: np.ndarray,
    coords: np.ndarray,
    n_bands: int = 5,
) -> dict[str, object]:
    """Compute descriptive quantile bands and primary far-vs-near contrast.

    Matches the frozen P2 definitions:
    - Descriptive bands use ``np.digitize(d, edges, right=True)`` so band 1 is
      ``d <= q20`` and the last band (band 5) is strictly ``d > q80``.
    - The primary contrast uses inclusive endpoints: ``near = d <= q20`` and
      ``far = d >= q80``.
    """
    vals, xy = _filter_valid(field_values, coords)
    if vals.size < 3:
        return {
            "band_means": np.full(n_bands, np.nan, dtype=float),
            "near_mean": float("nan"),
            "far_mean": float("nan"),
            "far_minus_near": float("nan"),
            "n_valid": int(vals.size),
            "n_pairs": 0,
        }
    d = pdist(xy, metric="euclidean")
    dy = pdist(vals[:, None], metric="cityblock")
    edges = np.quantile(d, np.linspace(0.0, 1.0, n_bands + 1)[1:-1])
    band_idx = np.digitize(d, edges, right=True)
    band_means = np.array(
        [float(np.mean(dy[band_idx == b])) if np.any(band_idx == b) else float("nan") for b in range(n_bands)],
        dtype=float,
    )
    near = d <= edges[0]
    far = d >= edges[-1]
    near_mean = float(np.mean(dy[near])) if np.any(near) else float("nan")
    far_mean = float(np.mean(dy[far])) if np.any(far) else float("nan")
    return {
        "band_means": band_means,
        "near_mean": near_mean,
        "far_mean": far_mean,
        "far_minus_near": far_mean - near_mean,
        "n_valid": int(vals.size),
        "n_pairs": int(d.size),
    }


def patient_distance_bands(
    field_values: np.ndarray,
    coords: np.ndarray,
    n_bands: int = 5,
) -> np.ndarray:
    """Return descriptive mean pairwise |Delta y| across distance quantile bands.

    Uses ``np.digitize(d, edges, right=True)`` so the fifth band is strictly
    ``d > q80`` (separated from the inclusive ``d >= q80`` primary contrast).
    """
    return np.asarray(patient_distance_summary(field_values, coords, n_bands)["band_means"], dtype=float)


def cohort_distance_permutation(
    patients_values: list[np.ndarray],
    patients_coords: list[np.ndarray],
    n_bands: int = 5,
    n_perm: int = 999,
    seed: int = 20261220,
) -> dict[str, object]:
    """Compute cohort distance-band means and within-patient permutation P value.

    Invalid/NaN positions are filtered *before* permutation so valid spatial
    coordinates remain fixed across all permutations.
    """
    filtered = [_filter_valid(v, c) for v, c in zip(patients_values, patients_coords)]
    summaries = [patient_distance_summary(v, c, n_bands) for v, c in filtered]
    band_mat = np.vstack([np.asarray(s["band_means"], dtype=float) for s in summaries])
    obs_means = np.nanmean(band_mat, axis=0)
    obs_patient_diffs = np.array([float(s["far_minus_near"]) for s in summaries], dtype=float)
    obs_diff = float(np.nanmean(obs_patient_diffs))

    # Precompute fixed pair indices and near/far masks per patient
    prepared = []
    for v, c in filtered:
        if v.size < 3:
            continue
        iu0, iu1 = np.triu_indices(v.size, 1)
        d = np.sqrt((c[iu0, 0] - c[iu1, 0]) ** 2 + (c[iu0, 1] - c[iu1, 1]) ** 2)
        edges = np.quantile(d, np.linspace(0.0, 1.0, n_bands + 1)[1:-1])
        near = d <= edges[0]
        far = d >= edges[-1]
        if np.any(near) and np.any(far):
            prepared.append((v, iu0[near], iu1[near], iu0[far], iu1[far]))

    rng = np.random.default_rng(seed)
    null_diffs = np.empty(n_perm, dtype=float)
    if prepared:
        acc = np.zeros((len(prepared), n_perm), dtype=float)
        for pi, (v, ni, nj, fi, fj) in enumerate(prepared):
            perms = rng.permuted(np.tile(v, (n_perm, 1)), axis=1)
            near_p = np.abs(perms[:, ni] - perms[:, nj]).mean(axis=1)
            far_p = np.abs(perms[:, fi] - perms[:, fj]).mean(axis=1)
            acc[pi] = far_p - near_p
        null_diffs = np.nanmean(acc, axis=0)
    else:
        null_diffs[:] = float("nan")

    p_val = float((1 + np.sum(np.abs(null_diffs) >= abs(obs_diff))) / (1 + n_perm))
    return {
        "band_means": obs_means,
        "far_minus_near": obs_diff,
        "patient_far_minus_near": obs_patient_diffs,
        "permutation_p": p_val,
    }


def within_island_distance_analysis(
    patients_values: list[np.ndarray],
    patients_coords: list[np.ndarray],
    patients_islands: list[np.ndarray],
    min_pos: int = 10,
    n_bands: int = 5,
    n_perm: int = 999,
    seed: int = 20261218,
) -> dict[str, object]:
    """Within-tissue-island distance bands and permutations (frozen P2-B rule).

    Distance quantile bands are built strictly inside each connected tissue
    component with at least ``min_pos`` valid positions, and values are permuted
    only within that island. Returns both equal-island and pair-weighted
    patient-level summaries and cohort permutation P values.
    """
    rng = np.random.default_rng(seed)
    eq_obs, pw_obs = [], []
    eq_perms, pw_perms = [], []
    band_eq_rows = []
    n_islands_total = 0

    for vals_raw, coords_raw, isl_raw in zip(patients_values, patients_coords, patients_islands):
        vals = np.asarray(vals_raw, dtype=float)
        xy = np.asarray(coords_raw, dtype=float)
        isl = np.asarray(isl_raw)
        valid = np.isfinite(vals) & np.all(np.isfinite(xy), axis=1) & np.isfinite(isl.astype(float, copy=False))
        if int(valid.sum()) < min_pos:
            continue
        island_results = []
        for comp in np.unique(isl[valid]):
            m = valid & (isl == comp)
            if int(m.sum()) < min_pos:
                continue
            vc = vals[m]
            cc = xy[m]
            iu0, iu1 = np.triu_indices(vc.size, 1)
            dist = np.sqrt((cc[iu0, 0] - cc[iu1, 0]) ** 2 + (cc[iu0, 1] - cc[iu1, 1]) ** 2)
            ad = np.abs(vc[iu0] - vc[iu1])
            edges = np.quantile(dist, np.linspace(0.0, 1.0, n_bands + 1)[1:-1])
            near = dist <= edges[0]
            far = dist >= edges[-1]
            if not np.any(near) or not np.any(far):
                continue
            primary = float(ad[far].mean() - ad[near].mean())
            band = np.digitize(dist, edges, right=True)
            bmeans = np.array(
                [float(ad[band == b].mean()) if np.any(band == b) else float("nan") for b in range(n_bands)],
                dtype=float,
            )
            perms = rng.permuted(np.tile(vc, (n_perm, 1)), axis=1)
            np_ = np.abs(perms[:, iu0[near]] - perms[:, iu1[near]]).mean(axis=1)
            fp_ = np.abs(perms[:, iu0[far]] - perms[:, iu1[far]]).mean(axis=1)
            island_results.append((primary, float(dist.size), fp_ - np_, bmeans))
            n_islands_total += 1

        if not island_results:
            continue
        prim = np.array([r[0] for r in island_results], dtype=float)
        w = np.array([r[1] for r in island_results], dtype=float)
        pmat = np.array([r[2] for r in island_results], dtype=float)
        bmat = np.array([r[3] for r in island_results], dtype=float)
        eq_obs.append(float(prim.mean()))
        pw_obs.append(float((prim * w).sum() / w.sum()))
        eq_perms.append(pmat.mean(axis=0))
        pw_perms.append((pmat * w[:, None]).sum(axis=0) / w.sum())
        band_eq_rows.append(np.nanmean(bmat, axis=0))

    eq_arr = np.asarray(eq_obs, dtype=float)
    pw_arr = np.asarray(pw_obs, dtype=float)
    eq_mean = float(np.mean(eq_arr)) if eq_arr.size else float("nan")
    pw_mean = float(np.mean(pw_arr)) if pw_arr.size else float("nan")
    eq_null = np.mean(np.vstack(eq_perms), axis=0) if eq_perms else np.full(n_perm, np.nan)
    pw_null = np.mean(np.vstack(pw_perms), axis=0) if pw_perms else np.full(n_perm, np.nan)
    band_means = np.nanmean(np.vstack(band_eq_rows), axis=0) if band_eq_rows else np.full(n_bands, np.nan)
    return {
        "n_patients": int(eq_arr.size),
        "n_islands": int(n_islands_total),
        "equal_island_mean": eq_mean,
        "equal_island_perm_p": float((1 + np.sum(np.abs(eq_null) >= abs(eq_mean))) / (1 + n_perm)),
        "pair_weighted_mean": pw_mean,
        "pair_weighted_perm_p": float((1 + np.sum(np.abs(pw_null) >= abs(pw_mean))) / (1 + n_perm)),
        "patient_equal_island": eq_arr,
        "patient_pair_weighted": pw_arr,
        "band_means_equal_island": band_means,
    }
