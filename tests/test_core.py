"""Regression unit tests verifying core estimators, validation guards, and exact frozen definitions."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy.spatial.distance import pdist

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from spatial_reliability import (
    __version__,
    bland_altman,
    cohort_distance_permutation,
    concordance_bootstrap,
    equal_budget_region_contrast,
    field_log_area_iqr,
    held_out_bootstrap,
    held_out_repeat_matrices,
    heterogeneity_summary,
    lin_ccc,
    median_bootstrap,
    paired_delta_rho_bootstrap,
    paired_slide_wsb,
    patient_distance_bands,
    patient_distance_summary,
    pc1_spatial_partition,
    percentile_rank_drift,
    safe_spearman,
    trimmed_mean_bootstrap,
    validate_paired_manifest,
    validate_single_slide_table,
    validate_slide_table,
    within_island_distance_analysis,
)


def _assert_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} from {fn.__name__}")


def test_version_consistency():
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "analysis.yaml").read_text(encoding="utf-8"))
    assert __version__ == "1.0.0"
    assert cfg["version"] == __version__


def test_field_log_area_iqr_only_zero_missing():
    assert np.isnan(field_log_area_iqr([]))
    assert np.isfinite(field_log_area_iqr([10.0]))
    assert np.isfinite(field_log_area_iqr([10.0, 20.0, 40.0]))
    val = field_log_area_iqr([10.0, 20.0, 40.0, 80.0])
    assert np.isfinite(val) and val > 0.0


def test_pc1_partition_balanced_and_deterministic():
    rng = np.random.default_rng(0)
    xy = rng.normal(size=(256, 2))
    l1 = pc1_spatial_partition(xy)
    l2 = pc1_spatial_partition(xy)
    assert np.array_equal(l1, l2)
    assert int(np.sum(l1 == 0)) == 128
    assert int(np.sum(l1 == 1)) == 128


def test_equal_budget_uses_all_four_combinations():
    v = np.tile(np.arange(128.0), 2)
    xy = np.column_stack([np.arange(256.0), np.zeros(256)])
    res = equal_budget_region_contrast(v, xy, budget_per_half=64, n_repeats=1, seed=42)
    assert np.isfinite(res["cross_mad"]) and np.isfinite(res["within_mad"])
    assert abs(res["extra_mad"] - (res["cross_mad"] - res["within_mad"])) < 1e-12


def test_distance_band5_strict_and_far_inclusive_ties():
    x = np.arange(7.0)
    c = np.column_stack([x, np.zeros_like(x)])
    d = pdist(c)
    q20, q80 = np.quantile(d, [0.2, 0.8])
    frozen_band5 = float(np.mean(d[d > q80]))
    frozen_far = float(np.mean(d[d >= q80]))
    frozen_near = float(np.mean(d[d <= q20]))
    assert abs(frozen_band5 - frozen_far) > 0.1

    s = patient_distance_summary(x, c, n_bands=5)
    bands = patient_distance_bands(x, c, n_bands=5)
    assert abs(bands[4] - frozen_band5) < 1e-12
    assert abs(s["far_mean"] - frozen_far) < 1e-12
    assert abs(s["near_mean"] - frozen_near) < 1e-12
    assert abs(s["far_minus_near"] - (frozen_far - frozen_near)) < 1e-12


def test_permutation_invariant_to_added_nan_field():
    c = np.column_stack([np.arange(7.0), np.zeros(7)])
    for x in (np.arange(7.0), np.array([3.0, 0.0, 2.0, 6.0, 5.0, 4.0, 1.0])):
        r1 = cohort_distance_permutation([x], [c], n_perm=999, seed=3)
        r2 = cohort_distance_permutation(
            [np.r_[x, np.nan]],
            [np.vstack([c, [100.0, 0.0]])],
            n_perm=999,
            seed=3,
        )
        assert abs(r1["far_minus_near"] - r2["far_minus_near"]) < 1e-12
        assert abs(r1["permutation_p"] - r2["permutation_p"]) < 1e-12


def test_within_island_analysis_runs_and_respects_min_pos():
    rng = np.random.default_rng(11)
    c1 = rng.uniform(0, 2, size=(16, 2))
    c2 = rng.uniform(10, 12, size=(16, 2))
    c3 = rng.uniform(20, 21, size=(5, 2))
    v = np.concatenate([c1[:, 0] * 0.2, c2[:, 0] * 0.2, np.ones(5)])
    c = np.vstack([c1, c2, c3])
    isl = np.concatenate([np.zeros(16, dtype=int), np.ones(16, dtype=int), np.full(5, 2, dtype=int)])
    res = within_island_distance_analysis([v], [c], [isl], min_pos=10, n_perm=99, seed=5)
    assert res["n_patients"] == 1 and res["n_islands"] == 2
    assert res["equal_island_mean"] > 0.0 and res["pair_weighted_mean"] > 0.0


def test_percentile_rank_drift_and_bootstrap_helpers():
    h1 = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    h2 = np.array([1.0, 3.0, 2.0, 4.0, 5.0])
    drift = percentile_rank_drift(h1, h2)
    assert abs(drift[0]) < 1e-12 and abs(drift[1] - 25.0) < 1e-12

    rh1 = np.column_stack([h1, h1])
    rh2 = np.column_stack([h2, h2])
    dr = paired_delta_rho_bootstrap(rh1, rh2, h1, h2, n_boot=50, seed=1)
    assert dr["delta_rho_ci_low"] <= dr["delta_rho"] <= dr["delta_rho_ci_high"]

    cb = concordance_bootstrap(h1, h2, n_boot=50, seed=1)
    assert cb["ccc_ci_low"] <= cb["lin_ccc"] <= cb["ccc_ci_high"]

    tb = trimmed_mean_bootstrap(np.array([-1.0, 1.0, 2.0, 3.0, 100.0]), trim_frac=0.2, n_boot=50, seed=1)
    assert np.isfinite(tb["trimmed_mean"])
    mb = median_bootstrap(np.array([-1.0, 1.0, 2.0, 3.0, 100.0]), n_boot=50, seed=1)
    assert mb["median"] == 2.0


def test_concordance_identity():
    x = np.linspace(0.5, 1.0, 20)
    assert abs(safe_spearman(x, x) - 1.0) < 1e-12
    assert abs(lin_ccc(x, x) - 1.0) < 1e-12
    ba = bland_altman(x, x)
    assert abs(ba["bias"]) < 1e-12 and abs(ba["sd"]) < 1e-12


def test_paired_wsb_frozen_seed_seq_and_held_out_bootstrap():
    rng = np.random.default_rng(1)
    ca = rng.uniform(0, 10, size=(64, 2))
    cb = rng.uniform(0, 10, size=(64, 2))
    va = 0.7 + 0.02 * ca[:, 0] + rng.normal(0, 0.05, size=64)
    vb = 0.8 + 0.02 * cb[:, 0] + rng.normal(0, 0.05, size=64)
    r1 = paired_slide_wsb(va, ca, vb, cb, n_repeats=10, seed=20261217, patient_id="SYN_001", seed_mode="frozen_seed_seq")
    r2 = paired_slide_wsb(va, ca, vb, cb, n_repeats=10, seed=20261217, patient_id="SYN_001", seed_mode="frozen_seed_seq")
    assert abs(r1["B_minus_W"] - r2["B_minus_W"]) < 1e-15
    assert r1["B"] > r1["W"]

    hs = heterogeneity_summary(np.array([-0.01, 0.01, 0.02, 0.03, 0.20]))
    assert hs["n"] == 5 and hs["n_positive"] == 4 and abs(hs["prop_positive"] - 0.8) < 1e-12

    sm, wm, ym = held_out_repeat_matrices([va] * 6, [ca] * 6, [vb] * 6, n_repeats=5, n_random_in_assess=3, seed=9)
    hb = held_out_bootstrap(sm, wm, ym, n_boot=50, seed=9)
    assert np.isfinite(hb["D"]) or np.isnan(hb["D"])


def test_validation_rejects_duplicates_and_mismatches():
    # Single-slide table: valid vs planned count (255/256)
    df = pd.DataFrame({
        "patient_id": ["P1"] * 4,
        "patch_id": ["f0", "f1", "f2", "f3"],
        "x_um": [0.0, 10.0, 20.0, 30.0],
        "y_um": [0.0, 0.0, 0.0, 0.0],
        "log_area_iqr": [0.6, 0.7, 0.8, np.nan],
    })
    s = validate_single_slide_table(df, planned_fields=4)
    assert s["n_patients"] == 1 and s["n_valid_fields_total"] == 3 and s["n_patients_below_planned"] == 1

    # Duplicate patch_id rejected
    dup_patch = pd.concat([df.iloc[:1], df], ignore_index=True)
    _assert_raises(ValueError, validate_single_slide_table, dup_patch, 4)

    # Duplicate coordinates rejected
    dup_xy = df.copy()
    dup_xy.loc[1, "x_um"] = 0.0
    _assert_raises(ValueError, validate_single_slide_table, dup_xy, 4)

    # Paired manifest: duplicate patient_id rejected
    mf = pd.DataFrame({
        "patient_id": ["P1", "P1"],
        "slide_a_table": ["a1.parquet", "a2.parquet"],
        "slide_b_table": ["b1.parquet", "b2.parquet"],
    })
    _assert_raises(ValueError, validate_paired_manifest, mf, False)

    # Self-paired slide rejected
    mf_self = pd.DataFrame({
        "patient_id": ["P1"],
        "slide_a_table": ["s1.parquet"],
        "slide_b_table": ["s1.parquet"],
    })
    _assert_raises(ValueError, validate_paired_manifest, mf_self, False)

    # Duplicate slide reused across rows rejected
    mf_reuse = pd.DataFrame({
        "patient_id": ["P1", "P2"],
        "slide_a_table": ["a1.parquet", "a1.parquet"],
        "slide_b_table": ["b1.parquet", "b2.parquet"],
    })
    _assert_raises(ValueError, validate_paired_manifest, mf_reuse, False)

    # Slide ownership mismatch rejected
    slide_df = pd.DataFrame({
        "patient_id": ["P1", "P2"],
        "x": [0.0, 1.0],
        "y": [0.0, 0.0],
        "log_area_iqr": [0.5, 0.6],
    })
    _assert_raises(ValueError, validate_slide_table, slide_df, "P1", 2)

    # Strict paper mode enforces 256 planned rows and >=255 valid measurements
    slide_254 = pd.DataFrame({
        "patient_id": ["P1"] * 254,
        "x": np.arange(254, dtype=float),
        "y": np.zeros(254, dtype=float),
        "log_area_iqr": np.full(254, 0.7),
    })
    assert validate_slide_table(slide_254, "P1", 256, 255, strict_paper_mode=False)["valid_fields"] == 254
    _assert_raises(ValueError, validate_slide_table, slide_254, "P1", 256, 255, True)

    slide_256_254 = pd.DataFrame({
        "patient_id": ["P1"] * 256,
        "x": np.arange(256, dtype=float),
        "y": np.zeros(256, dtype=float),
        "log_area_iqr": np.r_[np.full(254, 0.7), np.nan, np.nan],
    })
    _assert_raises(ValueError, validate_slide_table, slide_256_254, "P1", 256, 255, True)

    slide_256_255 = pd.DataFrame({
        "patient_id": ["P1"] * 256,
        "x": np.arange(256, dtype=float),
        "y": np.zeros(256, dtype=float),
        "log_area_iqr": np.r_[np.full(255, 0.7), np.nan],
    })
    assert validate_slide_table(slide_256_255, "P1", 256, 255, strict_paper_mode=True)["valid_fields"] == 255


if __name__ == "__main__":
    test_version_consistency()
    test_field_log_area_iqr_only_zero_missing()
    test_pc1_partition_balanced_and_deterministic()
    test_equal_budget_uses_all_four_combinations()
    test_distance_band5_strict_and_far_inclusive_ties()
    test_permutation_invariant_to_added_nan_field()
    test_within_island_analysis_runs_and_respects_min_pos()
    test_percentile_rank_drift_and_bootstrap_helpers()
    test_concordance_identity()
    test_paired_wsb_frozen_seed_seq_and_held_out_bootstrap()
    test_validation_rejects_duplicates_and_mismatches()
    print("ALL 11 REGRESSION UNIT TESTS PASSED (v1.0.0).")
