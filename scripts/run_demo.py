"""End-to-end synthetic demonstration (DEMO ONLY — NOT study data)."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spatial_reliability import (
    bland_altman,
    cohort_distance_permutation,
    equal_budget_region_contrast,
    held_out_association,
    heterogeneity_summary,
    lin_ccc,
    paired_slide_wsb,
    patient_mean_bootstrap,
    pc1_split_halves,
    random_split_halves,
    safe_spearman,
)


def make_synthetic_cohort(n_patients: int = 30, n_fields: int = 256, seed: int = 42):
    """Generate synthetic field coords and spatially graded y_ij for demo only."""
    rng = np.random.default_rng(seed)
    a_vals, a_coords, b_vals, b_coords = [], [], [], []
    for _ in range(n_patients):
        base = rng.normal(0.78, 0.10)
        slope = rng.normal(0.055, 0.025)
        ca = rng.uniform(-6.0, 6.0, size=(n_fields, 2))
        cb = rng.uniform(-5.0, 5.0, size=(n_fields, 2))
        va = base + slope * (ca[:, 0] / 6.0) + rng.normal(0.0, 0.09, size=n_fields)
        slide_shift = rng.normal(0.0, 0.032)
        vb = (base + slide_shift) + slope * (cb[:, 0] / 5.0) + rng.normal(0.0, 0.09, size=n_fields)
        a_vals.append(va); a_coords.append(ca)
        b_vals.append(vb); b_coords.append(cb)
    return a_vals, a_coords, b_vals, b_coords


def main() -> None:
    print("=== spatial-morphometry-reliability SYNTHETIC DEMO (NOT study data) ===")
    a_vals, a_coords, b_vals, b_coords = make_synthetic_cohort()

    # 1. Within-slide random vs PC1 split-half (exact frozen aggregation order:
    #    compute Spearman across patients per repeat r, THEN average across repeats!)
    n_rep = 10
    rng_split = np.random.default_rng(20261220)
    r1_mat = np.empty((len(a_vals), n_rep), dtype=float)
    r2_mat = np.empty((len(a_vals), n_rep), dtype=float)
    p1_list, p2_list = [], []
    for i, (v, c) in enumerate(zip(a_vals, a_coords)):
        seed_i = int(rng_split.integers(0, 2**31 - 1))
        h1, h2 = random_split_halves(v, n_repeats=n_rep, seed=seed_i)
        r1_mat[i, :] = h1
        r2_mat[i, :] = h2
        s1, s2 = pc1_split_halves(v, c)
        p1_list.append(s1); p2_list.append(s2)
    rho_rand = float(np.mean([safe_spearman(r1_mat[:, r], r2_mat[:, r]) for r in range(n_rep)]))
    rho_pc1 = safe_spearman(p1_list, p2_list)
    print(f"[1] Within-slide: rho_random={rho_rand:.3f}, rho_PC1={rho_pc1:.3f}, delta_rho={rho_rand - rho_pc1:.3f}")

    # 2. Equal-budget 64 vs 64 contrast
    eb = [equal_budget_region_contrast(v, c, budget_per_half=64, n_repeats=20, seed=2)["extra_mad"] for v, c in zip(a_vals, a_coords)]
    print(f"[2] 64-vs-64 extra |Delta Y|: {patient_mean_bootstrap(eb, n_boot=1000)}")

    # 3. Distance bands + permutation
    dist = cohort_distance_permutation(a_vals, a_coords, n_bands=5, n_perm=99, seed=3)
    print(f"[3] Distance bands far-near={dist['far_minus_near']:.4f}, perm_P={dist['permutation_p']:.3f}")

    # 4. Paired-slide W/S/B + heterogeneity
    wsb = [paired_slide_wsb(va, ca, vb, cb, n_repeats=20, seed=4) for va, ca, vb, cb in zip(a_vals, a_coords, b_vals, b_coords)]
    bw = np.array([x["B_minus_W"] for x in wsb])
    print(f"[4] Cross-slide B-W bootstrap: {patient_mean_bootstrap(bw, n_boot=1000)}")
    print(f"    Heterogeneity: {heterogeneity_summary(bw)}")

    # 5. Full-slide concordance + Bland-Altman
    ya = np.array([np.median(v) for v in a_vals])
    yb = np.array([np.median(v) for v in b_vals])
    print(f"[5] Full-slide: rho={safe_spearman(ya, yb):.3f}, CCC={lin_ccc(ya, yb):.3f}, BA={bland_altman(ya, yb)}")

    # 6. Held-out association
    ho = held_out_association(a_vals, a_coords, b_vals, n_repeats=15, n_random_in_assess=5, seed=5)
    print(f"[6] Held-out association: {ho}")
    print("DEMO COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
