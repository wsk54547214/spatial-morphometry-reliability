"""Unified CLI runner for reproducing Paper 1 endpoints from standardized tables.

Reads runtime parameters from ``configs/analysis.yaml`` (override with
``--config``), enforces strict input validation against duplicate patients or
positions, and computes all single-slide and paired-slide endpoints including
held-out association D, trimmed mean, median, positive counts, and patient-level
bootstrap CIs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from spatial_reliability import (  # noqa: E402
    __version__,
    bland_altman,
    cohort_distance_permutation,
    concordance_bootstrap,
    equal_budget_region_contrast,
    held_out_bootstrap,
    held_out_repeat_matrices,
    heterogeneity_summary,
    median_bootstrap,
    paired_delta_rho_bootstrap,
    paired_slide_wsb,
    patient_mean_bootstrap,
    pc1_split_halves,
    percentile_rank_drift,
    random_split_halves,
    subset_summary_median,
    trimmed_mean_bootstrap,
    validate_paired_manifest,
    validate_single_slide_table,
    validate_slide_table,
    within_island_distance_analysis,
)


def _load_table(path: str) -> pd.DataFrame:
    p = Path(path)
    return pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)


def load_config(config_path: str | None) -> dict:
    path = Path(config_path) if config_path else REPO_ROOT / "configs" / "analysis.yaml"
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def analyze_cohort_table(
    df: pd.DataFrame,
    cohort_name: str,
    cfg: dict,
    seed_override: int | None = None,
) -> dict[str, object]:
    """Run validated within-slide split-half, drift, equal-budget, and distance analyses."""
    sampling = cfg["sampling"]
    resamp = cfg["resampling"]
    planned = int(sampling["fields_per_slide_target"])
    val_summary = validate_single_slide_table(df, planned_fields=planned)

    n_random_splits = int(resamp["random_split_repeats"])
    n_eq_repeats = int(resamp["equal_budget_repeats"])
    eq_half = int(sampling["equal_budget_region_half"])
    n_boot = int(resamp["bootstrap_split_half"])
    n_perm = int(resamp["distance_permutations"])
    n_bands = int(cfg["distance_bands"]["n_bands"])
    min_pos_island = int(resamp["within_island_min_positions"])
    seed = int(seed_override if seed_override is not None else resamp["module_seeds"]["split_half"])
    dist_seed = int(seed_override if seed_override is not None else resamp["module_seeds"]["distance"])

    pids = sorted(df["patient_id"].astype(str).unique())
    rh1 = np.empty((len(pids), n_random_splits), dtype=float)
    rh2 = np.empty((len(pids), n_random_splits), dtype=float)
    ph1 = np.empty(len(pids), dtype=float)
    ph2 = np.empty(len(pids), dtype=float)
    vals_list, coords_list, isl_list = [], [], []
    u3_within, u3_cross, u3_extra = [], [], []

    has_islands = {"in_tissue_mask", "comp_rank"}.issubset(df.columns)
    for i, pid in enumerate(pids):
        g = df[df["patient_id"].astype(str) == pid]
        yv = g["log_area_iqr"].to_numpy(float)
        if {"x_um", "y_um"}.issubset(g.columns):
            xy_mm = np.column_stack([g["x_um"].to_numpy(float), g["y_um"].to_numpy(float)]) / 1000.0
        else:
            xy_mm = np.column_stack([
                g["x"].to_numpy(float) * g["mpp_x"].to_numpy(float),
                g["y"].to_numpy(float) * g["mpp_y"].to_numpy(float),
            ]) / 1000.0
        rh1[i], rh2[i] = random_split_halves(yv, n_repeats=n_random_splits, seed=seed + i)
        ph1[i], ph2[i] = pc1_split_halves(yv, xy_mm)
        vals_list.append(yv)
        coords_list.append(xy_mm)
        if has_islands:
            in_t = g["in_tissue_mask"].fillna(False).astype(bool).to_numpy()
            comp = g["comp_rank"].to_numpy(float)
            isl_list.append(np.where(in_t & np.isfinite(comp), comp, np.nan))
        if yv.size >= 4 * eq_half:
            u3 = equal_budget_region_contrast(
                yv, xy_mm, budget_per_half=eq_half, n_repeats=n_eq_repeats, seed=seed + i
            )
            u3_within.append(u3["within_mad"])
            u3_cross.append(u3["cross_mad"])
            u3_extra.append(u3["extra_mad"])

    split_boot = paired_delta_rho_bootstrap(rh1, rh2, ph1, ph2, n_boot=n_boot, seed=seed)
    dist = cohort_distance_permutation(vals_list, coords_list, n_bands=n_bands, n_perm=n_perm, seed=dist_seed)
    d_rand = float(np.mean([np.mean(percentile_rank_drift(rh1[:, r], rh2[:, r])) for r in range(n_random_splits)]))
    d_pc1 = float(np.mean(percentile_rank_drift(ph1, ph2)))
    out: dict[str, object] = {
        "cohort": cohort_name,
        "validation": val_summary,
        "split_half": split_boot,
        "abs_diff": {
            "random_mean": float(np.mean(np.abs(rh1 - rh2))),
            "pc1_mean": float(np.mean(np.abs(ph1 - ph2))),
        },
        "percentile_rank_drift": {
            "random_mean": d_rand,
            "pc1_mean": d_pc1,
            "extra_mean": d_pc1 - d_rand,
        },
        "distance": {
            "reproduction_class": "Permutation test",
            "band_means": [float(x) for x in dist["band_means"]],
            "far_minus_near": float(dist["far_minus_near"]),
            "permutation_p": float(dist["permutation_p"]),
            "n_perm": n_perm,
        },
    }
    if u3_extra:
        out["equal_budget_64"] = {
            "within_mean": float(np.mean(u3_within)),
            "cross_mean": float(np.mean(u3_cross)),
            "extra_mean": float(np.mean(u3_extra)),
            "extra_bootstrap": patient_mean_bootstrap(np.asarray(u3_extra), n_boot=n_boot, seed=seed),
        }
    if has_islands:
        wi = within_island_distance_analysis(
            vals_list, coords_list, isl_list, min_pos=min_pos_island, n_bands=n_bands, n_perm=n_perm, seed=dist_seed
        )
        out["within_island"] = {
            "reproduction_class": "Permutation test",
            "n_patients": int(wi["n_patients"]),
            "n_islands": int(wi["n_islands"]),
            "equal_island_mean": float(wi["equal_island_mean"]),
            "equal_island_perm_p": float(wi["equal_island_perm_p"]),
            "pair_weighted_mean": float(wi["pair_weighted_mean"]),
            "pair_weighted_perm_p": float(wi["pair_weighted_perm_p"]),
        }
    return out


def _resolve_paired_seed_and_code(cfg: dict, paired_cohort: str, seed_override: int | None) -> tuple[int, int]:
    resamp = cfg["resampling"]
    m_seeds = resamp["module_seeds"]
    key = paired_cohort.lower()
    if key == "cptac":
        auto_seed, cohort_code = int(m_seeds["cross_slide_cptac"]), 3
    elif key == "tcga":
        auto_seed, cohort_code = int(m_seeds["cross_slide_tcga"]), 4
    else:
        auto_seed, cohort_code = int(resamp["default_seed"]), 3
    return (int(seed_override) if seed_override is not None else auto_seed), cohort_code


def analyze_paired_slides(
    manifest_df: pd.DataFrame,
    cfg: dict,
    paired_cohort: str = "generic",
    strict_paper: bool = False,
    seed_override: int | None = None,
    seed_mode_override: str | None = None,
) -> dict[str, object]:
    """Run validated paired-slide W/S/B, heterogeneity, concordance, and held-out D."""
    val_manifest = validate_paired_manifest(manifest_df, check_files_exist=True)
    resamp = cfg["resampling"]
    cs_cfg = cfg["cross_slide"]
    planned = int(cfg["sampling"]["fields_per_slide_target"])
    min_valid = int(cfg["sampling"].get("min_valid_fields_strict", 255))
    n_repeats = int(resamp["cross_slide_repeats"])
    n_ho_repeats = int(resamp["held_out_repeats"])
    n_ho_inner = int(resamp["held_out_inner_random_repeats"])
    n_boot = int(resamp["bootstrap_cross_slide"])
    n_boot_ho = int(resamp["bootstrap_held_out"])
    trim_frac = float(cs_cfg["trimmed_mean_fraction"])
    seed, cohort_code = _resolve_paired_seed_and_code(cfg, paired_cohort, seed_override)
    seed_mode = str(seed_mode_override if seed_mode_override is not None else cs_cfg.get("seed_mode", "simple"))

    ws, ss, bs, fa, fb = [], [], [], [], []
    va_list, ca_list, vb_list = [], [], []
    slide_qc = []
    has_pid = "patient_id" in manifest_df.columns
    for i, row in enumerate(manifest_df.itertuples(index=False)):
        pid = str(row.patient_id) if has_pid else None
        da = _load_table(str(row.slide_a_table))
        db = _load_table(str(row.slide_b_table))
        qc_a = validate_slide_table(
            da, expected_patient_id=pid, planned_fields=planned,
            min_valid_fields=min_valid, strict_paper_mode=strict_paper,
        )
        qc_b = validate_slide_table(
            db, expected_patient_id=pid, planned_fields=planned,
            min_valid_fields=min_valid, strict_paper_mode=strict_paper,
        )
        slide_qc.append({"pair_index": i, "slide_a": qc_a, "slide_b": qc_b})

        va, ca = da["log_area_iqr"].to_numpy(float), da[["x", "y"]].to_numpy(float)
        vb, cb = db["log_area_iqr"].to_numpy(float), db[["x", "y"]].to_numpy(float)
        res = paired_slide_wsb(
            va,
            ca,
            vb,
            cb,
            n_repeats=n_repeats,
            seed=seed if seed_mode == "frozen_seed_seq" else seed + i,
            patient_id=pid,
            seed_mode=seed_mode,
            frozen_cohort_code=cohort_code,
        )
        ws.append(res["W"]); ss.append(res["S"]); bs.append(res["B"])
        fa.append(subset_summary_median(va)); fb.append(subset_summary_median(vb))
        va_list.append(va); ca_list.append(ca); vb_list.append(vb)

    ws_a, ss_a, bs_a = np.asarray(ws), np.asarray(ss), np.asarray(bs)
    bw = bs_a - ws_a
    fa_a, fb_a = np.asarray(fa), np.asarray(fb)
    s_mat, w_mat, y_ho_mat = held_out_repeat_matrices(
        va_list, ca_list, vb_list, n_repeats=n_ho_repeats, n_random_in_assess=n_ho_inner, seed=seed
    )
    return {
        "manifest_validation": val_manifest,
        "paired_cohort": paired_cohort,
        "strict_paper_mode": bool(strict_paper),
        "seed_used": int(seed),
        "frozen_cohort_code": int(cohort_code),
        "seed_mode": seed_mode,
        "n_pairs": int(ws_a.size),
        "n_pairs_with_lt_planned_valid": int(
            sum(
                (q["slide_a"]["valid_fields"] < planned) or (q["slide_b"]["valid_fields"] < planned)
                for q in slide_qc
            )
        ),
        "W": float(ws_a.mean()),
        "S": float(ss_a.mean()),
        "B": float(bs_a.mean()),
        "B_minus_W": patient_mean_bootstrap(bw, n_boot=n_boot, seed=seed),
        "S_minus_W": patient_mean_bootstrap(ss_a - ws_a, n_boot=n_boot, seed=seed),
        "B_minus_S": patient_mean_bootstrap(bs_a - ss_a, n_boot=n_boot, seed=seed),
        "B_minus_W_trimmed_mean": trimmed_mean_bootstrap(bw, trim_frac=trim_frac, n_boot=n_boot, seed=seed),
        "B_minus_W_median": median_bootstrap(bw, n_boot=n_boot, seed=seed),
        "heterogeneity": heterogeneity_summary(bw, trim_frac=trim_frac),
        "all_field_concordance": concordance_bootstrap(fa_a, fb_a, n_boot=n_boot, seed=seed),
        "bland_altman": bland_altman(fa_a, fb_a),
        "held_out_association": held_out_bootstrap(s_mat, w_mat, y_ho_mat, n_boot=n_boot_ho, seed=seed),
    }


def _extract_nested(obj: dict, dotted_key: str) -> float:
    cur: object = obj
    for part in dotted_key.split("."):
        cur = cur[part]  # type: ignore[index]
    return float(cur)  # type: ignore[arg-type]


def verify_against_reference(result: dict, ref_json_path: str) -> list[dict]:
    """Compare computed JSON fields against a user-supplied reference specification."""
    specs = json.loads(Path(ref_json_path).read_text(encoding="utf-8"))
    checks = []
    for item in specs:
        key = item["key"]
        expected = float(item["expected"])
        tol = float(item["tol"])
        repro_class = item.get("reproduction_class", "Monte Carlo resampling")
        got = _extract_nested(result, key)
        abs_diff = abs(got - expected)
        checks.append({
            "key": key,
            "reproduction_class": repro_class,
            "computed": got,
            "expected": expected,
            "abs_diff": abs_diff,
            "tol": tol,
            "status": "PASS" if abs_diff <= tol else "FAIL",
        })
    return checks


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproduce Paper 1 spatial reliability estimates.")
    ap.add_argument("--config", help="Path to analysis.yaml (defaults to configs/analysis.yaml)")
    ap.add_argument("--cohort-table", help="Field-level parquet/CSV matching docs/data_dictionary.md")
    ap.add_argument("--cohort-name", default="cohort")
    ap.add_argument("--paired-manifest", help="Optional CSV with columns [patient_id,] slide_a_table, slide_b_table")
    ap.add_argument(
        "--paired-cohort",
        choices=["generic", "cptac", "tcga"],
        default="generic",
        help="Select paired cohort module seed & frozen cohort code (cptac: 20261217/3, tcga: 20261217/4)",
    )
    ap.add_argument(
        "--strict-paper",
        action="store_true",
        help="Enforce strict frozen paired eligibility: exactly 256 planned rows and >=255 valid measurements",
    )
    ap.add_argument("--reference-json", help="Optional reference checks JSON for automated verification")
    ap.add_argument("--out-json", default="reproduction_output_v100.json")
    ap.add_argument("--seed", type=int, help="Override default/cohort seed from config")
    ap.add_argument("--seed-mode", choices=["simple", "frozen_seed_seq"], help="Override paired-slide RNG mode")
    args = ap.parse_args()

    cfg = load_config(args.config)
    result: dict[str, object] = {
        "package_version": __version__,
        "config_version": cfg.get("version"),
    }
    if args.cohort_table:
        result["single_slide"] = analyze_cohort_table(
            _load_table(args.cohort_table), args.cohort_name, cfg, seed_override=args.seed
        )
    if args.paired_manifest:
        result["paired_slide"] = analyze_paired_slides(
            _load_table(args.paired_manifest),
            cfg,
            paired_cohort=args.paired_cohort,
            strict_paper=args.strict_paper,
            seed_override=args.seed,
            seed_mode_override=args.seed_mode,
        )
    if not args.cohort_table and not args.paired_manifest:
        ap.error("Provide at least one of --cohort-table or --paired-manifest.")

    exit_code = 0
    if args.reference_json:
        checks = verify_against_reference(result, args.reference_json)
        result["verification"] = checks
        if any(c["status"] != "PASS" for c in checks):
            exit_code = 1

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote v{__version__} reproduction results to {out_path} (exit_code={exit_code})")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
