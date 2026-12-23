"""Strict input validation guards preventing duplicate patients and bad manifests."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def validate_single_slide_table(
    df: pd.DataFrame,
    planned_fields: int = 256,
) -> dict[str, object]:
    """Validate a single-slide cohort field-level table.

    Raises ValueError on missing required columns, empty input, duplicate
    field identifiers per patient, or duplicate spatial positions per patient.
    Returns a summary distinguishing planned vs valid field counts.
    """
    if df.empty:
        raise ValueError("Cohort table is empty.")
    for col in ("patient_id", "log_area_iqr"):
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
    has_um = {"x_um", "y_um"}.issubset(df.columns)
    has_px = {"x", "y", "mpp_x", "mpp_y"}.issubset(df.columns)
    if not (has_um or has_px):
        raise ValueError("Table must include either (x_um, y_um) or (x, y, mpp_x, mpp_y).")

    if df["patient_id"].isna().any():
        raise ValueError("Cohort table contains missing patient_id values.")

    pids = df["patient_id"].astype(str)
    if "patch_id" in df.columns:
        dup_patch = pd.DataFrame({"patient_id": pids, "patch_id": df["patch_id"].astype(str)}).duplicated()
        if dup_patch.any():
            raise ValueError(f"Detected {int(dup_patch.sum())} duplicate (patient_id, patch_id) rows.")
    elif "position" in df.columns:
        dup_pos = pd.DataFrame({"patient_id": pids, "position": df["position"]}).duplicated()
        if dup_pos.any():
            raise ValueError(f"Detected {int(dup_pos.sum())} duplicate (patient_id, position) rows.")

    cx, cy = ("x_um", "y_um") if has_um else ("x", "y")
    dup_xy = pd.DataFrame({"patient_id": pids, "cx": df[cx], "cy": df[cy]}).duplicated()
    if dup_xy.any():
        raise ValueError(f"Detected {int(dup_xy.sum())} duplicate spatial coordinates within patients.")

    counts = df.assign(_pid=pids, _valid=np.isfinite(df["log_area_iqr"].to_numpy(float))).groupby("_pid")["_valid"].agg(
        planned_or_observed_rows="size",
        valid_fields="sum",
    )
    n_partial = int((counts["valid_fields"] < planned_fields).sum())
    return {
        "n_patients": int(counts.shape[0]),
        "planned_fields_per_slide": int(planned_fields),
        "n_rows": int(df.shape[0]),
        "n_valid_fields_total": int(counts["valid_fields"].sum()),
        "n_patients_below_planned": n_partial,
        "min_valid_fields": int(counts["valid_fields"].min()),
        "max_valid_fields": int(counts["valid_fields"].max()),
    }


def validate_paired_manifest(
    manifest_df: pd.DataFrame,
    check_files_exist: bool = True,
) -> dict[str, object]:
    """Validate a paired-slide manifest CSV.

    Enforces unique anonymous ``patient_id`` (if present), distinct A/B slide
    paths within each pair, and no duplicate reuse of slide paths across rows.
    """
    if manifest_df.empty:
        raise ValueError("Paired manifest is empty.")
    for col in ("slide_a_table", "slide_b_table"):
        if col not in manifest_df.columns:
            raise ValueError(f"Missing required manifest column: {col}")

    if manifest_df["slide_a_table"].isna().any() or manifest_df["slide_b_table"].isna().any():
        raise ValueError("Paired manifest contains missing slide path entries.")

    if "patient_id" in manifest_df.columns:
        if manifest_df["patient_id"].isna().any():
            raise ValueError("Paired manifest contains missing patient_id values.")
        pids = manifest_df["patient_id"].astype(str)
        dups = pids[pids.duplicated()].unique().tolist()
        if dups:
            raise ValueError(f"Duplicate patient_id entries detected in paired manifest: {dups[:5]}")

    paths_a = [str(Path(p).resolve()) if check_files_exist else str(p) for p in manifest_df["slide_a_table"]]
    paths_b = [str(Path(p).resolve()) if check_files_exist else str(p) for p in manifest_df["slide_b_table"]]

    if check_files_exist:
        for p in paths_a + paths_b:
            if not Path(p).is_file():
                raise FileNotFoundError(f"Slide table not found: {p}")

    for idx, (pa, pb) in enumerate(zip(paths_a, paths_b)):
        if pa == pb:
            raise ValueError(f"Self-paired slide detected at manifest row {idx}: slide_a_table == slide_b_table.")

    seen_a = pd.Series(paths_a)
    if seen_a.duplicated().any():
        raise ValueError("Duplicate slide_a_table path detected across paired manifest rows.")
    seen_b = pd.Series(paths_b)
    if seen_b.duplicated().any():
        raise ValueError("Duplicate slide_b_table path detected across paired manifest rows.")
    overlap = set(paths_a).intersection(set(paths_b))
    if overlap:
        raise ValueError("Same slide path appears in both slide_a_table and slide_b_table across rows.")

    return {
        "n_pairs": int(len(manifest_df)),
        "has_patient_id": "patient_id" in manifest_df.columns,
    }


def validate_slide_table(
    df: pd.DataFrame,
    expected_patient_id: str | None = None,
    planned_fields: int = 256,
    min_valid_fields: int = 255,
    strict_paper_mode: bool = False,
) -> dict[str, int]:
    """Validate an individual slide field-level table for paired analysis.

    When ``strict_paper_mode=True``, enforces exact frozen eligibility:
    ``observed_rows == planned_fields`` (256) and ``valid_fields >= min_valid_fields`` (255).
    """
    if df.empty:
        raise ValueError("Slide table is empty.")
    for col in ("log_area_iqr", "x", "y"):
        if col not in df.columns:
            raise ValueError(f"Missing required slide column: {col}")
    if expected_patient_id is not None and "patient_id" in df.columns:
        unique_pids = df["patient_id"].astype(str).unique().tolist()
        if unique_pids != [str(expected_patient_id)]:
            raise ValueError(
                f"Slide patient_id mismatch: expected [{expected_patient_id}], found {unique_pids[:5]}."
            )
    if "patch_id" in df.columns and df["patch_id"].astype(str).duplicated().any():
        raise ValueError("Duplicate patch_id detected inside slide table.")
    if df[["x", "y"]].duplicated().any():
        raise ValueError("Duplicate (x, y) coordinates detected inside slide table.")
    valid = int(np.isfinite(df["log_area_iqr"].to_numpy(float)).sum())
    observed = int(len(df))
    if strict_paper_mode:
        if observed != planned_fields:
            raise ValueError(
                f"Strict paper mode requires exactly {planned_fields} planned rows, got {observed}."
            )
        if valid < min_valid_fields:
            raise ValueError(
                f"Strict paper mode requires at least {min_valid_fields} valid measurements, got {valid}."
            )
    return {
        "planned_fields": int(planned_fields),
        "observed_rows": observed,
        "valid_fields": valid,
    }
