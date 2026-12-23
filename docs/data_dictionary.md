# Data Dictionary

Standardized field-level input schema expected by `scripts/reproduce_paper_results.py`.

## Single-Slide Cohort Table (parquet or CSV)

One row per sampled field (`<= 256` fields per slide/patient).

| Column | Type | Required | Description |
|---|---|---|---|
| `patient_id` | string | Yes | Independent patient identifier (unit of inference) |
| `log_area_iqr` | float | Yes | Field-level nuclear area dispersion `IQR_k(ln A_ijk)`; `NaN` only for zero-nucleus fields |
| `x_um`, `y_um` | float | Yes* | Field center coordinates in micrometers |
| `x`, `y`, `mpp_x`, `mpp_y` | float | Yes* | Alternative pixel coordinates and axis MPP (`x * mpp_x / 1000` gives mm) |
| `in_tissue_mask` | bool | Optional | Tissue mask indicator (required for within-island P2-B analysis) |
| `comp_rank` | int/float | Optional | Connected tissue component ID (required for within-island P2-B analysis) |

*Provide either `(x_um, y_um)` or `(x, y, mpp_x, mpp_y)`.

## Paired-Slide Manifest CSV (optional)

One row per patient contributing a slide pair (`A` and `B`).

| Column | Type | Required | Description |
|---|---|---|---|
| `slide_a_table` | string | Yes | Path to Slide A field-level table (`log_area_iqr`, `x`, `y`) |
| `slide_b_table` | string | Yes | Path to Slide B field-level table (`log_area_iqr`, `x`, `y`) |

**Important**: Slides `A` and `B` are sampled independently. Cross-slide
analyses never match fields by row index (`A[j]` vs `B[j]`).
