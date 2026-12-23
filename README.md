# spatial-morphometry-reliability

Reproducible statistical framework for evaluating **multiscale spatial sampling
and cross-slide reliability** of nuclear area dispersion (`IQR(ln area)`) in
gastric cancer digital pathology.

> **Version**: `v1.0.0` (release-ready package). Author, copyright holder, and
> repository URL metadata are kept as `[PLACEHOLDER]` pending final public
> release.

## Key Methods Included

- **Input validation guards** (`validation.py`): rejects duplicate `patient_id`,
  duplicate `patch_id` / positions, duplicate `(x, y)` coordinates, self-paired
  slides (`A == B`), and cross-row slide reuse; reports planned (`256`) vs valid
  field counts.
- **Field & summary estimators**: `field_log_area_iqr` (only zero-nucleus fields
  missing), `subset_summary_median`, `safe_spearman`, `lin_ccc`, `bland_altman`.
- **Within-slide split-half reliability**: `random_split_halves`,
  deterministic `pc1_spatial_partition` / `pc1_split_halves`,
  `percentile_rank_drift` (`U1`, `100 * (rank - 1) / (n - 1)`), and
  all-4-combination `equal_budget_region_contrast` (`U3`).
- **Continuous spatial distance & within-island structure**:
  `patient_distance_summary` (separates descriptive `np.digitize(..., right=True)`
  5-band curve from inclusive `<= q20` / `>= q80` primary contrast),
  `cohort_distance_permutation` (filters invalid fields before permuting valid
  coordinates), and `within_island_distance_analysis` (`P2-B`).
- **Paired-slide cross-slide reliability**: `paired_slide_wsb` (`W/S/B` without
  field-index matching, plus optional `seed_mode="frozen_seed_seq"` for exact
  `SeedSequence` replay), `heterogeneity_summary` (including `n_positive` /
  `prop_positive`, LOO range), `held_out_repeat_matrices`, and
  `held_out_association` (`D = rho_S - rho_W`).
- **Patient-level bootstrap inference**: `paired_delta_rho_bootstrap`,
  `concordance_bootstrap`, `patient_mean_bootstrap`, `trimmed_mean_bootstrap`,
  `median_bootstrap`, and `held_out_bootstrap`.

## Quick Start

```bash
conda env create -f environment.yml
conda activate spatial-morphometry-reliability
python tests/test_core.py
python scripts/run_demo.py
```

## Unified Public CLI (`configs/analysis.yaml`)

```bash
python scripts/reproduce_paper_results.py \
  --config configs/analysis.yaml \
  --cohort-table path/to/cohort_fields.parquet \
  --cohort-name CPTAC-STAD \
  --paired-manifest path/to/paired_manifest.csv \
  --out-json reproduction_output_v100.json
```

See [`docs/reproduction_guide.md`](docs/reproduction_guide.md),
[`docs/data_dictionary.md`](docs/data_dictionary.md), and
[`docs/rev3_2_alignment.md`](docs/rev3_2_alignment.md) for schemas, manuscript
Rev3.2 alignment, and reproducibility classifications (`Exact deterministic`,
`Permutation test`, and `Monte Carlo resampling`).

## Data & Scope Isolation

No institutional whole-slide images, patient identifiers, SQLite databases, or
companion-study modules are distributed in this repository. See
[`docs/data_access.md`](docs/data_access.md) and
[`docs/paper_boundary.md`](docs/paper_boundary.md).

## License

MIT License (`[PLACEHOLDER]` copyright holder — see `LICENSE`).
