# Reproduction Guide (`v1.0.0`)

## 1. Environment Setup

```bash
conda env create -f environment.yml
conda activate spatial-morphometry-reliability
```

Or with `pip`:

```bash
pip install -r requirements.txt
```

## 2. Verify Installation and Validation Guards

```bash
python tests/test_core.py
python scripts/run_demo.py
```

`tests/test_core.py` runs 11 regression unit tests covering:
- version consistency between package and `configs/analysis.yaml`,
- zero-nucleus missingness rule (`field_log_area_iqr`),
- deterministic PC1 sign convention and balanced `128 vs 128` splitting,
- all-4-combination equal-budget cross-region contrast,
- separation of descriptive 5-band quantile curves (band 5 strictly `d > q80`) from inclusive primary far-vs-near endpoints (`<= q20`, `>= q80`),
- permutation invariance to appended `NaN` fields,
- within-island filtering (`min_pos = 10`) and aggregation,
- `U1` percentile-rank drift (`100 * (rank - 1) / (n - 1)`) and patient-level bootstrap CI helpers,
- concordance identities (`Spearman rho`, `Lin's CCC`, `Bland-Altman`),
- `paired_slide_wsb` exact `frozen_seed_seq` replay and `held_out_bootstrap`,
- strict input validation rejecting duplicate `patient_id`, duplicate `patch_id` / `(x, y)`, self-paired slides, cross-row slide reuse, and patient ownership mismatches.

## 3. Run the Unified Public CLI

```bash
python scripts/reproduce_paper_results.py \
  --config configs/analysis.yaml \
  --cohort-table path/to/cohort_fields.parquet \
  --cohort-name CPTAC-STAD \
  --paired-manifest path/to/paired_manifest.csv \
  --out-json reproduction_output_v100.json
```

Optional flags:
- `--paired-cohort {generic,cptac,tcga}`: auto-selects the archived module seed and cohort code (`cptac`: `20261217` / code `3`; `tcga`: `20261217` / code `4`, with slide B sorted by `patch_id` for archival replay); `--seed` still overrides manually.
- `--strict-paper`: enforces exact frozen paired eligibility (`256` planned rows and `>= 255` valid measurements; no imputation/resampling).
- `--seed-mode frozen_seed_seq`: enables exact `SeedSequence` replay when `patient_id` is present in the paired manifest (requires canonical slide A patch order for bit-exact archival replay).
- `--reference-json path/to/refs.json`: compares outputs automatically against reference targets and tolerances; writes the full JSON output and returns exit code `1` if any check fails.

## 4. Reproducibility Classification

- **Exact deterministic**: Estimators with no random sampling (`PC1 split-half rho`, `PC1 |Delta Y|`, `U1 PC1 drift`, `P2 far - near`, `P2-B within-island`, `S`, all-field `Spearman rho`, `Lin's CCC`, `Bland-Altman bias`, `mean |A - B|`).
- **Permutation test**: Monte Carlo permutation P values (e.g., `P = 0.001` floor at `999` permutations). Reported separately from deterministic estimators.
- **Monte Carlo resampling**: Random split-half, `W`, `B`, `B - W`, `U3`, `held-out D`, and bootstrap CIs under independent RNG streams.
