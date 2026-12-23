# Manuscript Rev3.2 / Rev3.3 / Rev3.4 / Rev3.5 Alignment

This document maps the **Rev3.2 / Rev3.3** manuscript methods (identical frozen
experiments, figures, tables, and statistical estimators) to the standalone
modules included in `spatial-morphometry-reliability` (`v1.0.0`).

| Manuscript Method | Module / Script | Notes |
|---|---|---|
| Field-level `IQR(ln area)` & subset median | `metrics.py` | Only zero-nucleus fields treated as missing |
| Within-slide random vs PC1 split-half (`Fig. 2`) | `split_half.py` | Deterministic SVD sign convention; 128 vs 128 |
| Percentile-rank drift & 64-vs-64 contrast | `split_half.py` | `100*(rank-1)/(n-1)`; all 4 cross-region combinations |
| Continuous distance bands & permutations (`Fig. 3`) | `spatial_distance.py` | Descriptive band 5 strictly `> q80`; primary `<= q20` vs `>= q80`; invalid fields filtered before permutation |
| Within-component spatial gradient (`Fig. 3`) | `spatial_distance.py` | Equal-island & pair-weighted estimators (`min_pos = 10`) |
| Paired-slide `W/S/B` & all-field concordance (`Fig. 5`, `6A-B`) | `cross_slide.py`, `metrics.py` | Unregistered 4-combination `B`; no field-index matching |
| Held-out association `D = rho_S - rho_W` (`Table S6`) | `cross_slide.py` | Disjoint assessment vs held-out halves |
| Patient-level bootstrap inference | `bootstrap.py` | Patient is the sole independent unit |
| Strict input guards | `validation.py` | Unique `patient_id`, unique coords, `--strict-paper` 256/255 check |
| Unified CLI & config | `scripts/reproduce_paper_results.py`, `configs/analysis.yaml` | Exits non-zero on `--reference-json` failure |

## Exact Archival Paired-Slide Replay

- **CPTAC-STAD (`n = 50` pairs)**: `--paired-cohort cptac --strict-paper --seed-mode frozen_seed_seq` → auto-selects seed `20261217`, cohort code `3` (`B - W = 0.011805`, `30/50` positive).
- **TCGA-D7 (`n = 14` pairs)**: `--paired-cohort tcga --strict-paper --seed-mode frozen_seed_seq` → auto-selects seed `20261217`, cohort code `4` with slide B sorted by `patch_id` (`B - W = 0.028096`, `11/14` positive).

## Explicitly Excluded from Public Archive

Frozen CTransPath weights, five-fold R1 logistic classifier weights, institutional
whole-slide images, internal embeddings, and companion-study modules are not
distributed in this repository.
