# Frozen Nuclear Segmentation Notes

This repository contains the statistical analysis framework for multiscale
spatial sampling and cross-slide reliability. It does **not** redistribute
third-party model weights, institutional WSIs, or CellProfiler installers.

## Primary Frozen Pipeline

- **Software**: CellProfiler `4.2.8`
- **Field size**: `112 x 112 um` extracted at native slide magnification using
  each slide's two-axis microns-per-pixel (`mpp_x`, `mpp_y`).
- **Object filtering**: OD-Otsu mask-based filtering applied uniformly across
  all cohorts (`Internal`, `TCGA-STAD`, `CPTAC-STAD`) and all paired-slide
  subsets (`CPTAC-STAD` n=50, `TCGA-D7` n=14).
- **Zero-nucleus handling**: Only zero-nucleus fields are treated as missing
  (`NaN`); single- or few-nucleus fields remain valid in the frozen analysis
  pipeline (fields are never dropped by arbitrary minimum-nucleus thresholds).
- **Field dispersion metric**: `IQR(ln(area))` computed over valid nuclear
  objects within each field.

## Cross-Segmenter Sensitivity Analysis

The manuscript reports a cross-segmenter sensitivity analysis comparing the
frozen CellProfiler `4.2.8` + OD-Otsu pipeline against Cellpose-SAM on the
same fields. Cellpose-SAM weights are not bundled in this repository; users
wishing to re-run segmentation should install the upstream packages directly
and export standardized field-level tables matching `docs/data_dictionary.md`.
