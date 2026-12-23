"""spatial-morphometry-reliability: multiscale spatial sampling and cross-slide reliability tools."""
__version__ = "1.0.0"

from .bootstrap import (
    concordance_bootstrap,
    held_out_bootstrap,
    median_bootstrap,
    paired_delta_rho_bootstrap,
    patient_mean_bootstrap,
    trimmed_mean_bootstrap,
)
from .cross_slide import (
    held_out_association,
    held_out_repeat_matrices,
    heterogeneity_summary,
    paired_slide_wsb,
)
from .metrics import bland_altman, field_log_area_iqr, lin_ccc, safe_spearman, subset_summary_median
from .spatial_distance import (
    cohort_distance_permutation,
    patient_distance_bands,
    patient_distance_summary,
    within_island_distance_analysis,
)
from .split_half import (
    equal_budget_region_contrast,
    pc1_spatial_partition,
    pc1_split_halves,
    percentile_rank_drift,
    random_split_halves,
)
from .validation import (
    validate_paired_manifest,
    validate_single_slide_table,
    validate_slide_table,
)

__all__ = [
    "__version__",
    "field_log_area_iqr",
    "subset_summary_median",
    "safe_spearman",
    "lin_ccc",
    "bland_altman",
    "pc1_spatial_partition",
    "random_split_halves",
    "pc1_split_halves",
    "percentile_rank_drift",
    "equal_budget_region_contrast",
    "patient_distance_summary",
    "patient_distance_bands",
    "cohort_distance_permutation",
    "within_island_distance_analysis",
    "paired_slide_wsb",
    "heterogeneity_summary",
    "held_out_repeat_matrices",
    "held_out_association",
    "patient_mean_bootstrap",
    "trimmed_mean_bootstrap",
    "median_bootstrap",
    "paired_delta_rho_bootstrap",
    "concordance_bootstrap",
    "held_out_bootstrap",
    "validate_single_slide_table",
    "validate_paired_manifest",
    "validate_slide_table",
]
