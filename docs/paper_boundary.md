# Paper Scope and Code Boundary

This repository supports **Paper 1** (multiscale spatial sampling and
cross-slide reliability of nuclear area dispersion in gastric cancer).

## Included Here (Paper 1)

- Field-level nuclear area dispersion (`IQR(ln area)`) and subset median summary
- Within-slide random vs deterministic PC1 spatial split-half reliability
- Percentile-rank drift (`U1`) and equal-budget `64 vs 64` region contrast (`U3`)
- Continuous within-slide distance quantile bands and permutations (`P2`)
- Within-tissue-island distance gradient analysis (`P2-B`)
- Same-patient paired-slide `W/S/B` comparison, heterogeneity summaries, and
  disjoint held-out association (`D = rho_S - rho_W`)
- Patient-level paired bootstrap inference (`rho`, `CCC`, `Delta rho`, mean,
  trimmed mean, median, held-out `D`)

## Explicitly Excluded (Companion Study)

High-density reference reconstruction, candidate-pool selection bias,
sampling-strategy rank-reversal analyses, and error-decomposition modules
belong to a separate companion manuscript and are intentionally excluded from
this repository.
