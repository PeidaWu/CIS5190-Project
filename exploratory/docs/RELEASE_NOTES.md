# Reproducibility notes

## December 5, 2026 — macOS

- A fresh Python 3.12.3 environment on macOS ARM64 passed both `verify` and all seven `reproduce` stages. Six core result tables matched v2 exactly, and AUC and score-decomposition checks passed.
- The dependency snapshot and run metadata are in `checks/requirements-macos-verified.txt` and `checks/macos_reproduction.json`. The separate supplementary audit was not rerun on macOS.

## December 4, 2026 — Linux

- Both runner modes passed using Python 3.13.5. Of 19 reference tables, 18 matched within rtol=atol=1e-12. All predicted labels and non-score columns matched; the largest absolute continuous-score difference was 1.81e-12. Original check tolerances were unchanged. See `checks/dec04_release_comparison.json`.
- Recomputed all eight accuracy intervals and four paired accuracy-drop intervals. Added paired AUC intervals and exact unordered-word screening (15 flagged test articles, 0.073%). See `supplementary/`.
- Verified local-file restoration against SHA-256 fingerprints, aggregate-only figure generation, and Git exclusion of the ten restored local files. Original analysis scripts and reference results were retained.
