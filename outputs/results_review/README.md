# CHES results review

Created 18 November 2026 from saved local artifacts.

- **CHES_results_analysis.pdf**: detailed folder guide, all main baseline comparisons, uncertainty, tuning checks, legacy results, claim audit and limitations.
- **CHES_results_comparison.xlsx**: styled workbook with formulas, filters, raw data and metric definitions. Excel recalculates comparison formulas on open. CSV copies contain ready-to-read numeric results.
- **analysis_summary.json**: machine-readable headline results and verification status.
- **source_manifest.csv**: exact reviewed input paths, sizes and SHA-256 hashes.
- **charts/**: newly generated review charts.

Rebuild from the repository root with `python3 analysis/review_results.py`. No training or network access is required. Main model checkpoints and NPZ data are absent in this checkout; this reproduces saved-result analysis, not inference. The legacy GPU benchmark is deliberately assessed separately because its simulator and data format differ.
