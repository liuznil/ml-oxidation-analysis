# Evaluating Cross-Study Transferability and Kinetic Heterogeneity in the High-Temperature Oxidation of Refractory High-Entropy Alloys Using Source-Aware Machine Learning

## Overview

This repository contains the reproducible analysis and figure-generation code for a source-aware machine-learning study of isothermal oxidation in refractory high-entropy alloys (RHEAs) and refractory complex concentrated alloys (RCCAs).

The study evaluates whether apparent model performance is maintained when validation is grouped by alloy composition or literature source. It also quantifies source effects, source-density sensitivity, feature-grouping stability, and the heterogeneity of empirical oxidation kinetics.

## Data

The analysis uses 886 oxidation records, 163 unique alloy compositions, and 63 data sources. Each record contains:

- normalized atomic percentages for Al, Cr, Hf, Mo, Nb, Si, Ta, Ti, V, W, and Zr;
- isothermal oxidation temperature and exposure time;
- net specific mass change in mg/cm²;
- alloy and source identifiers.

The original CSV and JSON source data were obtained from [Tom-WCL/Dataset-of-oxidation-properties-of-refractory-alloys](https://github.com/Tom-WCL/Dataset-of-oxidation-properties-of-refractory-alloys) and the associated publication cited below. The response is a **net mass change**, not a direct measurement of oxide-scale growth; oxidation, volatilization, scale loss, and measurement protocol can all affect it.

## Repository contents

- `alloy_oxidation_886_202406.csv`: analysis dataset in CSV format.
- `alloy_oxidation_886_202406_with_metadata.json`: dataset with metadata.
- `ml_oxidation_analysis.py`: complete reproducible analysis pipeline.
- `generate_publication_figures.py`: script to generate the six publication-grade multi-panel figures (`fig1`–`fig6`, vector PDF and 300-dpi PNG) from `analysis_results/`.
- `generate_graphical_abstract.py`: script to generate `graphical_abstract.png`.
- `graphical_abstract.png`: graphical abstract summarizing dataset scope, source-aware validation, and key findings.
- `analysis_results/`: metrics, diagnostics, predictions, kinetic fits, and publication figures (`fig1`–`fig6` and legacy diagnostic plots).

## Analysis

`ml_oxidation_analysis.py` compares Ridge, Random Forest, and ExtraTrees models under:

- record-wise random validation;
- `Alloy_ID`-grouped validation;
- literature-source-grouped validation.

It also evaluates repeated source holdouts, source fixed effects, feature variants, permutation importance, source-level errors, and source-specific empirical power-law fits:

`specific_mass_change = k * time^n`

Figures are written as 400-dpi PNG previews and vector PDF files.

## Reproduce

Requirements: Python 3.8 or later, NumPy, pandas, SciPy, scikit-learn, and Matplotlib.

```bash
python ml_oxidation_analysis.py
python generate_publication_figures.py
python generate_graphical_abstract.py
```

Generated outputs are written to `analysis_results/`, and the graphical abstract is saved as `graphical_abstract.png`.

## Citation

For the source dataset, please cite:

> S. Gorsse, W.-C. Lin, H. Murakami, G.-M. Rignanese, and A.-C. Yeh, "Advancing Refractory High Entropy Alloy Development with AI-Predictive Models for High Temperature Oxidation Resistance," *Scripta Materialia*, vol. 255, 2025. DOI: [10.1016/j.scriptamat.2024.116394](https://doi.org/10.1016/j.scriptamat.2024.116394).

## License

The dataset is distributed under the [CC BY 4.0 License](http://creativecommons.org/licenses/by/4.0/).
