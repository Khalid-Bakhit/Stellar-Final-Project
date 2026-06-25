# Stellar Object Classification

Classifying astrophysical objects — **stars, galaxies, and quasars** — from Sloan Digital Sky Survey (SDSS) photometric data. Final project for PHYS 1655 (Fall 2024) at the University of Virginia, completed on UVA's **Rivanna** high-performance computing cluster.

> The full notebook, code, and figures are in [`Stellar_Object_Classification.pdf`](./Stellar_Object_Classification.pdf) (exported from `Final_FL24_1655.ipynb`).

## Dataset
`skyserver.csv` — 9,990 labeled objects from the SDSS SkyServer:

| Class | Count |
|-------|------:|
| Galaxy | 4,993 |
| Star | 4,147 |
| Quasar (QSO) | 850 |

Features: the five photometric magnitude bands **u, g, r, i, z** plus **redshift**.

## What the project does
- **Exploratory statistics** — per-class average and standard deviation for every feature, in a human-readable summary table.
- **Distributions** — overlaid `r`-band brightness histograms for the three classes.
- **Gaussian fitting** — fit each class's `r`-band distribution to a Gaussian, extracting mean, sigma, and fit uncertainties via `scipy.optimize.curve_fit` and `scipy.stats`.
- **Fit-quality assessment** — reduced chi-squared and pull-distribution analysis of the residuals to judge how well a Gaussian describes the data.
- **Classification** — trained a neural network (`MLPClassifier`) with feature standardization and `GridSearchCV` hyperparameter tuning, benchmarked against a **Gaussian Naïve Bayes** baseline.
- **Evaluation** — confusion matrices and ROC / AUC curves per class; model reached ~97% accuracy and AUC ≈ 0.99.

## Tech stack
**Language:** Python

**Libraries:** pandas · NumPy · Matplotlib · seaborn · SciPy (`stats`, `optimize`) · scikit-learn (`MLPClassifier`, `GridSearchCV`, `train_test_split`, `StandardScaler`, `GaussianNB`, `KMeans`, `confusion_matrix`, `roc_curve`, `auc`, `accuracy_score`)

**Environment:** UVA Rivanna HPC (Open OnDemand / JupyterLab)

## Skills demonstrated
Feature standardization · hyperparameter tuning · cross-validated model selection · ROC/AUC-based evaluation · Gaussian curve fitting · chi-squared goodness-of-fit · leakage-safe feature engineering · scientific data analysis on an HPC cluster.

---
*Course project, PHYS 1655 — University of Virginia.*
