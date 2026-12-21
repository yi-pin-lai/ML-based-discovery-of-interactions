# Machine Learning–Based Discovery of Clinical Heterogeneity in Polygenic Risk for Coronary Artery Disease

Companion code for the [manuscript](https://academic.oup.com/aje/advance-article-abstract/doi/10.1093/aje/kwag321/9213652?redirectedFrom=fulltext) published in the
**American Journal of Epidemiology** (2026).

## Overview

This repository provides example code for implementing a two-stage
analytical framework that integrates machine learning (ML)-based
interaction discovery, interpretable ML, and regression-based testing
in a held-out sample.

The framework was developed to systematically identify and characterize
interactions between polygenic risk scores (PRS) and clinical risk
factors in large-scale population datasets. The analytical approach
is broadly applicable to interaction discovery in clinical and
epidemiologic research.

## Repository contents

- Data preprocessing and feature engineering
- Hyperparameter tuning and cross-validation
- Survival-based XGBoost model training
- Interaction screening using Friedman's H-statistic
- SHAP value and SHAP interaction analyses

## Algorithms and software

### Machine learning algorithms

- [XGBoost v2.1.4](https://github.com/dmlc/xgboost) — Extreme gradient boosting (primary survival-based model)
- [LightGBM v4.5.0](https://github.com/microsoft/LightGBM) — Gradient boosting machine (complementary model)

### Interpretable machine learning

- [artemis v0.1.5](https://github.com/pyartemis/artemis) — Friedman's H-statistic
- [SHAP v0.46.0](https://github.com/shap/shap) — SHapley Additive exPlanations

### Additional Python and R packages

- [causal-learn v0.1.4.8](https://github.com/py-why/causal-learn) — Causal discovery
- [interactionRCS v0.1.1](https://github.com/cran/interactionRCS) — Restricted cubic spline interaction analysis
- [scikit-learn v1.5.2](https://github.com/scikit-learn/scikit-learn) — Machine learning utilities

## Data availability

The original study was conducted using UK Biobank data.
Individual-level participant data are not distributed through this
repository and can be accessed by eligible researchers upon
application to the UK Biobank.

## Citation

If you use this code or analytical framework in your research,
please cite our [accompanying publication](https://academic.oup.com/aje/advance-article-abstract/doi/10.1093/aje/kwag321/9213652?redirectedFrom=fulltext):

*Machine Learning–Based Discovery of Clinical Heterogeneity
in Polygenic Risk for Coronary Artery Disease.*
American Journal of Epidemiology, 2026.

## Contributors

Yi-Pin Lai and Andrea Bellavia

TIMI Study Group  
Division of Cardiovascular Medicine  
Brigham and Women's Hospital  
Harvard Medical School, Boston, MA, USA
