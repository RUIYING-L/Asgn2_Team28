# ICU Vital-Signs Early Warning System (KQC7016 Assignment 2)

End-to-end **unsupervised + supervised** data-analysis pipeline for early
detection of patient deterioration in the ICU, built on a **clinically-grounded
synthetic dataset** (anchored on the NEWS2 early-warning score). Uses only
methods taught in the course (Weeks 7–10).

## Methods
1. **Clustering (unsupervised)** — K-Means (+ Elbow/WSS), DBSCAN
   (density + noise), Hierarchical/Ward (dendrogram). Discovers natural
   physiological states (stable / deteriorating / critical).
2. **Classification (supervised)** — Logistic Regression, Naive Bayes,
   Decision Tree, Random Forest, benchmarked against the NEWS2 clinical rule.
   Predicts deterioration within 6 hours.

## Reproduce
```bash
pip install -r requirements.txt
python src/main.py          # runs the whole pipeline
```
Outputs: `results/figures/*.png`, `results/tables/*.csv`, `data/icu_vitals.csv`.

## Structure
```
icu_ews/
├── src/
│   ├── data_simulation.py   # NEWS2-grounded synthetic data
│   ├── preprocessing.py     # imputation + scaling
│   ├── eda.py               # exploratory analysis
│   ├── clustering.py        # Method 1
│   ├── classification.py    # Method 2
│   └── main.py              # runner
├── data/                    # generated dataset
├── results/figures/         # all plots
└── results/tables/          # all metric tables
```

> Data are **synthetic**, generated with clinically-informed parameters
> (Royal College of Physicians NEWS2, 2017). No real patient data are used.
