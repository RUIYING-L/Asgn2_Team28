"""
Shared preprocessing utilities for the ICU EWS pipeline.
Handles missing-value imputation and feature scaling.
"""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

VITALS = ["hr", "sbp", "dbp", "rr", "spo2", "temp"]
EXTRA = ["age", "o2_support", "comorbidity"]


def load():
    return pd.read_csv("data/icu_vitals.csv")


def get_clustering_features(df):
    """Vitals only -> imputed + scaled. Returns scaled array + fitted objects."""
    X = df[VITALS].copy()
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imp)
    return X_scaled, imputer, scaler


def get_classification_features(df, include_news=False):
    """Observed features for supervised learning (imputed + scaled)."""
    cols = VITALS + EXTRA + (["news2"] if include_news else [])
    X = df[cols].copy()
    imputer = SimpleImputer(strategy="median")
    X_imp = pd.DataFrame(imputer.fit_transform(X), columns=cols)
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_imp), columns=cols)
    return X_scaled, cols
