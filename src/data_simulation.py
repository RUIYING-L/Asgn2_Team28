"""
ICU Early Warning System - Synthetic Data Generator
====================================================
Generates a clinically-informed synthetic ICU monitoring dataset.

The simulation is anchored on the NEWS2 (National Early Warning Score 2)
clinical scoring system (Royal College of Physicians, 2017), so that the
synthetic vital signs and the deterioration outcome follow realistic
physiological logic rather than arbitrary noise.

Each row = one patient time-window snapshot of bedside monitor readings.

Latent physiological states (NOT given to the models):
    0 = Stable          (vitals near normal,    low NEWS2)
    1 = Deteriorating   (moderately deranged,   medium NEWS2)
    2 = Critical        (severely deranged,     high NEWS2)

Target for supervised learning:
    deterioration_6h = 1 if the patient deteriorates within the next 6 hours.
    Generated probabilistically from NEWS2 + latent state + noise, so it is
    correlated with - but not identical to - the raw vitals (learnable, not
    a giveaway).

Author: <Team ID>
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)  # reproducibility

# ----------------------------------------------------------------------
# 1. State-conditional vital-sign distributions
#    (mean, sd) chosen so that each state maps onto a realistic NEWS2 band.
#    Ranges are clipped to physiologically plausible limits afterwards.
# ----------------------------------------------------------------------
STATE_PARAMS = {
    0: {  # Stable
        "hr":    (78, 8),    # heart rate, bpm
        "sbp":   (122, 10),  # systolic BP, mmHg
        "dbp":   (78, 7),    # diastolic BP, mmHg
        "rr":    (16, 1.5),  # respiratory rate, /min
        "spo2":  (98, 1.0),  # oxygen saturation, %
        "temp":  (36.8, 0.3),# temperature, C
        "p_o2_support": 0.05,
        "p_comorbid":   0.25,
    },
    1: {  # Deteriorating
        "hr":    (104, 12),
        "sbp":   (104, 12),
        "dbp":   (66, 9),
        "rr":    (23, 2.5),
        "spo2":  (93, 1.8),
        "temp":  (38.2, 0.7),
        "p_o2_support": 0.45,
        "p_comorbid":   0.55,
    },
    2: {  # Critical
        "hr":    (128, 18),
        "sbp":   (88, 13),
        "dbp":   (54, 10),
        "rr":    (29, 4.0),
        "spo2":  (89, 2.8),
        "temp":  (39.2, 1.0),
        "p_o2_support": 0.85,
        "p_comorbid":   0.75,
    },
}

# Physiological clip limits (monitor cannot read outside these)
CLIP = {
    "hr":   (25, 200),
    "sbp":  (60, 240),
    "dbp":  (30, 150),
    "rr":   (4, 50),
    "spo2": (60, 100),
    "temp": (33.0, 42.0),
}

# Prior probability of each latent state in the ICU population
STATE_PRIOR = [0.55, 0.30, 0.15]


# ----------------------------------------------------------------------
# 2. NEWS2 sub-scores (Royal College of Physicians, 2017)
# ----------------------------------------------------------------------
def _news_rr(x):
    if x <= 8:   return 3
    if x <= 11:  return 1
    if x <= 20:  return 0
    if x <= 24:  return 2
    return 3

def _news_spo2(x):
    if x <= 91:  return 3
    if x <= 93:  return 2
    if x <= 95:  return 1
    return 0

def _news_temp(x):
    if x <= 35.0: return 3
    if x <= 36.0: return 1
    if x <= 38.0: return 0
    if x <= 39.0: return 1
    return 2

def _news_sbp(x):
    if x <= 90:   return 3
    if x <= 100:  return 2
    if x <= 110:  return 1
    if x <= 219:  return 0
    return 3

def _news_hr(x):
    if x <= 40:   return 3
    if x <= 50:   return 1
    if x <= 90:   return 0
    if x <= 110:  return 1
    if x <= 130:  return 2
    return 3

def compute_news2(row):
    """Aggregate NEWS2 score from a row of (clean) vitals + O2 support."""
    score = (_news_rr(row["rr"]) + _news_spo2(row["spo2"]) +
             _news_temp(row["temp"]) + _news_sbp(row["sbp"]) +
             _news_hr(row["hr"]) + (2 if row["o2_support"] == 1 else 0))
    return score


# ----------------------------------------------------------------------
# 3. Main generator
# ----------------------------------------------------------------------
def simulate(n=2000, missing_rate=0.03, outlier_rate=0.01, seed=42):
    rng = np.random.default_rng(seed)

    states = rng.choice([0, 1, 2], size=n, p=STATE_PRIOR)
    rows = []
    for s in states:
        p = STATE_PARAMS[s]
        rec = {}
        for v in ["hr", "sbp", "dbp", "rr", "spo2", "temp"]:
            mu, sd = p[v]
            val = rng.normal(mu, sd)
            lo, hi = CLIP[v]
            rec[v] = float(np.clip(val, lo, hi))
        rec["o2_support"] = int(rng.random() < p["p_o2_support"])
        rec["comorbidity"] = int(rng.random() < p["p_comorbid"])
        rec["age"] = int(np.clip(rng.normal(63, 16), 18, 95))
        rec["_state"] = int(s)
        rows.append(rec)

    df = pd.DataFrame(rows)

    # NEWS2 on the clean signal (clinical reference, kept for validation)
    df["news2"] = df.apply(compute_news2, axis=1)

    # ---- Deterioration label within next 6h --------------------------
    # Logistic model on NEWS2 + state + age, then Bernoulli draw.
    lin = (-4.2
           + 0.42 * df["news2"]
           + 0.9 * (df["_state"] == 1).astype(int)
           + 1.8 * (df["_state"] == 2).astype(int)
           + 0.015 * (df["age"] - 63)
           + 0.5 * df["comorbidity"])
    prob = 1.0 / (1.0 + np.exp(-lin))
    df["deterioration_6h"] = (rng.random(n) < prob).astype(int)

    # ---- Inject realistic sensor artefacts (outliers) ----------------
    # ~1% of vital readings get an implausible spike/dropout.
    for v in ["hr", "sbp", "dbp", "rr", "spo2", "temp"]:
        mask = rng.random(n) < outlier_rate
        idx = np.where(mask)[0]
        for i in idx:
            lo, hi = CLIP[v]
            # extreme artefact near the boundary
            df.loc[i, v] = float(rng.choice([lo, hi]))

    # ---- Inject missing values (sensor dropout) ----------------------
    for v in ["hr", "sbp", "dbp", "rr", "spo2", "temp"]:
        mask = rng.random(n) < missing_rate
        df.loc[mask, v] = np.nan

    # Patient id + timestamp flavour
    df.insert(0, "patient_id", [f"P{idx:04d}" for idx in range(n)])

    # Round for readability
    for v in ["hr", "sbp", "dbp", "rr"]:
        df[v] = df[v].round(0)
    df["spo2"] = df["spo2"].round(0)
    df["temp"] = df["temp"].round(1)

    return df


if __name__ == "__main__":
    df = simulate()
    out = "data/icu_vitals.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} rows -> {out}")
    print("\nColumns:", list(df.columns))
    print("\nLatent state distribution:")
    print(df["_state"].value_counts().sort_index())
    print("\nDeterioration rate: %.1f%%" % (100 * df["deterioration_6h"].mean()))
    print("\nMissing values per column:")
    print(df.isna().sum())
    print("\nNEWS2 by latent state (mean):")
    print(df.groupby("_state")["news2"].mean())
