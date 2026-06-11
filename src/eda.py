"""
Exploratory Data Analysis (EDA) for the ICU EWS dataset.
Produces figures into results/figures/ and summary tables into results/tables/.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="talk")
PAL = {"stable": "#2E86AB", "det": "#E07A5F", "crit": "#C1121F"}

VITALS = ["hr", "sbp", "dbp", "rr", "spo2", "temp"]
NICE = {"hr": "Heart rate (bpm)", "sbp": "Systolic BP (mmHg)",
        "dbp": "Diastolic BP (mmHg)", "rr": "Resp. rate (/min)",
        "spo2": "SpO2 (%)", "temp": "Temperature (°C)"}

df = pd.read_csv("data/icu_vitals.csv")

# ----- 1. Summary statistics table -----------------------------------
desc = df[VITALS + ["age", "news2"]].describe().round(2)
desc.to_csv("results/tables/summary_stats.csv")
print("Summary statistics saved.")

# Missingness + class balance
miss = df[VITALS].isna().mean().mul(100).round(1)
miss.to_csv("results/tables/missingness.csv")
print("Class balance (deterioration_6h):")
print(df["deterioration_6h"].value_counts(normalize=True).round(3))

# ----- 2. Vital-sign distributions -----------------------------------
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, v in zip(axes.ravel(), VITALS):
    sns.histplot(df[v].dropna(), kde=True, ax=ax, color="#457B9D", bins=35)
    ax.set_title(NICE[v]); ax.set_xlabel("")
fig.suptitle("Distribution of ICU Vital Signs (n=2000)", fontsize=20, y=1.02)
fig.tight_layout()
fig.savefig("results/figures/01_vital_distributions.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ----- 3. Correlation heatmap ----------------------------------------
corr = df[VITALS + ["age", "news2", "deterioration_6h"]].corr()
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            square=True, cbar_kws={"shrink": .8}, ax=ax)
ax.set_title("Feature Correlation Matrix", fontsize=18)
fig.tight_layout()
fig.savefig("results/figures/02_correlation.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ----- 4. Deterioration rate by NEWS2 band ---------------------------
def news_band(s):
    if s <= 4: return "Low (0-4)"
    if s <= 6: return "Medium (5-6)"
    return "High (7+)"
df["news_band"] = df["news2"].apply(news_band)
order = ["Low (0-4)", "Medium (5-6)", "High (7+)"]
rate = df.groupby("news_band")["deterioration_6h"].mean().reindex(order).mul(100)
fig, ax = plt.subplots(figsize=(9, 6))
bars = ax.bar(rate.index, rate.values, color=["#52B788", "#F4A261", "#C1121F"])
ax.set_ylabel("Deterioration within 6h (%)")
ax.set_title("Deterioration Rate by NEWS2 Risk Band", fontsize=18)
for b, val in zip(bars, rate.values):
    ax.text(b.get_x()+b.get_width()/2, val+1, f"{val:.0f}%", ha="center", fontsize=14)
fig.tight_layout()
fig.savefig("results/figures/03_deterioration_by_news.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ----- 5. Vitals by outcome (boxplots) -------------------------------
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, v in zip(axes.ravel(), VITALS):
    sns.boxplot(data=df, x="deterioration_6h", y=v, ax=ax,
                palette=["#2A9D8F", "#E76F51"], hue="deterioration_6h", legend=False)
    ax.set_title(NICE[v]); ax.set_xlabel("Deterioration in 6h")
fig.suptitle("Vital Signs vs Deterioration Outcome", fontsize=20, y=1.02)
fig.tight_layout()
fig.savefig("results/figures/04_vitals_by_outcome.png", dpi=130, bbox_inches="tight")
plt.close(fig)

print("EDA figures saved to results/figures/")
print("\nCorrelation of each vital with deterioration_6h:")
print(corr["deterioration_6h"].drop("deterioration_6h").sort_values(key=abs, ascending=False).round(3))
