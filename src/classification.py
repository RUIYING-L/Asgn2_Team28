"""
Method 2 - Classification (Supervised): predict deterioration within 6 hours.

Models (trained on RAW vitals + demographics, NOT the NEWS2 score, so we can
fairly ask whether ML beats the clinical NEWS2 rule):
    - NEWS2 >= 5 rule          (clinical baseline)
    - Logistic Regression
    - Gaussian Naive Bayes
    - Decision Tree
    - Random Forest

Safety-critical framing: recall (sensitivity) is prioritised because a missed
deterioration (false negative) is far costlier than a false alarm.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, classification_report, roc_auc_score,
                             roc_curve, precision_score, recall_score, f1_score,
                             accuracy_score)

from preprocessing import load, get_classification_features, VITALS, EXTRA

sns.set_theme(style="whitegrid", context="talk")

df = load()
y = df["deterioration_6h"].values
X, cols = get_classification_features(df, include_news=False)  # raw vitals + demographics

X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
    X, y, np.arange(len(df)), test_size=0.30, stratify=y, random_state=42)

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Naive Bayes":         GaussianNB(),
    "Decision Tree":       DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                                  random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=300, max_depth=8,
                                                  class_weight="balanced", random_state=42),
}

# ----- NEWS2 clinical baseline (rule: score >= 5 -> predict deterioration) ----
news_pred_te = (df.iloc[idx_te]["news2"].values >= 5).astype(int)
rows = [{
    "Model": "NEWS2 >=5 (clinical rule)",
    "Accuracy": accuracy_score(y_te, news_pred_te),
    "Precision": precision_score(y_te, news_pred_te),
    "Recall": recall_score(y_te, news_pred_te),
    "F1": f1_score(y_te, news_pred_te),
    "ROC-AUC": roc_auc_score(y_te, df.iloc[idx_te]["news2"].values),
    "CV-Acc(10f)": np.nan,
}]

roc_data = {}
fitted = {}
for name, mdl in models.items():
    mdl.fit(X_tr, y_tr)
    fitted[name] = mdl
    pred = mdl.predict(X_te)
    proba = mdl.predict_proba(X_te)[:, 1]
    cv_acc = cross_val_score(mdl, X, y, cv=cv, scoring="accuracy").mean()
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_te, pred),
        "Precision": precision_score(y_te, pred),
        "Recall": recall_score(y_te, pred),
        "F1": f1_score(y_te, pred),
        "ROC-AUC": roc_auc_score(y_te, proba),
        "CV-Acc(10f)": cv_acc,
    })
    roc_data[name] = roc_curve(y_te, proba)

res = pd.DataFrame(rows).set_index("Model").round(3)
res.to_csv("results/tables/classification_metrics.csv")
print("Classification performance (test set, 30%):")
print(res.to_string())

# ----- ROC curves -----------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 8))
for name, (fpr, tpr, _) in roc_data.items():
    ax.plot(fpr, tpr, lw=2.2, label=f"{name} (AUC={res.loc[name,'ROC-AUC']:.2f})")
# NEWS2 baseline ROC
fpr_n, tpr_n, _ = roc_curve(y_te, df.iloc[idx_te]["news2"].values)
ax.plot(fpr_n, tpr_n, lw=2.2, ls="--", color="black",
        label=f"NEWS2 rule (AUC={res.loc['NEWS2 >=5 (clinical rule)','ROC-AUC']:.2f})")
ax.plot([0,1],[0,1], ls=":", color="grey")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate (Recall)")
ax.set_title("ROC Curves - Deterioration Prediction"); ax.legend(fontsize=12, loc="lower right")
fig.tight_layout()
fig.savefig("results/figures/09_roc_curves.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ----- Confusion matrices (best ML model vs NEWS2 rule) ---------------
best = res.drop("NEWS2 >=5 (clinical rule)")["Recall"].idxmax()
best_pred = fitted[best].predict(X_te)
fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
for ax, (title, pred) in zip(axes,
        [(f"{best} (best recall ML)", best_pred),
         ("NEWS2 >=5 clinical rule", news_pred_te)]):
    cm = confusion_matrix(y_te, pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["No det.", "Deteriorate"],
                yticklabels=["No det.", "Deteriorate"])
    ax.set_title(title); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
fig.suptitle("Confusion Matrices (test set)", fontsize=18, y=1.03)
fig.tight_layout()
fig.savefig("results/figures/10_confusion_matrices.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ----- Feature importance (Random Forest) + Logistic coefficients -----
rf = fitted["Random Forest"]
imp = pd.Series(rf.feature_importances_, index=cols).sort_values(ascending=True)
lr = fitted["Logistic Regression"]
coef = pd.Series(lr.coef_[0], index=cols).sort_values()

fig, axes = plt.subplots(1, 2, figsize=(17, 6.5))
imp.plot.barh(ax=axes[0], color="#2A9D8F")
axes[0].set_title("Random Forest - Feature Importance")
coef.plot.barh(ax=axes[1], color=["#E76F51" if v>0 else "#457B9D" for v in coef.values])
axes[1].set_title("Logistic Regression - Coefficients (scaled)")
axes[1].axvline(0, color="grey", lw=1)
fig.tight_layout()
fig.savefig("results/figures/11_feature_importance.png", dpi=130, bbox_inches="tight")
plt.close(fig)

imp.sort_values(ascending=False).round(3).to_csv("results/tables/rf_feature_importance.csv")
print(f"\nBest-recall ML model: {best}")
print("\nRandom Forest feature importance (top):")
print(imp.sort_values(ascending=False).round(3).to_string())
print("\nClassification done. Figures + tables saved.")
