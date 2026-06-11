"""
Method 1 - Clustering (Unsupervised): discover natural physiological states.
Algorithms (all from the course syllabus): K-Means (with Elbow / WSS),
DBSCAN, and Agglomerative (Ward) Hierarchical clustering.

Cluster quality is assessed with course-level tools only: cluster profiles
(mean vitals), a cross-tabulation against the latent state, and the
deterioration rate per cluster.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

from preprocessing import load, get_clustering_features, VITALS

sns.set_theme(style="whitegrid", context="talk")

df = load()
X, imputer, scaler = get_clustering_features(df)

# ----------------------------------------------------------------------
# 1. Choose k with the Elbow method (Within-cluster Sum of Squares)
# ----------------------------------------------------------------------
ks = range(1, 9)
wss = []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    wss.append(km.inertia_)

fig, ax = plt.subplots(figsize=(9, 6))
ax.plot(list(ks), wss, "o-", color="#1D3557", lw=2, ms=9)
ax.axvline(3, color="#E63946", ls="--", lw=2, label="chosen k = 3")
ax.set_xlabel("Number of clusters k"); ax.set_ylabel("WSS (inertia)")
ax.set_title("Elbow Method for Selecting k"); ax.legend()
fig.tight_layout()
fig.savefig("results/figures/05_kmeans_elbow.png", dpi=130, bbox_inches="tight")
plt.close(fig)
print(f"WSS (k=1..8): {[round(w) for w in wss]}")

# ----------------------------------------------------------------------
# 2. Final K-Means (k=3: stable / deteriorating / critical)
# ----------------------------------------------------------------------
K = 3
km = KMeans(n_clusters=K, n_init=20, random_state=42).fit(X)
df["kmeans"] = km.labels_

centers = scaler.inverse_transform(km.cluster_centers_)
profile = pd.DataFrame(centers, columns=VITALS).round(1)
profile["n"] = pd.Series(km.labels_).value_counts().sort_index().values
profile["mean_news2"] = [df.loc[df.kmeans == c, "news2"].mean().round(1) for c in range(K)]
profile["deteriorate_%"] = [round(100*df.loc[df.kmeans == c, "deterioration_6h"].mean(),1) for c in range(K)]
profile.to_csv("results/tables/kmeans_cluster_profile.csv")
print("\nK-Means cluster profile:\n", profile)

# Cross-tab vs latent state (validation with a basic contingency table)
ct = pd.crosstab(df["kmeans"], df["_state"])
ct.to_csv("results/tables/kmeans_vs_truestate.csv")
print("\nK-Means cluster vs latent state cross-tab:\n", ct)

# ----------------------------------------------------------------------
# 3. DBSCAN (eps selected by examining a range of values)
# ----------------------------------------------------------------------
db = DBSCAN(eps=0.9, min_samples=8).fit(X)
df["dbscan"] = db.labels_
n_clusters_db = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
n_noise = int((db.labels_ == -1).sum())
noise_det = 100*df.loc[df.dbscan == -1, "deterioration_6h"].mean()
print(f"\nDBSCAN (eps=0.9, min_samples=8): {n_clusters_db} clusters, "
      f"{n_noise} noise points ({100*n_noise/len(df):.1f}%)")
print(f"Deterioration rate among noise points: {noise_det:.1f}% "
      f"(vs {100*df.deterioration_6h.mean():.1f}% overall)")

# ----------------------------------------------------------------------
# 4. Hierarchical (Ward) + dendrogram
# ----------------------------------------------------------------------
agg = AgglomerativeClustering(n_clusters=3, linkage="ward").fit(X)
df["hierarchical"] = agg.labels_
rng = np.random.default_rng(0)
samp = rng.choice(len(X), 60, replace=False)
Z = linkage(X[samp], method="ward")
fig, ax = plt.subplots(figsize=(15, 7))
dendrogram(Z, ax=ax, color_threshold=0.7*max(Z[:,2]), no_labels=True)
ax.set_title("Hierarchical Clustering Dendrogram (Ward, 60-patient sample)", fontsize=18)
ax.set_xlabel("Patients"); ax.set_ylabel("Distance")
fig.tight_layout()
fig.savefig("results/figures/06_dendrogram.png", dpi=130, bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------------
# 5. Cluster visualisation on two real vital signs (no PCA)
# ----------------------------------------------------------------------
plot_df = df.copy()
plot_df["rr"] = plot_df["rr"].fillna(plot_df["rr"].median())
plot_df["spo2"] = plot_df["spo2"].fillna(plot_df["spo2"].median())
fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
sns.scatterplot(data=plot_df, x="rr", y="spo2", hue=plot_df["kmeans"].astype(str),
                palette="tab10", s=26, ax=axes[0], legend="brief")
axes[0].set_title("K-Means clusters"); axes[0].set_xlabel("Respiratory rate (/min)")
axes[0].set_ylabel("SpO2 (%)"); axes[0].legend(title="cluster")
sns.scatterplot(data=plot_df, x="rr", y="spo2", hue=plot_df["_state"].astype(str),
                palette="Set2", s=26, ax=axes[1], legend="brief")
axes[1].set_title("True latent state (validation)"); axes[1].set_xlabel("Respiratory rate (/min)")
axes[1].set_ylabel("SpO2 (%)"); axes[1].legend(title="state")
fig.suptitle("Clusters on Two Key Vital Signs", fontsize=18, y=1.03)
fig.tight_layout()
fig.savefig("results/figures/07_cluster_scatter.png", dpi=130, bbox_inches="tight")
plt.close(fig)

df[["patient_id","kmeans","dbscan","hierarchical"]].to_csv(
    "results/tables/cluster_assignments.csv", index=False)
print("\nClustering done. Figures + tables saved.")
