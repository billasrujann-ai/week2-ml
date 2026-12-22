from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

OUT_DIR = Path(__file__).resolve().parent

# 1. Generate 300 points with 4 centers
X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.9, random_state=7)

k_values = list(range(2, 9))
inertias = []
sil_scores = []

for k in k_values:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X, labels))

metrics_df = pd.DataFrame({
    "k": k_values,
    "inertia": np.round(inertias, 2),
    "silhouette_score": np.round(sil_scores, 4),
})
print("=== K-Means Metrics (k=2..8) ===")
print(metrics_df.to_string(index=False))

best_k = int(k_values[int(np.argmax(sil_scores))])
best_sil = max(sil_scores)
print(f"\nBest k by silhouette: {best_k} (score: {best_sil:.4f})")

# 2. Elbow & Silhouette plots
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(k_values, inertias, marker="o")
axes[0].set_title("Elbow Method (Inertia)")
axes[0].set_xlabel("k")
axes[0].set_ylabel("Inertia")
axes[0].grid(True, alpha=0.3)

axes[1].plot(k_values, sil_scores, marker="o")
axes[1].axvline(best_k, linestyle="--", label=f"Best k={best_k}")
axes[1].set_title("Silhouette Score vs k")
axes[1].set_xlabel("k")
axes[1].set_ylabel("Silhouette Score")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig(OUT_DIR / "kmeans_elbow_silhouette.png", dpi=150)

# 3. Final clusters with centroids
final_km = KMeans(n_clusters=best_k, n_init=10, random_state=42)
final_labels = final_km.fit_predict(X)

plt.figure(figsize=(7.5, 5.5))
plt.scatter(X[:, 0], X[:, 1], c=final_labels, cmap="tab10", s=30, alpha=0.8)
plt.scatter(
    final_km.cluster_centers_[:, 0],
    final_km.cluster_centers_[:, 1],
    c="black",
    marker="X",
    s=180,
    label="Centroids",
)
plt.title(f"K-Means Clusters (k={best_k})")
plt.legend()
plt.tight_layout()
fig_path = OUT_DIR / "kmeans_clusters.png"
plt.savefig(fig_path, dpi=150)

# 4. Mall Customers style segmentation (Annual Income, Spending Score)
rng = np.random.default_rng(42)
segments = [
    (25, 20, 6),
    (28, 80, 6),
    (55, 50, 7),
    (85, 82, 7),
    (85, 20, 7),
]
rows = []
for inc_mean, sp_mean, std in segments:
    n = 40
    inc = np.clip(rng.normal(inc_mean, std, n), 15, 135)
    sp = np.clip(rng.normal(sp_mean, std, n), 1, 99)
    rows.append(np.column_stack([inc, sp]))

mall_df = pd.DataFrame(
    np.vstack(rows),
    columns=["annual_income_k", "spending_score"],
)
scaler = StandardScaler()
mall_scaled = scaler.fit_transform(mall_df)

mall_km = KMeans(n_clusters=5, n_init=10, random_state=42)
mall_df["cluster"] = mall_km.fit_predict(mall_scaled)

summary = mall_df.groupby("cluster")[["annual_income_k", "spending_score"]].mean().round(1)
print("\n=== Mall Customers Cluster Centers ===")
print(summary.to_string())

plt.figure(figsize=(7.5, 5.5))
plt.scatter(
    mall_df["annual_income_k"],
    mall_df["spending_score"],
    c=mall_df["cluster"],
    cmap="Set1",
    s=30,
    alpha=0.8,
)
centers_orig = scaler.inverse_transform(mall_km.cluster_centers_)
plt.scatter(
    centers_orig[:, 0],
    centers_orig[:, 1],
    c="black",
    marker="X",
    s=180,
    label="Centroids",
)
plt.title("Mall Customers Segmentation (k=5)")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "mall_customers_clusters.png", dpi=150)
print(f"\nSaved plots in {OUT_DIR}")