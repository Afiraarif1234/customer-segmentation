import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Paths
DATA_PATH = os.path.join("data", "Mall_Customers.csv")
OUTPUT_DIR = os.path.join("outputs")
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")

os.makedirs(FIGURE_DIR, exist_ok=True)

# 1. Load dataset
df = pd.read_csv(DATA_PATH)
print("✅ Dataset loaded:", df.shape)

# 2. Select features
features = ['Annual Income (k$)', 'Spending Score (1-100)']
X = df[features].values

# 3. Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Elbow Method
inertia = []
K = range(1, 11)
for k in K:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)

plt.figure()
plt.plot(K, inertia, marker='o')
plt.title("Elbow Method")
plt.xlabel("k")
plt.ylabel("Inertia")
plt.savefig(os.path.join(FIGURE_DIR, "elbow.png"))
plt.close()
print("📊 Saved elbow.png")

# 5. Silhouette Scores
sil_scores = []
K2 = range(2, 11)
for k in K2:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    sil_scores.append(silhouette_score(X_scaled, labels))

best_k = K2[sil_scores.index(max(sil_scores))]
print("⭐ Best k by silhouette:", best_k)

plt.figure()
plt.plot(list(K2), sil_scores, marker='o')
plt.title("Silhouette Scores")
plt.xlabel("k")
plt.ylabel("Score")
plt.savefig(os.path.join(FIGURE_DIR, "silhouette.png"))
plt.close()
print("📊 Saved silhouette.png")

# 6. Final KMeans
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# 7. Plot clusters
centroids = scaler.inverse_transform(kmeans.cluster_centers_)
plt.figure()
plt.scatter(df[features[0]], df[features[1]], c=df["Cluster"], cmap="tab10")
plt.scatter(centroids[:,0], centroids[:,1], marker="X", s=200, c="red")
plt.title(f"KMeans Clusters (k={best_k})")
plt.xlabel(features[0])
plt.ylabel(features[1])
plt.savefig(os.path.join(FIGURE_DIR, "clusters.png"))
plt.close()
print("📊 Saved clusters.png")

# 8. Cluster summary
summary = df.groupby("Cluster")[features].agg(["mean","count"]).round(2)
summary.to_csv(os.path.join(OUTPUT_DIR, "cluster_summary.csv"))
print("📄 Saved cluster_summary.csv")

# 9. Average spending per cluster
avg_spending = df.groupby("Cluster")["Spending Score (1-100)"].mean().round(2)
avg_spending.to_csv(os.path.join(OUTPUT_DIR, "avg_spending.csv"))
print("📄 Saved avg_spending.csv")

print("\n🎉 Done! Check outputs/ for results.")
