import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN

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

# 4. Apply DBSCAN
db = DBSCAN(eps=0.5, min_samples=5)  # eps = neighborhood radius
labels = db.fit_predict(X_scaled)

df["DBSCAN_Cluster"] = labels

print("🔹 Cluster labels:", set(labels))

# 5. Plot clusters
plt.figure(figsize=(8, 6))
plt.scatter(df[features[0]], df[features[1]], c=df["DBSCAN_Cluster"], cmap="tab10")
plt.title("DBSCAN Clustering")
plt.xlabel(features[0])
plt.ylabel(features[1])
plt.savefig(os.path.join(FIGURE_DIR, "dbscan_clusters.png"))
plt.close()
print("📊 Saved dbscan_clusters.png")

# 6. Cluster summary
summary = df.groupby("DBSCAN_Cluster")[features].agg(["mean", "count"]).round(2)
summary.to_csv(os.path.join(OUTPUT_DIR, "dbscan_summary.csv"))
print("📄 Saved dbscan_summary.csv")

# 7. Average spending per cluster
avg_spending = df.groupby("DBSCAN_Cluster")["Spending Score (1-100)"].mean().round(2)
avg_spending.to_csv(os.path.join(OUTPUT_DIR, "dbscan_avg_spending.csv"))
print("📄 Saved dbscan_avg_spending.csv")

print("\n🎉 DBSCAN clustering done! Check outputs/ for results.")
