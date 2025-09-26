# scripts/final_report.py

import pandas as pd
import os

# Ensure outputs folder exists
os.makedirs("outputs", exist_ok=True)

# File paths
kmeans_summary_path = "outputs/cluster_summary.csv"
kmeans_spending_path = "outputs/avg_spending.csv"
dbscan_summary_path = "outputs/dbscan_summary.csv"
dbscan_spending_path = "outputs/dbscan_avg_spending.csv"
final_report_path = "outputs/final_report.txt"

with open(final_report_path, "w", encoding="utf-8") as f:
    f.write("===== Customer Segmentation Final Report =====\n\n")

    # --- KMeans Results ---
    if os.path.exists(kmeans_summary_path):
        f.write(" KMeans Clustering Summary:\n")
        kmeans_summary = pd.read_csv(kmeans_summary_path)
        f.write(kmeans_summary.to_string(index=False))
        f.write("\n\n")

    if os.path.exists(kmeans_spending_path):
        f.write(" KMeans Avg Spending:\n")
        kmeans_spending = pd.read_csv(kmeans_spending_path)
        f.write(kmeans_spending.to_string(index=False))
        f.write("\n\n")

    # --- DBSCAN Results ---
    if os.path.exists(dbscan_summary_path):
        f.write(" DBSCAN Clustering Summary:\n")
        dbscan_summary = pd.read_csv(dbscan_summary_path)
        f.write(dbscan_summary.to_string(index=False))
        f.write("\n\n")

    if os.path.exists(dbscan_spending_path):
        f.write(" DBSCAN Avg Spending:\n")
        dbscan_spending = pd.read_csv(dbscan_spending_path)
        f.write(dbscan_spending.to_string(index=False))
        f.write("\n\n")

    # --- Final Insight ---
    f.write(" Final Insight: KMeans is more suitable for customer segmentation here, ")
    f.write("because it forms clear, well-separated clusters.\n")
    f.write(" However, DBSCAN is useful to detect outliers (noise customers) ")
    f.write("that don’t fit well into any cluster.\n")

print(f"Final report saved at {final_report_path}")
