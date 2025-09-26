# scripts/save_report.py

import pandas as pd
import os

# Input aur output paths
summary_path = "outputs/cluster_summary.csv"
report_path = "outputs/customer_segmentation_report.txt"

# Multi-level header handle karna
df = pd.read_csv(summary_path, header=[0, 1], index_col=0)

report_lines = []
report_lines.append("Customer Segmentation Report")
report_lines.append("=" * 30 + "\n")
report_lines.append("Cluster Analysis:\n")

# Har cluster ka data loop se likho
for cluster, row in df.iterrows():
    income_mean = row[("Annual Income (k$)", "mean")]
    spending_mean = row[("Spending Score (1-100)", "mean")]
    size = row[("Annual Income (k$)", "count")]

    report_lines.append(f"Cluster {cluster}:")
    report_lines.append(f"- Avg Income: {income_mean:.2f} k$")
    report_lines.append(f"- Avg Spending Score: {spending_mean:.2f}")
    report_lines.append(f"- Size: {size}\n")

# Business insights
report_lines.append("Business Insights (General):")
report_lines.append("- High income + high spending → Premium customers, best for loyalty programs.")
report_lines.append("- Low income + high spending → Impulsive buyers, target with promotions.")
report_lines.append("- High income + low spending → Cautious savers, offer value-for-money plans.")
report_lines.append("- Moderate income + moderate spending → Average customers, stable group.")
report_lines.append("- Low income + low spending → Budget-conscious, focus on affordable products.")

# Save file
with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"📄 Report saved at {report_path}")
