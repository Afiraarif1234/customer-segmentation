import streamlit as st
import pandas as pd
import os

# Paths
kmeans_summary_path = "outputs/cluster_summary.csv"
kmeans_spending_path = "outputs/avg_spending.csv"
dbscan_summary_path = "outputs/dbscan_summary.csv"
dbscan_spending_path = "outputs/dbscan_avg_spending.csv"
final_report_path = "outputs/final_report.txt"

# Images
elbow_path = "outputs/elbow.png"
silhouette_path = "outputs/silhouette.png"
clusters_path = "outputs/clusters.png"
dbscan_clusters_path = "outputs/dbscan_clusters.png"

st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")

st.title("📊 Customer Segmentation Dashboard")

# --- KMeans Section ---
st.header("🔹 KMeans Clustering Results")

col1, col2 = st.columns(2)

with col1:
    if os.path.exists(elbow_path):
        st.image(elbow_path, caption="Elbow Method", use_column_width=True)
    if os.path.exists(silhouette_path):
        st.image(silhouette_path, caption="Silhouette Score", use_column_width=True)

with col2:
    if os.path.exists(clusters_path):
        st.image(clusters_path, caption="KMeans Clusters", use_column_width=True)

if os.path.exists(kmeans_summary_path):
    st.subheader("📄 KMeans Summary")
    kmeans_summary = pd.read_csv(kmeans_summary_path)
    st.dataframe(kmeans_summary)

if os.path.exists(kmeans_spending_path):
    st.subheader("💰 KMeans Avg Spending")
    kmeans_spending = pd.read_csv(kmeans_spending_path)
    st.dataframe(kmeans_spending)

# --- DBSCAN Section ---
st.header("🔹 DBSCAN Clustering Results")

if os.path.exists(dbscan_clusters_path):
    st.image(dbscan_clusters_path, caption="DBSCAN Clusters", use_column_width=True)

if os.path.exists(dbscan_summary_path):
    st.subheader("📄 DBSCAN Summary")
    dbscan_summary = pd.read_csv(dbscan_summary_path)
    st.dataframe(dbscan_summary)

if os.path.exists(dbscan_spending_path):
    st.subheader("💰 DBSCAN Avg Spending")
    dbscan_spending = pd.read_csv(dbscan_spending_path)
    st.dataframe(dbscan_spending)

# --- Final Insight ---
st.header("🎯 Final Insight")
if os.path.exists(final_report_path):
    with open(final_report_path, "r", encoding="utf-8") as f:
        insight = f.read().splitlines()[-3:]  # last 3 lines
        st.success("\n".join(insight))
