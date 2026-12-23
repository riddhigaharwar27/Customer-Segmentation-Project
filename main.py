import pandas as pd

# Load dataset
df = pd.read_excel("data/Online Retail.xlsx")

print("Original dataset shape:")
print(df.shape)

# 1. Check duplicate rows
print("\nDuplicate rows:")
print(df.duplicated().sum())

# 2. Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# 3. Remove rows where CustomerID is missing
df = df.dropna(subset=["CustomerID"])

# 4. Remove invalid quantity values
df = df[df["Quantity"] > 0]

# 5. Remove invalid price values
df = df[df["UnitPrice"] > 0]

# 6. Remove duplicate rows
df = df.drop_duplicates()

# 7. Convert CustomerID to string
df["CustomerID"] = df["CustomerID"].astype(str)

# 8. Convert InvoiceDate to datetime
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# 9. Create Revenue column
df["Revenue"] = df["Quantity"] * df["UnitPrice"]

print("\nCleaned dataset shape:")
print(df.shape)

print("\nFirst 5 cleaned records:")
print(df.head())

print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nTotal Revenue:")
print(df["Revenue"].sum())

print("\nTotal Customers:")
print(df["CustomerID"].nunique())

import matplotlib.pyplot as plt
import seaborn as sns

# 1. Total Revenue
total_revenue = df["Revenue"].sum()

print("\n========== SALES ANALYSIS ==========")
print("Total Revenue:", round(total_revenue, 2))


# 2. Total Customers
total_customers = df["CustomerID"].nunique()

print("Total Customers:", total_customers)


# 3. Total Orders
total_orders = df["InvoiceNo"].nunique()

print("Total Orders:", total_orders)


# ==========================================
# MONTHLY SALES
# ==========================================

df["Month"] = df["InvoiceDate"].dt.to_period("M")

monthly_sales = df.groupby("Month")["Revenue"].sum()

print("\nMonthly Sales:")
print(monthly_sales)


# Plot Monthly Sales

plt.figure(figsize=(12, 6))

monthly_sales.plot(kind="line", marker="o")

plt.title("Monthly Revenue")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()


# ==========================================
# TOP 10 PRODUCTS
# ==========================================

top_products = (
    df.groupby("Description")["Revenue"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\nTop 10 Products:")
print(top_products)


# Plot Top Products

plt.figure(figsize=(10, 6))

top_products.sort_values().plot(kind="barh")

plt.title("Top 10 Products by Revenue")
plt.xlabel("Revenue")
plt.ylabel("Product")

plt.tight_layout()
plt.show()


# ==========================================
# TOP 10 CUSTOMERS
# ==========================================

top_customers = (
    df.groupby("CustomerID")["Revenue"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\nTop 10 Customers:")
print(top_customers)


# Plot Top Customers

plt.figure(figsize=(10, 6))

top_customers.sort_values().plot(kind="barh")

plt.title("Top 10 Customers by Revenue")
plt.xlabel("Revenue")
plt.ylabel("Customer ID")

plt.tight_layout()
plt.show()


# ==========================================
# SALES BY COUNTRY
# ==========================================

country_sales = (
    df.groupby("Country")["Revenue"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\nTop 10 Countries by Revenue:")
print(country_sales)


# Plot Country Sales

plt.figure(figsize=(10, 6))

sns.barplot(
    x=country_sales.values,
    y=country_sales.index
)

plt.title("Top 10 Countries by Revenue")
plt.xlabel("Revenue")
plt.ylabel("Country")

plt.tight_layout()
plt.show()

import pandas as pd

# Reference date
reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

# Calculate RFM values
rfm = df.groupby("CustomerID").agg({
    "InvoiceDate": lambda x: (reference_date - x.max()).days,
    "InvoiceNo": "nunique",
    "Revenue": "sum"
})

# Rename columns
rfm.columns = ["Recency", "Frequency", "Monetary"]

# Display RFM data
print("\n========== RFM ANALYSIS ==========")
print(rfm.head())

print("\nRFM Dataset Shape:")
print(rfm.shape)

print("\nRFM Statistics:")
print(rfm.describe())

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Select RFM features
rfm_data = rfm[["Recency", "Frequency", "Monetary"]]

# Scale data
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm_data)

# Apply K-Means
kmeans = KMeans(n_clusters=4, random_state=42)

# Create clusters
rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

# Display customers with cluster number
print("\nCustomer Segments:")
print(rfm.head())

# Number of customers in each cluster
print("\nCluster Count:")
print(rfm["Cluster"].value_counts())

plt.figure(figsize=(10,6))

plt.scatter(
    rfm["Frequency"],
    rfm["Monetary"],
    c=rfm["Cluster"]
)

plt.xlabel("Frequency")
plt.ylabel("Monetary")
plt.title("Customer Segmentation")

plt.show()

from sklearn.metrics import silhouette_score

# Test different numbers of clusters
silhouette_scores = []

for k in range(2, 11):

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(rfm_scaled)

    score = silhouette_score(rfm_scaled, labels)

    silhouette_scores.append(score)

    print(f"K = {k}, Silhouette Score = {score:.4f}")


# Find the best K
best_k = range(2, 11)[silhouette_scores.index(max(silhouette_scores))]

print("\nBest number of clusters:", best_k)
print(
    "Best Silhouette Score:",
    round(max(silhouette_scores), 4)
)

final_kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

rfm["Cluster"] = final_kmeans.fit_predict(rfm_scaled)

# Display cluster summary
cluster_summary = rfm.groupby("Cluster").agg({
    "Recency": "mean",
    "Frequency": "mean",
    "Monetary": "mean"
}).round(2)

print("\n========== FINAL CUSTOMER SEGMENTS ==========")
print(cluster_summary)

print("\nNumber of customers in each segment:")
print(rfm["Cluster"].value_counts())

import matplotlib.pyplot as plt

# Count customers in each cluster
cluster_counts = rfm["Cluster"].value_counts().sort_index()

# Create bar chart
plt.figure(figsize=(8, 5))

plt.bar(
    cluster_counts.index.astype(str),
    cluster_counts.values
)

plt.title("Number of Customers in Each Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.show()

cluster_summary.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("RFM Values by Customer Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Average Value")
plt.xticks(rotation=0)

plt.tight_layout()
plt.show()