import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="E-Commerce Customer Analytics",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

[data-testid="stMetric"] {
    background: linear-gradient(135deg, #667eea, #764ba2);
    padding: 20px;
    border-radius: 15px;
    color: white;
    box-shadow: 0px 5px 15px rgba(0,0,0,0.15);
}

[data-testid="stMetricLabel"] {
    color: white !important;
}

[data-testid="stMetricValue"] {
    color: white !important;
}

h1 {
    color: #4a148c;
    font-weight: 800;
}

h2 {
    color: #512da8;
}

h3 {
    color: #673ab7;
}

.sidebar-title {
    font-size: 24px;
    font-weight: bold;
    color: #673ab7;
}

.header-box {
    padding: 25px;
    border-radius: 18px;
    background: linear-gradient(
        135deg,
        #667eea,
        #764ba2,
        #f093fb
    );
    color: white;
    text-align: center;
    margin-bottom: 25px;
}

.header-box h1 {
    color: white;
    font-size: 38px;
}

.header-box p {
    font-size: 18px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class="header-box">

<h1>🛒 E-Commerce Customer Analytics</h1>

<p>
AI-Powered Sales Analytics • RFM Analysis • K-Means Customer Segmentation
</p>

</div>
""", unsafe_allow_html=True)

# =========================================================
# LOAD DATA
# =========================================================

@st.cache_data
def load_data():

    df = pd.read_excel("data/Online Retail.xlsx")

    return df


df = load_data()

# =========================================================
# DATA CLEANING
# =========================================================

df = df.dropna(subset=["CustomerID"])

df = df[df["Quantity"] > 0]

df = df[df["UnitPrice"] > 0]

df = df.drop_duplicates()

df["CustomerID"] = df["CustomerID"].astype(str)

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

df["Revenue"] = df["Quantity"] * df["UnitPrice"]

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.markdown(
    '<div class="sidebar-title">🎛️ Dashboard Controls</div>',
    unsafe_allow_html=True
)

st.sidebar.markdown("---")

country_list = ["All Countries"] + sorted(
    df["Country"].unique().tolist()
)

selected_country = st.sidebar.selectbox(
    "🌍 Select Country",
    country_list
)

if selected_country != "All Countries":

    filtered_df = df[
        df["Country"] == selected_country
    ]

else:

    filtered_df = df.copy()

# =========================================================
# KPI CALCULATIONS
# =========================================================

total_revenue = filtered_df["Revenue"].sum()

total_customers = filtered_df["CustomerID"].nunique()

total_orders = filtered_df["InvoiceNo"].nunique()

total_quantity = filtered_df["Quantity"].sum()

average_order_value = (
    total_revenue / total_orders
    if total_orders > 0
    else 0
)

# =========================================================
# KPI CARDS
# =========================================================

st.subheader("📊 Business Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "💰 Total Revenue",
    f"£{total_revenue:,.0f}"
)

col2.metric(
    "👥 Customers",
    f"{total_customers:,}"
)

col3.metric(
    "🛒 Orders",
    f"{total_orders:,}"
)

col4.metric(
    "📦 Average Order Value",
    f"£{average_order_value:,.2f}"
)

st.markdown("---")

# =========================================================
# MONTHLY REVENUE
# =========================================================

st.subheader("📈 Monthly Revenue Trend")

filtered_df["Month"] = (
    filtered_df["InvoiceDate"]
    .dt.to_period("M")
    .astype(str)
)

monthly_sales = (
    filtered_df
    .groupby("Month")["Revenue"]
    .sum()
    .reset_index()
)

fig_month = px.line(
    monthly_sales,
    x="Month",
    y="Revenue",
    markers=True,
    title="Monthly Revenue"
)

fig_month.update_traces(
    line=dict(width=4)
)

fig_month.update_layout(
    xaxis_title="Month",
    yaxis_title="Revenue",
    template="plotly_white"
)

st.plotly_chart(
    fig_month,
    use_container_width=True
)

# =========================================================
# TOP PRODUCTS + COUNTRY SALES
# =========================================================

col1, col2 = st.columns(2)

# ---------- TOP PRODUCTS ----------

with col1:

    st.subheader("🏆 Top 10 Products")

    top_products = (
        filtered_df
        .groupby("Description")["Revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    fig_products = px.bar(
        top_products,
        x="Revenue",
        y="Description",
        orientation="h",
        title="Top Products by Revenue",
        color="Revenue",
        color_continuous_scale="Viridis"
    )

    fig_products.update_layout(
        yaxis=dict(categoryorder="total ascending"),
        template="plotly_white"
    )

    st.plotly_chart(
        fig_products,
        use_container_width=True
    )


# ---------- COUNTRY SALES ----------

with col2:

    st.subheader("🌍 Top Countries")

    country_sales = (
        filtered_df
        .groupby("Country")["Revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    fig_country = px.bar(
        country_sales,
        x="Revenue",
        y="Country",
        orientation="h",
        title="Top Countries by Revenue",
        color="Revenue",
        color_continuous_scale="Plasma"
    )

    fig_country.update_layout(
        yaxis=dict(categoryorder="total ascending"),
        template="plotly_white"
    )

    st.plotly_chart(
        fig_country,
        use_container_width=True
    )

# =========================================================
# RFM ANALYSIS
# =========================================================

st.markdown("---")

st.subheader("👥 Customer RFM Analysis")

reference_date = (
    filtered_df["InvoiceDate"].max()
    + pd.Timedelta(days=1)
)

rfm = filtered_df.groupby("CustomerID").agg({

    "InvoiceDate":
        lambda x: (reference_date - x.max()).days,

    "InvoiceNo":
        "nunique",

    "Revenue":
        "sum"

})

rfm.columns = [
    "Recency",
    "Frequency",
    "Monetary"
]

# =========================================================
# K-MEANS CLUSTERING
# =========================================================

rfm_features = rfm[
    ["Recency", "Frequency", "Monetary"]
]

scaler = StandardScaler()

rfm_scaled = scaler.fit_transform(
    rfm_features
)

kmeans = KMeans(
    n_clusters=2,
    random_state=42,
    n_init=10
)

rfm["Cluster"] = kmeans.fit_predict(
    rfm_scaled
)

# =========================================================
# CUSTOMER SEGMENT NAMING
# =========================================================

cluster_summary = rfm.groupby(
    "Cluster"
).agg({

    "Recency": "mean",

    "Frequency": "mean",

    "Monetary": "mean"

})

# High value logic
high_value_cluster = (
    cluster_summary["Monetary"]
    .idxmax()
)

rfm["Segment"] = rfm["Cluster"].apply(

    lambda x:
        "🏆 High-Value Customers"
        if x == high_value_cluster
        else "👤 Low-Engagement Customers"
)

# =========================================================
# SEGMENT SUMMARY
# =========================================================

col1, col2 = st.columns(2)

with col1:

    st.subheader("🎯 Customer Segments")

    segment_counts = (
        rfm["Segment"]
        .value_counts()
        .reset_index()
    )

    segment_counts.columns = [
        "Segment",
        "Customers"
    ]

    fig_segments = px.pie(
        segment_counts,
        values="Customers",
        names="Segment",
        title="Customer Segment Distribution",
        hole=0.45,
        color_discrete_sequence=[
            "#667eea",
            "#f093fb"
        ]
    )

    st.plotly_chart(
        fig_segments,
        use_container_width=True
    )


with col2:

    st.subheader("📊 RFM Segment Comparison")

    segment_rfm = rfm.groupby(
        "Segment"
    )[[
        "Recency",
        "Frequency",
        "Monetary"
    ]].mean().reset_index()

    fig_rfm = px.bar(
        segment_rfm,
        x="Segment",
        y="Monetary",
        color="Segment",
        title="Average Customer Spending",
        color_discrete_sequence=[
            "#667eea",
            "#f093fb"
        ]
    )

    st.plotly_chart(
        fig_rfm,
        use_container_width=True
    )

# =========================================================
# SEGMENT FILTER
# =========================================================

st.markdown("---")

st.subheader("🔎 Customer Segment Explorer")

segment_options = [
    "All Customers"
] + sorted(
    rfm["Segment"].unique().tolist()
)

selected_segment = st.selectbox(
    "Select Segment",
    segment_options
)

if selected_segment == "All Customers":

    filtered_rfm = rfm.copy()

else:

    filtered_rfm = rfm[
        rfm["Segment"] == selected_segment
    ]

st.info(
    f"👥 Customers in selection: "
    f"{len(filtered_rfm):,}"
)

# =========================================================
# RFM TABLE
# =========================================================

st.subheader("📋 Customer RFM Details")

display_data = filtered_rfm[
    [
        "Recency",
        "Frequency",
        "Monetary",
        "Segment"
    ]
].copy()

display_data["Monetary"] = (
    display_data["Monetary"]
    .round(2)
)

st.dataframe(
    display_data,
    use_container_width=True
)

# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;">

    <h4>🛒 E-Commerce Customer Analytics</h4>

    <p>
    Built using Python • Pandas • Scikit-Learn • Plotly • Streamlit
    </p>

    <p>
    📊 Data Science & Machine Learning Project
    </p>

    </div>
    """,
    unsafe_allow_html=True
)

st.markdown("---")

st.subheader("🔍 Search Individual Customer")

customer_id = st.text_input(
    "Enter Customer ID",
    placeholder="Example: 12347"
)

if customer_id:

    customer_id = customer_id.strip()

    if customer_id in rfm.index:

        customer = rfm.loc[customer_id]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "📅 Recency",
            f"{int(customer['Recency'])} days"
        )

        col2.metric(
            "🛒 Frequency",
            f"{int(customer['Frequency'])} orders"
        )

        col3.metric(
            "💰 Monetary",
            f"£{customer['Monetary']:,.2f}"
        )

        col4.metric(
            "🏷️ Segment",
            customer["Segment"]
        )

    else:

        st.warning(
            "⚠️ Customer ID not found. "
            "Please enter a valid Customer ID."
        )

        st.markdown("---")

st.subheader("🤖 Machine Learning Model Performance")

from sklearn.metrics import silhouette_score

silhouette = silhouette_score(
    rfm_scaled,
    rfm["Cluster"]
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "🤖 Algorithm",
    "K-Means"
)

col2.metric(
    "🎯 Number of Clusters",
    "2"
)

col3.metric(
    "⭐ Silhouette Score",
    f"{silhouette:.4f}"
)

st.info(
    "A higher Silhouette Score indicates better separation "
    "between customer clusters."
)

st.subheader("💡 Business Insights")

high_value_customers = rfm[
    rfm["Segment"] == "🏆 High-Value Customers"
]

low_value_customers = rfm[
    rfm["Segment"] == "👤 Low-Engagement Customers"
]

st.markdown(
    f"""
    📌 *High-Value Customers:* 
    {len(high_value_customers):,} customers belong to this segment.

    📌 *Low-Engagement Customers:* 
    {len(low_value_customers):,} customers belong to this segment.

    📌 *Marketing Strategy:* 
    High-value customers can be targeted with loyalty rewards,
    personalized offers, and exclusive promotions.

    📌 *Customer Retention:* 
    Low-engagement customers can be targeted with re-engagement
    campaigns and personalized discounts.
    """
)

st.markdown("---")

st.subheader("📥 Download Customer Segmentation Report")

# Prepare downloadable data
download_data = rfm[
    [
        "Recency",
        "Frequency",
        "Monetary",
        "Cluster",
        "Segment"
    ]
].copy()

# Round monetary values
download_data["Monetary"] = download_data["Monetary"].round(2)

# Convert to CSV
csv_file = download_data.to_csv().encode("utf-8")

# Download button
st.download_button(
    label="📥 Download Customer Report",
    data=csv_file,
    file_name="customer_segmentation_report.csv",
    mime="text/csv"
)


