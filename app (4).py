import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ------------------------------------------------------------
# ZUDIO CUSTOMER PURCHASE PATTERN ANALYSIS
# Educational project using synthetic/sample sales data.
# ------------------------------------------------------------
st.set_page_config(
    page_title="Zudio | Customer Insights",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family: 'Inter', sans-serif;}
.stApp {background: #f5f7fb;}
.block-container {padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1500px;}
[data-testid="stSidebar"] {background: #111827;}
[data-testid="stSidebar"] * {color: #f9fafb !important;}
.hero {background: linear-gradient(120deg,#111827,#263449); padding: 28px 32px;
       border-radius: 18px; color: white; margin-bottom: 20px;}
.hero h1 {color:white; font-size: 2.1rem; margin: 0;}
.hero p {color:#d1d5db; margin:8px 0 0 0;}
.kpi {background:white; border:1px solid #e7eaf0; border-radius:14px;
      padding:18px 20px; box-shadow:0 2px 8px rgba(15,23,42,.04);}
.kpi-label {color:#64748b; font-size:.82rem; font-weight:600;}
.kpi-value {color:#111827; font-size:1.65rem; font-weight:800; margin-top:5px;}
.kpi-note {color:#94a3b8; font-size:.75rem; margin-top:3px;}
.section-title {font-size:1.25rem; font-weight:750; color:#111827; margin:12px 0 8px;}
.note {background:#eff6ff; border-left:4px solid #3b82f6; padding:12px 14px;
       border-radius:8px; color:#1e3a8a; font-size:.9rem;}
div[data-testid="stMetric"] {background:white; padding:14px; border:1px solid #e7eaf0;
                             border-radius:12px;}
</style>
""", unsafe_allow_html=True)

DATA_PATH = os.path.join("data", "zudio_diwali_sales.csv")
if not os.path.exists(DATA_PATH):
    DATA_PATH = "zudio_diwali_sales.csv"


@st.cache_data
def load_data(path):
    data = pd.read_csv(path)

    required_columns = [
        "Order_Date", "Order_ID", "Net_Sales_INR", "Age", "Customer_ID",
        "Quantity", "Gender", "City", "MRP_Per_Unit_INR", "Diwali_Offer",
        "Payment_Mode", "Product_Category", "Customer_Name", "Discount_Amount_INR",
        "Product_Name", "Size", "State", "Order_Status"
    ]
    missing = [column for column in required_columns if column not in data.columns]
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing))

    data["Order_Date"] = pd.to_datetime(data["Order_Date"], errors="coerce")
    data = data.drop_duplicates()
    data["Net_Sales_INR"] = pd.to_numeric(data["Net_Sales_INR"], errors="coerce")
    data = data.dropna(subset=["Order_ID", "Order_Date", "Net_Sales_INR", "Customer_ID"])

    data["Year_Month"] = data["Order_Date"].dt.to_period("M").astype(str)
    data["Age_Group"] = pd.cut(
        pd.to_numeric(data["Age"], errors="coerce"),
        bins=[17, 25, 35, 45, 60],
        labels=["18-25", "26-35", "36-45", "46-60"]
    )
    return data


if not os.path.exists(DATA_PATH):
    st.error(
        "Dataset not found. Upload zudio_diwali_sales.csv and place it beside app.py "
        "or inside a folder named data."
    )
    st.stop()

try:
    df = load_data(DATA_PATH)
except Exception as error:
    st.error(f"Could not load the dataset: {error}")
    st.stop()

if df.empty:
    st.error("The dataset contains no valid transaction rows.")
    st.stop()


def money(value):
    return f"₹{value:,.0f}"


def kpi(label, value, note=""):
    st.markdown(
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>',
        unsafe_allow_html=True
    )


def header(title, subtitle):
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True
    )


def build_customer_rfm(data):
    as_of = data["Order_Date"].max() + pd.Timedelta(days=1)
    rfm = data.groupby("Customer_ID").agg(
        Recency=("Order_Date", lambda values: (as_of - values.max()).days),
        Frequency=("Order_ID", "nunique"),
        Monetary=("Net_Sales_INR", "sum"),
        Avg_Order_Value=("Net_Sales_INR", "mean"),
        Total_Quantity=("Quantity", "sum")
    ).reset_index()
    return rfm


@st.cache_resource
def train_models(data):
    rfm = build_customer_rfm(data)
    if len(rfm) < 3:
        raise ValueError("At least 3 unique customers are required for 3-cluster segmentation.")

    rfm_features = ["Recency", "Frequency", "Monetary", "Avg_Order_Value", "Total_Quantity"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(rfm[rfm_features].fillna(0))
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    rfm["Cluster"] = kmeans.fit_predict(X_scaled)

    features = [
        "Age", "Gender", "City", "Quantity", "MRP_Per_Unit_INR",
        "Diwali_Offer", "Payment_Mode"
    ]
    target = "Product_Category"
    model_data = data.dropna(subset=features + [target]).copy()

    if model_data[target].nunique() < 2:
        raise ValueError("At least 2 product categories are required to train the classifier.")

    class_counts = model_data[target].value_counts()
    if class_counts.min() < 2:
        raise ValueError(
            "Each product category needs at least 2 rows for the stratified train/test split."
        )

    X = model_data[features].copy()
    y = model_data[target].copy()
    cat_cols = ["Gender", "City", "Diwali_Offer", "Payment_Mode"]
    num_cols = ["Age", "Quantity", "MRP_Per_Unit_INR"]

    prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])
    model = Pipeline([
        ("prep", prep),
        ("classifier", RandomForestClassifier(
            n_estimators=250, random_state=42, class_weight="balanced"
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, pred)
    return rfm, scaler, kmeans, model, accuracy, y_test, pred, features


try:
    (
        rfm, rfm_scaler, kmeans_model, category_model,
        model_accuracy, y_test, y_pred, model_features
    ) = train_models(df)
except Exception as error:
    st.error(f"Could not train the analysis models: {error}")
    st.info(
        "Check that the CSV has the required columns, at least 3 customers, "
        "and at least 2 records in every product category."
    )
    st.stop()

# Sidebar and filters
st.sidebar.markdown("## 🛍️ ZUDIO INSIGHTS")
st.sidebar.caption("Customer Purchase Pattern Analysis")
page = st.sidebar.radio("NAVIGATION", [
    "Home", "Dashboard", "Customer Analysis", "Product Analysis",
    "Sales Analysis", "Customer Segmentation", "ML Prediction", "Reports"
])
st.sidebar.markdown("---")
st.sidebar.caption(f"Dataset: {len(df):,} sample transactions")
st.sidebar.caption("Academic project • Not an official Zudio platform")

st.sidebar.markdown("### Dashboard filters")
cities = ["All"] + sorted(df["City"].dropna().astype(str).unique().tolist())
selected_city = st.sidebar.selectbox("City", cities)
categories = ["All"] + sorted(df["Product_Category"].dropna().astype(str).unique().tolist())
selected_category = st.sidebar.selectbox("Product category", categories)

date_min = df["Order_Date"].min().date()
date_max = df["Order_Date"].max().date()
date_range = st.sidebar.date_input(
    "Order date range",
    value=(date_min, date_max),
    min_value=date_min,
    max_value=date_max
)

filtered = df.copy()
if selected_city != "All":
    filtered = filtered[filtered["City"].astype(str) == selected_city]
if selected_category != "All":
    filtered = filtered[filtered["Product_Category"].astype(str) == selected_category]
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range
    filtered = filtered[filtered["Order_Date"].dt.date.between(start_date, end_date)]


# ------------------------------------------------------------
# HOME
# ------------------------------------------------------------
if page == "Home":
    header(
        "Customer Purchase Pattern Analysis",
        "A data-driven view of fashion retail sales, customer behaviour and product preferences."
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        kpi("TRANSACTION RECORDS", f"{len(df):,}", "Sample dataset")
    with c2:
        kpi("UNIQUE CUSTOMERS", f"{df.Customer_ID.nunique():,}", "Customer IDs in sample data")
    with c3:
        kpi("PRODUCT CATEGORIES", f"{df.Product_Category.nunique():,}", "Retail categories represented")

    st.markdown("### Project modules")
    cols = st.columns(2)
    modules = [
        ("📊", "Interactive dashboard", "KPIs, sales trends and city/category filters."),
        ("👥", "Customer insights", "Age, gender, repeat purchase and top-customer analysis."),
        ("🧥", "Product insights", "Popular categories, products, sizes and payment methods."),
        ("🧠", "Machine learning", "RFM customer segmentation and category prediction."),
    ]
    for i, (emoji, title, description) in enumerate(modules):
        with cols[i % 2]:
            st.markdown(f"#### {emoji} {title}")
            st.write(description)

    st.markdown(
        '<div class="note"><b>Dataset note:</b> This project uses synthetic educational data '
        'generated for analysis. It is not actual Zudio customer or company data.</div>',
        unsafe_allow_html=True
    )
    st.markdown("### Getting started")
    st.write("Use the navigation menu on the left. Apply city, category and date filters to explore the data.")

# ------------------------------------------------------------
# DASHBOARD
# ------------------------------------------------------------
elif page == "Dashboard":
    header("Sales Dashboard", "Key performance indicators and a snapshot of filtered transactions.")
    if filtered.empty:
        st.warning("No transactions match the selected filters.")
        st.stop()

    total_sales = filtered["Net_Sales_INR"].sum()
    total_orders = filtered["Order_ID"].nunique()
    customers = filtered["Customer_ID"].nunique()
    units = filtered["Quantity"].sum()
    aov = total_sales / max(total_orders, 1)
    discount = filtered["Discount_Amount_INR"].sum()

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        kpi("NET SALES", money(total_sales))
    with k2:
        kpi("ORDERS", f"{total_orders:,}")
    with k3:
        kpi("CUSTOMERS", f"{customers:,}")
    with k4:
        kpi("UNITS SOLD", f"{units:,}")
    with k5:
        kpi("AVG. ORDER VALUE", money(aov))

    left, right = st.columns(2)
    with left:
        monthly = filtered.groupby("Year_Month", as_index=False)["Net_Sales_INR"].sum()
        fig = px.line(monthly, x="Year_Month", y="Net_Sales_INR", markers=True,
                      title="Monthly net sales", template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        cat = filtered.groupby("Product_Category", as_index=False)["Net_Sales_INR"].sum()
        cat = cat.sort_values("Net_Sales_INR", ascending=False)
        fig = px.bar(cat, x="Product_Category", y="Net_Sales_INR", color="Product_Category",
                     title="Sales by product category", template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        city = filtered.groupby("City", as_index=False)["Net_Sales_INR"].sum()
        city = city.sort_values("Net_Sales_INR", ascending=False)
        fig = px.bar(city, x="City", y="Net_Sales_INR", title="City-wise net sales",
                     template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        pay = filtered["Payment_Mode"].value_counts().rename_axis("Payment Mode").reset_index(name="Orders")
        fig = px.pie(pay, names="Payment Mode", values="Orders", hole=.45, title="Payment mode split")
        st.plotly_chart(fig, use_container_width=True)

    st.metric("Total discounts applied", money(discount))

# ------------------------------------------------------------
# CUSTOMER ANALYSIS
# ------------------------------------------------------------
elif page == "Customer Analysis":
    header("Customer Analysis", "Understand customer demographics, order frequency and spending.")
    cust = filtered.groupby("Customer_ID").agg(
        Customer_Name=("Customer_Name", "first"),
        Age=("Age", "median"),
        Gender=("Gender", "first"),
        Orders=("Order_ID", "nunique"),
        Spend=("Net_Sales_INR", "sum"),
        Units=("Quantity", "sum")
    ).reset_index()

    c1, c2, c3 = st.columns(3)
    with c1:
        kpi("CUSTOMERS", f"{cust.Customer_ID.nunique():,}")
    with c2:
        kpi("AVG. CUSTOMER SPEND", money(cust.Spend.mean() if len(cust) else 0))
    with c3:
        kpi("REPEAT CUSTOMERS", f"{(cust.Orders > 1).sum():,}")

    left, right = st.columns(2)
    with left:
        age = filtered.groupby("Age_Group", observed=False)["Net_Sales_INR"].sum().reset_index()
        fig = px.bar(age, x="Age_Group", y="Net_Sales_INR",
                     title="Sales by customer age group", template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        gender = filtered.groupby("Gender", as_index=False)["Net_Sales_INR"].sum()
        fig = px.pie(gender, names="Gender", values="Net_Sales_INR", hole=.4,
                     title="Sales by gender")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Top 10 customers by net sales")
    top = cust.sort_values("Spend", ascending=False).head(10)
    st.dataframe(top, use_container_width=True, hide_index=True)

# ------------------------------------------------------------
# PRODUCT ANALYSIS
# ------------------------------------------------------------
elif page == "Product Analysis":
    header("Product Analysis", "Explore category, product, size and discount performance.")
    left, right = st.columns(2)
    with left:
        cat = filtered.groupby("Product_Category", as_index=False)["Quantity"].sum()
        cat = cat.sort_values("Quantity", ascending=False)
        fig = px.bar(cat, x="Product_Category", y="Quantity", color="Product_Category",
                     title="Units sold by category")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        prod = filtered.groupby("Product_Name", as_index=False)["Net_Sales_INR"].sum()
        prod = prod.nlargest(10, "Net_Sales_INR")
        fig = px.bar(prod, x="Net_Sales_INR", y="Product_Name", orientation="h",
                     title="Top 10 products by revenue")
        st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        size = filtered.groupby("Size", as_index=False)["Quantity"].sum()
        fig = px.bar(size, x="Size", y="Quantity", title="Size-wise units sold")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        offers_data = filtered.groupby("Diwali_Offer", as_index=False)["Net_Sales_INR"].sum()
        fig = px.pie(offers_data, names="Diwali_Offer", values="Net_Sales_INR",
                     title="Revenue by offer")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Product summary")
    product_summary = filtered.groupby(["Product_Category", "Product_Name"]).agg(
        Orders=("Order_ID", "nunique"),
        Units=("Quantity", "sum"),
        Revenue=("Net_Sales_INR", "sum")
    ).reset_index().sort_values("Revenue", ascending=False)
    st.dataframe(product_summary, use_container_width=True, hide_index=True)

# ------------------------------------------------------------
# SALES ANALYSIS
# ------------------------------------------------------------
elif page == "Sales Analysis":
    header("Sales Analysis", "Compare sales by time, geography and payment behaviour.")
    left, right = st.columns(2)
    with left:
        day = filtered.groupby(filtered["Order_Date"].dt.day_name())["Net_Sales_INR"].sum()
        day = day.reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
        day = day.rename_axis("Weekday").reset_index()
        fig = px.bar(day, x="Weekday", y="Net_Sales_INR", title="Sales by weekday")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        state = filtered.groupby("State", as_index=False)["Net_Sales_INR"].sum()
        state = state.sort_values("Net_Sales_INR", ascending=False)
        fig = px.bar(state, x="State", y="Net_Sales_INR", title="State-wise sales")
        st.plotly_chart(fig, use_container_width=True)

    monthly = filtered.groupby("Year_Month", as_index=False).agg(
        Revenue=("Net_Sales_INR", "sum"),
        Orders=("Order_ID", "nunique")
    )
    st.markdown("### Monthly sales table")
    st.dataframe(monthly, use_container_width=True, hide_index=True)

    st.markdown("### Order status")
    status = filtered["Order_Status"].value_counts().rename_axis("Order Status").reset_index(name="Records")
    fig = px.pie(status, names="Order Status", values="Records", hole=.4)
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------
# CUSTOMER SEGMENTATION
# ------------------------------------------------------------
elif page == "Customer Segmentation":
    header("Customer Segmentation", "K-Means clustering on customer-level RFM and purchase features.")
    st.markdown(
        '<div class="note"><b>RFM meaning:</b> Recency = days since last purchase; '
        'Frequency = number of orders; Monetary = total spend.</div>',
        unsafe_allow_html=True
    )

    seg = rfm.copy()
    seg["Segment"] = seg["Cluster"].map({
        0: "Segment 1", 1: "Segment 2", 2: "Segment 3"
    })
    summary = seg.groupby("Segment").agg(
        Customers=("Customer_ID", "count"),
        Avg_Recency=("Recency", "mean"),
        Avg_Frequency=("Frequency", "mean"),
        Avg_Spend=("Monetary", "mean")
    ).reset_index()

    c1, c2, c3 = st.columns(3)
    with c1:
        kpi("CUSTOMER GROUPS", "3", "K-Means clusters")
    with c2:
        kpi("CUSTOMERS SEGMENTED", f"{len(seg):,}")
    with c3:
        kpi("AVG. SPEND", money(seg["Monetary"].mean()))

    left, right = st.columns(2)
    with left:
        fig = px.scatter(seg, x="Frequency", y="Monetary", color="Segment",
                         size="Total_Quantity", hover_data=["Customer_ID", "Recency"],
                         title="Customer segments: frequency vs spend")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.bar(summary, x="Segment", y="Customers", color="Segment",
                     title="Customers in each segment")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Segment profile")
    st.dataframe(summary.round(2), use_container_width=True, hide_index=True)
    st.markdown("### Customer-level segment assignments")
    st.dataframe(seg.sort_values("Monetary", ascending=False),
                 use_container_width=True, hide_index=True)

# ------------------------------------------------------------
# ML PREDICTION
# ------------------------------------------------------------
elif page == "ML Prediction":
    header("Machine Learning Prediction",
           "Random Forest model to estimate a likely product category.")
    st.markdown(
        '<div class="note">The model is trained on the synthetic sample dataset. '
        'Its score measures performance on a held-out test split of that dataset and '
        'should not be treated as real-world retail accuracy.</div>',
        unsafe_allow_html=True
    )
    st.metric("Held-out test accuracy", f"{model_accuracy:.1%}")

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.slider("Customer age", 18, 55, 28)
            gender_options = sorted(df["Gender"].dropna().astype(str).unique().tolist())
            gender = st.selectbox("Gender", gender_options)
            city_options = sorted(df["City"].dropna().astype(str).unique().tolist())
            city = st.selectbox("City", city_options)
        with c2:
            quantity = st.slider("Quantity", 1, 4, 2)
            price_options = sorted(pd.to_numeric(df["MRP_Per_Unit_INR"], errors="coerce").dropna().unique().tolist())
            price_index = min(5, len(price_options) - 1)
            price = st.selectbox("Price per unit (₹)", price_options, index=price_index)
        with c3:
            offer_options = sorted(df["Diwali_Offer"].dropna().astype(str).unique().tolist())
            offer = st.selectbox("Offer", offer_options)
            payment_options = sorted(df["Payment_Mode"].dropna().astype(str).unique().tolist())
            payment = st.selectbox("Payment mode", payment_options)

        submitted = st.form_submit_button("Predict product category", type="primary")

    if submitted:
        sample = pd.DataFrame([{
            "Age": age,
            "Gender": gender,
            "City": city,
            "Quantity": quantity,
            "MRP_Per_Unit_INR": price,
            "Diwali_Offer": offer,
            "Payment_Mode": payment
        }])
        predicted = category_model.predict(sample)[0]
        probabilities = category_model.predict_proba(sample)[0]
        classes = category_model.named_steps["classifier"].classes_
        result = pd.DataFrame({
            "Category": classes,
            "Model probability": probabilities
        }).sort_values("Model probability", ascending=False)

        st.success(f"Model's predicted category: {predicted}")
        fig = px.bar(result, x="Category", y="Model probability",
                     title="Model category scores")
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("Model evaluation details"):
        st.write("Classification report")
        st.code(classification_report(y_test, y_pred, zero_division=0))
        cm = confusion_matrix(y_test, y_pred, labels=category_model.classes_)
        fig = px.imshow(
            cm,
            x=category_model.classes_,
            y=category_model.classes_,
            labels=dict(x="Predicted", y="Actual", color="Count"),
            title="Confusion matrix",
            text_auto=True
        )
        st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------
# REPORTS
# ------------------------------------------------------------
elif page == "Reports":
    header("Reports & Downloads", "Export the filtered data and summary tables.")
    if filtered.empty:
        st.warning("No data available for the selected filters.")
    else:
        summary = pd.DataFrame({
            "Metric": [
                "Net Sales (INR)", "Orders", "Customers", "Units Sold",
                "Discount (INR)", "Average Order Value (INR)"
            ],
            "Value": [
                filtered.Net_Sales_INR.sum(),
                filtered.Order_ID.nunique(),
                filtered.Customer_ID.nunique(),
                filtered.Quantity.sum(),
                filtered.Discount_Amount_INR.sum(),
                filtered.Net_Sales_INR.sum() / max(filtered.Order_ID.nunique(), 1)
            ]
        })

        st.markdown("### KPI summary")
        st.dataframe(summary, use_container_width=True, hide_index=True)

        st.download_button(
            "⬇ Download filtered transactions (CSV)",
            filtered.to_csv(index=False).encode("utf-8"),
            "zudio_filtered_transactions.csv",
            "text/csv"
        )
        st.download_button(
            "⬇ Download KPI summary (CSV)",
            summary.to_csv(index=False).encode("utf-8"),
            "zudio_kpi_summary.csv",
            "text/csv"
        )

        category_report = filtered.groupby("Product_Category", as_index=False).agg(
            Revenue=("Net_Sales_INR", "sum"),
            Units=("Quantity", "sum"),
            Orders=("Order_ID", "nunique")
        )
        st.download_button(
            "⬇ Download category report (CSV)",
            category_report.to_csv(index=False).encode("utf-8"),
            "zudio_category_report.csv",
            "text/csv"
        )

        st.markdown("### Preview")
        st.dataframe(filtered.head(30), use_container_width=True, hide_index=True)

st.sidebar.markdown("---")
st.sidebar.caption("Built with Python • Streamlit • Plotly • Scikit-learn")
