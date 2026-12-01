import os
import io
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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
    data["Order_Date"] = pd.to_datetime(data["Order_Date"], errors="coerce")
    data = data.drop_duplicates()
    data = data.dropna(subset=["Order_ID", "Order_Date", "Net_Sales_INR"])
    data["Year_Month"] = data["Order_Date"].dt.to_period("M").astype(str)
    data["Age_Group"] = pd.cut(
        data["Age"], bins=[17,25,35,45,60],
        labels=["18-25","26-35","36-45","46-55"]
    )
    return data

if not os.path.exists(DATA_PATH):
    st.error("Dataset not found. Place zudio_diwali_sales.csv inside the data/ folder.")
    st.stop()

df = load_data(DATA_PATH)

def money(x):
    return f"₹{x:,.0f}"

def kpi(label, value, note=""):
    st.markdown(
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>',
        unsafe_allow_html=True
    )

def header(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def build_customer_rfm(data):
    as_of = data["Order_Date"].max() + pd.Timedelta(days=1)
    rfm = data.groupby("Customer_ID").agg(
        Recency=("Order_Date", lambda x: (as_of - x.max()).days),
        Frequency=("Order_ID", "nunique"),
        Monetary=("Net_Sales_INR", "sum"),
        Avg_Order_Value=("Net_Sales_INR", "mean"),
        Total_Quantity=("Quantity", "sum")
    ).reset_index()
    return rfm

@st.cache_resource
def train_models(data):
    # RFM customer segmentation
    rfm = build_customer_rfm(data)
    rfm_features = ["Recency", "Frequency", "Monetary", "Avg_Order_Value", "Total_Quantity"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(rfm[rfm_features])
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    rfm["Cluster"] = kmeans.fit_predict(X_scaled)

    # Product category classifier; use only order-level fields available at prediction time.
    features = ["Age", "Gender", "City", "Quantity", "MRP_Per_Unit_INR",
                "Diwali_Offer", "Payment_Mode"]
    target = "Product_Category"
    X = data[features].copy()
    y = data[target].copy()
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

rfm, rfm_scaler, kmeans_model, category_model, model_accuracy, y_test, y_pred, model_features = train_models(df)

# Sidebar and filters
st.sidebar.markdown("## 🛍️ ZUDIO INSIGHTS")
st.sidebar.caption("Customer Purchase Pattern Analysis")
page = st.sidebar.radio("NAVIGATION", [
    "Home", "Dashboard", "Customer Analysis", "Product Analysis",
    "Sales Analysis", "Customer Segmentation", "ML Prediction", "Reports"
])
st.sidebar.markdown("---")
st.sidebar.caption("Dataset: 1,500 synthetic sample transactions")
st.sidebar.caption("Academic project • Not an official Zudio platform")

st.sidebar.markdown("### Dashboard filters")
cities = ["All"] + sorted(df["City"].dropna().unique().tolist())
selected_city = st.sidebar.selectbox("City", cities)
categories = ["All"] + sorted(df["Product_Category"].dropna().unique().tolist())
selected_category = st.sidebar.selectbox("Product category", categories)
date_min, date_max = df["Order_Date"].min().date(), df["Order_Date"].max().date()
date_range = st.sidebar.date_input("Order date range", value=(date_min, date_max),
                                   min_value=date_min, max_value=date_max)

filtered = df.copy()
if selected_city != "All":
    filtered = filtered[filtered["City"] == selected_city]
if selected_category != "All":
    filtered = filtered[filtered["Product_Category"] == selected_category]
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range
    filtered = filtered[filtered["Order_Date"].dt.date.between(start_date, end_date)]

# ------------------------------------------------------------
# HOME
# ------------------------------------------------------------
if page == "Home":
    header("Customer Purchase Pattern Analysis",
           "A data-driven view of fashion retail sales, customer behaviour and product preferences.")
    c1, c2, c3 = st.columns(3)
    with c1:
        kpi("TRANSACTION RECORDS", f"{len(df):,}", "Original 1,500-row sample dataset")
    with c2:
        kpi("UNIQUE CUSTOMERS", f"{df.Customer_ID.nunique():,}", "Customer IDs in sample data")
    with c3:
        kpi("PRODUCT CATEGORIES", f"{df.Product_Category.nunique():,}", "Retail categories represented")
    st.markdown("### Project modules")
    cols = st.columns(2)
    modules = [
        ("📊","Interactive dashboard","KPIs, sales trends and city/category filters."),
        ("👥","Customer insights","Age, gender, repeat purchase and top-customer analysis."),
        ("🧥","Product insights","Popular categories, products, sizes and payment methods."),
        ("🧠","Machine learning","RFM customer segmentation and category prediction."),
    ]
    for i, (emoji, title, desc) in enumerate(modules):
        with cols[i % 2]:
            st.markdown(f"#### {emoji} {title}")
            st.write(desc)
    st.markdown('<div class="note"><b>Dataset note:</b> This project uses synthetic educational data generated for analysis. It is not actual Zudio customer or company data.</div>', unsafe_allow_html=True)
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
    k1,k2,k3,k4,k5 = st.columns(5)
    with k1: kpi("NET SALES", money(total_sales))
    with k2: kpi("ORDERS", f"{total_orders:,}")
    with k3: kpi("CUSTOMERS", f"{customers:,}")
    with k4: kpi("UNITS SOLD", f"{units:,}")
    with k5: kpi("AVG. ORDER VALUE", money(aov))
    left, right = st.columns(2)
    with left:
        monthly = filtered.groupby("Year_Month", as_index=False)["Net_Sales_INR"].sum()
        fig = px.line(monthly, x="Year_Month", y="Net_Sales_INR", markers=True,
                      title="Monthly net sales", template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        cat = filtered.groupby("Product_Category", as_index=False)["Net_Sales_INR"].sum().sort_values("Net_Sales_INR", ascending=False)
        fig = px.bar(cat, x="Product_Category", y="Net_Sales_INR", color="Product_Category",
                     title="Sales by product category", template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
    left, right = st.columns(2)
    with left:
        city = filtered.groupby("City", as_index=False)["Net_Sales_INR"].sum().sort_values("Net_Sales_INR", ascending=False)
        fig = px.bar(city, x="City", y="Net_Sales_INR", title="City-wise net sales", template="plotly_white")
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
        Customer_Name=("Customer_Name","first"),
        Age=("Age","median"), Gender=("Gender","first"),
        Orders=("Order_ID","nunique"), Spend=("Net_Sales_INR","sum"),
        Units=("Quantity","sum")
    ).reset_index()
    c1,c2,c3 = st.columns(3)
    with c1: kpi("CUSTOMERS", f"{cust.Customer_ID.nunique():,}")
    with c2: kpi("AVG. CUSTOMER SPEND", money(cust.Spend.mean() if len(cust) else 0))
    with c3: kpi("REPEAT CUSTOMERS", f"{(cust.Orders > 1).sum():,}")
    l,r = st.columns(2)
    with l:
        age = filtered.groupby("Age_Group", observed=False)["Net_Sales_INR"].sum().reset_index()
        fig = px.bar(age, x="Age_Group", y="Net_Sales_INR", title="Sales by customer age group", template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
    with r:
        gender = filtered.groupby("Gender", as_index=False)["Net_Sales_INR"].sum()
        fig = px.pie(gender, names="Gender", values="Net_Sales_INR", hole=.4, title="Sales by gender")
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("### Top 10 customers by net sales")
    top = cust.sort_values("Spend", ascending=False).head(10)
    st.dataframe(top, use_container_width=True, hide_index=True)

# ------------------------------------------------------------
# PRODUCT ANALYSIS
# ------------------------------------------------------------
elif page == "Product Analysis":
    header("Product Analysis", "Explore category, product, size and discount performance.")
    l,r = st.columns(2)
    with l:
        cat = filtered.groupby("Product_Category", as_index=False)["Quantity"].sum().sort_values("Quantity", ascending=False)
        fig = px.bar(cat, x="Product_Category", y="Quantity", color="Product_Category", title="Units sold by category")
        st.plotly_chart(fig, use_container_width=True)
    with r:
        prod = filtered.groupby("Product_Name", as_index=False)["Net_Sales_INR"].sum().nlargest(10,"Net_Sales_INR")
        fig = px.bar(prod, x="Net_Sales_INR", y="Product_Name", orientation="h", title="Top 10 products by revenue")
        st.plotly_chart(fig, use_container_width=True)
    l,r = st.columns(2)
    with l:
        size = filtered.groupby("Size", as_index=False)["Quantity"].sum()
        fig = px.bar(size, x="Size", y="Quantity", title="Size-wise units sold")
        st.plotly_chart(fig, use_container_width=True)
    with r:
        offers_data = filtered.groupby("Diwali_Offer", as_index=False)["Net_Sales_INR"].sum()
        fig = px.pie(offers_data, names="Diwali_Offer", values="Net_Sales_INR", title="Revenue by offer")
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("### Product summary")
    st.dataframe(filtered.groupby(["Product_Category","Product_Name"]).agg(
        Orders=("Order_ID","nunique"), Units=("Quantity","sum"),
        Revenue=("Net_Sales_INR","sum")
    ).reset_index().sort_values("Revenue",ascending=False), use_container_width=True, hide_index=True)

# ------------------------------------------------------------
# SALES ANALYSIS
# ------------------------------------------------------------
elif page == "Sales Analysis":
    header("Sales Analysis", "Compare sales by time, geography and payment behaviour.")
    l,r = st.columns(2)
    with l:
        day = filtered.groupby(filtered["Order_Date"].dt.day_name())["Net_Sales_INR"].sum().reindex(
            ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]).reset_index()
        day.columns = ["Weekday","Net_Sales_INR"]
        fig = px.bar(day, x="Weekday", y="Net_Sales_INR", title="Sales by weekday")
        st.plotly_chart(fig, use_container_width=True)
    with r:
        state = filtered.groupby("State", as_index=False)["Net_Sales_INR"].sum().sort_values("Net_Sales_INR",ascending=False)
        fig = px.bar(state, x="State", y="Net_Sales_INR", title="State-wise sales")
        st.plotly_chart(fig, use_container_width=True)
    monthly = filtered.groupby("Year_Month", as_index=False).agg(
        Revenue=("Net_Sales_INR","sum"), Orders=("Order_ID","nunique")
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
    st.markdown('<div class="note"><b>RFM meaning:</b> Recency = days since last purchase; Frequency = number of orders; Monetary = total spend.</div>', unsafe_allow_html=True)
    seg = rfm.copy()
    seg["Segment"] = seg["Cluster"].map({
        0:"Segment 1", 1:"Segment 2", 2:"Segment 3"
    })
    summary = seg.groupby("Segment").agg(
        Customers=("Customer_ID","count"),
        Avg_Recency=("Recency","mean"),
        Avg_Frequency=("Frequency","mean"),
        Avg_Spend=("Monetary","mean")
    ).reset_index()
    c1,c2,c3 = st.columns(3)
    with c1: kpi("CUSTOMER GROUPS", "3", "K-Means clusters")
    with c2: kpi("CUSTOMERS SEGMENTED", f"{len(seg):,}")
    with c3: kpi("AVG. SPEND", money(seg["Monetary"].mean()))
    l,r = st.columns(2)
    with l:
        fig = px.scatter(seg, x="Frequency", y="Monetary", color="Segment",
                         size="Total_Quantity", hover_data=["Customer_ID","Recency"],
                         title="Customer segments: frequency vs spend")
        st.plotly_chart(fig, use_container_width=True)
    with r:
        fig = px.bar(summary, x="Segment", y="Customers", color="Segment", title="Customers in each segment")
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("### Segment profile")
    st.dataframe(summary.round(2), use_container_width=True, hide_index=True)
    st.markdown("### Customer-level segment assignments")
    st.dataframe(seg.sort_values("Monetary",ascending=False), use_container_width=True, hide_index=True)

# ------------------------------------------------------------
# ML PREDICTION
# ------------------------------------------------------------
elif page == "ML Prediction":
    header("Machine Learning Prediction", "Random Forest model to estimate a likely product category.")
    st.markdown('<div class="note">The model is trained on the synthetic sample dataset. Its score measures performance on a held-out test split of that dataset and should not be treated as real-world retail accuracy.</div>', unsafe_allow_html=True)
    st.metric("Held-out test accuracy", f"{model_accuracy:.1%}")
    with st.form("prediction_form"):
        c1,c2,c3 = st.columns(3)
        with c1:
            age = st.slider("Customer age", 18, 55, 28)
            gender = st.selectbox("Gender", ["Female","Male"])
            city = st.selectbox("City", sorted(df.City.unique()))
        with c2:
            quantity = st.slider("Quantity", 1, 4, 2)
            price = st.selectbox("Price per unit (₹)", sorted(df.MRP_Per_Unit_INR.unique().tolist()), index=5)
        with c3:
            offer = st.selectbox("Offer", sorted(df.Diwali_Offer.unique()))
            payment = st.selectbox("Payment mode", sorted(df.Payment_Mode.unique()))
        submitted = st.form_submit_button("Predict product category", type="primary")
    if submitted:
        sample = pd.DataFrame([{
            "Age":age, "Gender":gender, "City":city, "Quantity":quantity,
            "MRP_Per_Unit_INR":price, "Diwali_Offer":offer, "Payment_Mode":payment
        }])
        predicted = category_model.predict(sample)[0]
        probabilities = category_model.predict_proba(sample)[0]
        classes = category_model.named_steps["classifier"].classes_
        result = pd.DataFrame({"Category":classes, "Model probability":probabilities}).sort_values("Model probability",ascending=False)
        st.success(f"Model's predicted category: {predicted}")
        st.plotly_chart(px.bar(result, x="Category", y="Model probability", title="Model category scores"), use_container_width=True)
    with st.expander("Model evaluation details"):
        st.write("Classification report")
        st.code(classification_report(y_test, y_pred, zero_division=0))
        cm = confusion_matrix(y_test, y_pred, labels=category_model.classes_)
        fig = px.imshow(cm, x=category_model.classes_, y=category_model.classes_,
                        labels=dict(x="Predicted", y="Actual", color="Count"),
                        title="Confusion matrix", text_auto=True)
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
            "Metric":["Net Sales (INR)","Orders","Customers","Units Sold","Discount (INR)","Average Order Value (INR)"],
            "Value":[filtered.Net_Sales_INR.sum(), filtered.Order_ID.nunique(),
                     filtered.Customer_ID.nunique(), filtered.Quantity.sum(),
                     filtered.Discount_Amount_INR.sum(),
                     filtered.Net_Sales_INR.sum()/max(filtered.Order_ID.nunique(),1)]
        })
        st.markdown("### KPI summary")
        st.dataframe(summary, use_container_width=True, hide_index=True)
        st.download_button("⬇ Download filtered transactions (CSV)",
                           filtered.to_csv(index=False).encode("utf-8"),
                           "zudio_filtered_transactions.csv","text/csv")
        st.download_button("⬇ Download KPI summary (CSV)",
                           summary.to_csv(index=False).encode("utf-8"),
                           "zudio_kpi_summary.csv","text/csv")
        category_report = filtered.groupby("Product_Category",as_index=False).agg(
            Revenue=("Net_Sales_INR","sum"), Units=("Quantity","sum"),
            Orders=("Order_ID","nunique")
        )
        st.download_button("⬇ Download category report (CSV)",
                           category_report.to_csv(index=False).encode("utf-8"),
                           "zudio_category_report.csv","text/csv")
        st.markdown("### Preview")
        st.dataframe(filtered.head(30), use_container_width=True, hide_index=True)

st.sidebar.markdown("---")
st.sidebar.caption("Built with Python • Streamlit • Plotly • Scikit-learn")
