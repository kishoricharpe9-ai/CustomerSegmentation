import pandas as pd
import plotly.express as px
import streamlit as st

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Segmentation & Anomaly Case Study",
    page_icon="📊",
    layout="wide",
)


# -----------------------------------------------------------------------------
# Data Loading
# -----------------------------------------------------------------------------
@st.cache_data
def load_data(path: str = "rfm_seg.csv") -> pd.DataFrame:
  df = pd.read_csv(path)

  # Ensure expected types
  if "CustomerID" in df.columns:
    df["CustomerID"] = df["CustomerID"].astype(str).str.replace(".0", "", regex=False)

  # Map Isolation Forest label to readable status if present
  if "Iso_Label" in df.columns:
    df["Outlier_Status"] = df["Iso_Label"].map({
        1: "Normal",
        -1: "Flagged Outlier (-1)",
    }).fillna("Unknown")
  else:
    df["Iso_Label"] = 1
    df["Outlier_Status"] = "Normal"

  return df


try:
  df_raw = load_data("rfm_seg.csv")
except FileNotFoundError:
  st.error("Could not find `rfm_seg.csv`. Place it in the same folder as `app.py`.")
  st.stop()


# -----------------------------------------------------------------------------
# Sidebar Controls ("The Knobs")
# -----------------------------------------------------------------------------
st.sidebar.header("Explore the Case Study")

all_segments = sorted(df_raw["Segment"].dropna().unique().tolist())
selected_segments = st.sidebar.multiselect(
    "Filter by RFM Segment",
    options=all_segments,
    default=all_segments,
)

outlier_mode = st.sidebar.radio(
    "Isolation Forest Outlier Toggle",
    options=["All Customers", "Normal Only (1)", "Flagged Outliers Only (-1)"],
    index=0,
    help="Outliers are statistically rare buyers (e.g., B2B whales or churned big spenders), not bad data.",
)

# Apply sidebar filters
df = df_raw[df_raw["Segment"].isin(selected_segments)].copy()

if outlier_mode == "Normal Only (1)":
  df = df[df["Iso_Label"] == 1]
elif outlier_mode == "Flagged Outliers Only (-1)":
  df = df[df["Iso_Label"] == -1]

st.sidebar.divider()
st.sidebar.caption(
    "💡 **Tip:** Toggle **Flagged Outliers Only (-1)** to see why we kept "
    "high-value anomalies instead of dropping them."
)


# -----------------------------------------------------------------------------
# Header & Story Intro
# -----------------------------------------------------------------------------
st.title("Customer Segmentation & Anomaly Case Study")
st.markdown(
    "An interactive walkthrough of **RFM segmentation** combined with **Isolation Forest** "
    "anomaly detection. Rather than deleting statistical outliers, we flag them so VIP "
    "wholesale accounts and churned high-spenders get dedicated, high-touch action."
)

# KPI Row
total_customers = len(df)
total_revenue = df["Monetary"].sum() if total_customers else 0
avg_monetary = df["Monetary"].mean() if total_customers else 0
outlier_count = int((df["Iso_Label"] == -1).sum()) if total_customers else 0
outlier_pct = (outlier_count / total_customers * 100) if total_customers else 0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Customers Shown", f"{total_customers:,}")
k2.metric("Total Revenue", f"£{total_revenue:,.0f}")
k3.metric("Avg. Spend / Customer", f"£{avg_monetary:,.0f}")
k4.metric("Flagged Outliers", f"{outlier_count:,}", f"{outlier_pct:.1f}% of view")

st.divider()


# -----------------------------------------------------------------------------
# Main Tabs
# -----------------------------------------------------------------------------
tab_overview, tab_outliers, tab_winback, tab_lookup = st.tabs([
    "Segment Overview",
    "Outlier Breakdown",
    "Win-Back Target Builder",
    "Customer Lookup",
])

# --- Tab 1: Segment Overview ---
with tab_overview:
  if df.empty:
    st.warning("No customers match the current filters.")
  else:
    col1, col2 = st.columns(2)

    seg_summary = (
        df.groupby("Segment", as_index=False)
        .agg(
            Customers=("CustomerID", "count"),
            Revenue=("Monetary", "sum"),
            Avg_Recency=("Recency", "mean"),
            Avg_Frequency=("Frequency", "mean"),
        )
        .sort_values("Revenue", ascending=False)
    )

    with col1:
      fig_count = px.bar(
          seg_summary,
          x="Segment",
          y="Customers",
          color="Segment",
          title="Customer Count by Segment",
      )
      fig_count.update_layout(showlegend=False, xaxis_tickangle=-30)
      st.plotly_chart(fig_count, use_container_width=True)

    with col2:
      fig_rev = px.bar(
          seg_summary,
          x="Segment",
          y="Revenue",
          color="Segment",
          title="Total Revenue (£) by Segment",
      )
      fig_rev.update_layout(showlegend=False, xaxis_tickangle=-30)
      st.plotly_chart(fig_rev, use_container_width=True)

    st.subheader("RFM Distribution (Log Monetary vs. Recency)")
    fig_scatter = px.scatter(
        df,
        x="Recency",
        y="Monetary",
        color="Segment",
        symbol="Outlier_Status",
        hover_data=["CustomerID", "Frequency", "Outlier_Status"],
        log_y=True,
        title="Recency vs. Monetary Value (Log Scale)",
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

# --- Tab 2: Isolation Forest Outlier Breakdown ---
with tab_outliers:
  st.markdown(
      "Isolation Forest flags customers who behave differently from the average shopper. "
      "Across clusters, **-1** means very different things:"
  )
  st.markdown(
      "- **Champions / High-Value + `-1`:** Likely **B2B / Wholesale Whales** (assign account managers, not generic coupons).\n"
      "- **At Risk / Lost + `-1`:** **Churned Big Spenders** (highest-ROI win-back outreach).\n"
      "- **Low-Value / Other + `-1`:** One-off anomalies or postage/data quirks worth auditing."
  )

  # Always show cross-tab on segment-filtered data regardless of the outlier radio toggle
  df_seg_only = df_raw[df_raw["Segment"].isin(selected_segments)].copy()
  if not df_seg_only.empty:
    cross_tab = (
        df_seg_only.groupby(["Segment", "Outlier_Status"], as_index=False)
        .agg(
            Customers=("CustomerID", "count"),
            Avg_Recency=("Recency", "mean"),
            Avg_Frequency=("Frequency", "mean"),
            Avg_Monetary=("Monetary", "mean"),
        )
        .round(2)
    )

    fig_iso = px.bar(
        cross_tab,
        x="Segment",
        y="Customers",
        color="Outlier_Status",
        barmode="group",
        title="Normal vs. Flagged Outliers by Segment",
        color_discrete_map={"Normal": "#4C78A8", "Flagged Outlier (-1)": "#E45756"},
    )
    fig_iso.update_layout(xaxis_tickangle=-30)
    st.plotly_chart(fig_iso, use_container_width=True)

    st.dataframe(cross_tab, use_container_width=True, hide_index=True)

# --- Tab 3: Win-Back Target Builder ---
with tab_winback:
  st.subheader("Build a Dynamic Win-Back Target List")
  st.markdown(
      "Adjust the sliders to isolate high-value customers who haven't purchased recently, "
      "then download the list for outreach."
  )

  max_recency = int(df_raw["Recency"].max())
  max_monetary = float(df_raw["Monetary"].quantile(0.99))

  s1, s2 = st.columns(2)
  min_recency = s1.slider(
      "Minimum Days Since Last Purchase (Recency ≥)",
      min_value=0,
      max_value=max_recency,
      value=min(90, max_recency),
  )
  min_spend = s2.slider(
      "Minimum Total Spend (£) (Monetary ≥)",
      min_value=0.0,
      max_value=max_monetary,
      value=round(float(df_raw["Monetary"].median()), 0),
      step=50.0,
  )

  winback_df = df[
      (df["Recency"] >= min_recency) & (df["Monetary"] >= min_spend)
  ].sort_values("Monetary", ascending=False)

  st.metric(
      "Target Customers Found",
      f"{len(winback_df):,}",
      f"£{winback_df['Monetary'].sum():,.0f} historical revenue",
  )

  display_cols = [
      c
      for c in [
          "CustomerID",
          "Segment",
          "Outlier_Status",
          "Recency",
          "Frequency",
          "Monetary",
      ]
      if c in winback_df.columns
  ]
  st.dataframe(winback_df[display_cols], use_container_width=True, hide_index=True)

  csv_bytes = winback_df[display_cols].to_csv(index=False).encode("utf-8")
  st.download_button(
      label="Download Win-Back List (CSV)",
      data=csv_bytes,
      file_name="winback_target_list.csv",
      mime="text/csv",
  )

# --- Tab 4: Customer Lookup ---
with tab_lookup:
  st.subheader("Inspect an Individual Customer")
  customer_ids = sorted(df_raw["CustomerID"].unique().tolist())
  selected_id = st.selectbox("Select a CustomerID", options=customer_ids)

  cust = df_raw[df_raw["CustomerID"] == selected_id].iloc[0]

  c1, c2, c3, c4 = st.columns(4)
  c1.metric("Segment", str(cust["Segment"]))
  c2.metric("Recency", f"{int(cust['Recency'])} days")
  c3.metric("Frequency", f"{int(cust['Frequency'])} orders")
  c4.metric("Monetary", f"£{cust['Monetary']:,.2f}")

  status = cust["Outlier_Status"]
  if cust["Iso_Label"] == -1:
    st.warning(
        f"**Outlier Status:** {status} — This customer's buying pattern is "
        "statistically unusual compared to the typical shopper in this dataset."
    )
  else:
    st.success(f"**Outlier Status:** {status} — Typical buying pattern.")