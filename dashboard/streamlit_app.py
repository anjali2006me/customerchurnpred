"""
Interactive Business Intelligence Dashboard
==============================================
A web-based decision support system for the retention team, built on
Streamlit. Reads the artifacts produced by run_pipeline.py so the
dashboard always reflects the latest model run — no logic is
re-implemented here, this is a pure presentation layer.

Run with:
    streamlit run dashboard/streamlit_app.py
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = BASE_DIR / "outputs"

st.set_page_config(page_title="Churn Retention Command Center", layout="wide", page_icon="📉")


@st.cache_data
def load_data():
    with open(OUTPUTS_DIR / "dashboard_data.json") as f:
        bundle = json.load(f)
    customers_df = pd.read_csv(OUTPUTS_DIR / "customer_scores_full.csv")
    return bundle, customers_df


bundle, customers_df = load_data()

# ---------------------------------------------------------------- HEADER ---
st.title("📉 Customer Churn Retention Command Center")
st.caption(
    "An AI-enabled decision support system: churn prediction → explainability → "
    "personalized retention recommendations → prioritization → revenue impact."
)

overview = bundle["dataset_overview"]
metrics = bundle["model_metrics"]
campaign = bundle["campaign_summary"]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total customers", f"{overview['total_customers']:,}")
c2.metric("Overall churn rate", f"{overview['overall_churn_rate']*100:.1f}%")
c3.metric("Model ROC-AUC", f"{metrics['roc_auc']:.3f}")
c4.metric("Total CLV in base", f"${overview['total_estimated_clv']:,.0f}")
c5.metric("Campaign ROI (top segment)", f"{campaign['roi_multiple']}x")

st.divider()

tabs = st.tabs([
    "🏠 Executive Overview", "🧠 Model & Explainability",
    "🎯 Customer Prioritization", "💡 Retention Recommendations",
    "💰 Revenue Impact Simulator",
])

# ---------------------------------------------------------- OVERVIEW TAB ---
with tabs[0]:
    st.subheader("Portfolio Risk Overview")
    col1, col2 = st.columns([1, 1])

    with col1:
        tier_df = pd.DataFrame(bundle["tier_summary"])
        fig = px.bar(
            tier_df, x="priority_tier", y="customers", color="priority_tier",
            title="Customers by Priority Tier",
            labels={"priority_tier": "Priority tier", "customers": "# customers"},
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig2 = px.pie(
            tier_df, names="priority_tier", values="total_value_at_stake",
            title="Revenue at Stake by Tier",
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Churn Probability Distribution")
    fig3 = px.histogram(
        customers_df, x="churn_probability", nbins=40, color="contract",
        title="Distribution of Predicted Churn Probability by Contract Type",
        labels={"churn_probability": "Predicted churn probability"},
    )
    st.plotly_chart(fig3, use_container_width=True)

# --------------------------------------------------- MODEL / XAI TAB ---
with tabs[1]:
    st.subheader("Model Performance")
    colA, colB = st.columns(2)
    with colA:
        st.json({
            "Model type": metrics["model_type"],
            "ROC-AUC": metrics["roc_auc"],
            "Average Precision (PR-AUC)": metrics["average_precision"],
            "F1 @ chosen threshold": metrics["f1_at_threshold"],
            "Decision threshold": metrics["decision_threshold"],
        })
    with colB:
        cm = metrics["confusion_matrix"]
        fig_cm = go.Figure(data=go.Heatmap(
            z=cm, x=["Pred: No Churn", "Pred: Churn"], y=["Actual: No Churn", "Actual: Churn"],
            colorscale="Blues", text=cm, texttemplate="%{text}",
        ))
        fig_cm.update_layout(title="Confusion Matrix (test set)")
        st.plotly_chart(fig_cm, use_container_width=True)

    st.subheader("Global Feature Importance (What drives churn overall)")
    gfi = pd.DataFrame(bundle["global_feature_importance"])
    fig4 = px.bar(
        gfi.sort_values("importance_mean"), x="importance_mean", y="display_name",
        orientation="h", title="Top Churn Drivers (permutation importance / SHAP)",
        labels={"importance_mean": "Importance (ROC-AUC drop)", "display_name": "Feature"},
    )
    st.plotly_chart(fig4, use_container_width=True)

    st.subheader("Explain an Individual Customer")
    customer_ids = [c["customer_id"] for c in bundle["top_priority_customers"]]
    selected = st.selectbox("Select a high-priority customer to inspect", customer_ids)
    cust = next(c for c in bundle["top_priority_customers"] if c["customer_id"] == selected)

    colX, colY = st.columns([1, 1])
    with colX:
        st.metric("Churn probability", f"{cust['churn_probability']*100:.1f}%")
        st.metric("Estimated CLV", f"${cust['estimated_clv']:,.0f}")
        st.metric("Risk-adjusted value at stake", f"${cust['risk_adjusted_value']:,.0f}")
        st.write(f"**Priority tier:** {cust['priority_tier']}")
    with colY:
        factors_df = pd.DataFrame(cust["top_factors"])
        if not factors_df.empty:
            fig5 = px.bar(
                factors_df, x="impact", y="display_name", color="direction",
                orientation="h", title=f"Why {selected} is at risk",
                color_discrete_map={"increases risk": "#d62728", "decreases risk": "#2ca02c"},
            )
            st.plotly_chart(fig5, use_container_width=True)

# ---------------------------------------------------- PRIORITIZATION TAB ---
with tabs[2]:
    st.subheader("Prioritized Customer List")
    tier_filter = st.multiselect(
        "Filter by priority tier",
        options=customers_df["priority_tier"].unique().tolist() if "priority_tier" in customers_df else [],
        default=None,
    )
    display_df = customers_df.copy()
    if "priority_tier" in display_df and tier_filter:
        display_df = display_df[display_df["priority_tier"].isin(tier_filter)]

    show_cols = ["customer_id", "churn_probability", "estimated_clv",
                 "risk_adjusted_value", "priority_tier", "contract", "tenure_months", "monthly_charges"]
    show_cols = [c for c in show_cols if c in display_df.columns]
    st.dataframe(
        display_df.sort_values("risk_adjusted_value", ascending=False)[show_cols].head(200),
        use_container_width=True, height=500,
    )

    fig6 = px.scatter(
        display_df, x="churn_probability", y="estimated_clv", color="priority_tier",
        hover_data=["customer_id"], title="Risk vs. Value Quadrant (bubble = 1 customer)",
        labels={"churn_probability": "Churn probability", "estimated_clv": "Estimated CLV ($)"},
    )
    st.plotly_chart(fig6, use_container_width=True)

# ---------------------------------------------------- RECOMMENDATIONS TAB ---
with tabs[3]:
    st.subheader("Personalized Retention Recommendations")
    selected2 = st.selectbox("Select customer", customer_ids, key="rec_select")
    cust2 = next(c for c in bundle["top_priority_customers"] if c["customer_id"] == selected2)

    st.write(f"**Priority tier:** {cust2['priority_tier']}  |  "
             f"**Churn probability:** {cust2['churn_probability']*100:.1f}%  |  "
             f"**Est. CLV:** ${cust2['estimated_clv']:,.0f}")

    for i, action in enumerate(cust2["recommended_actions"], start=1):
        with st.container(border=True):
            st.markdown(f"**#{i}. {action['action']}**  ·  cost tier: `{action['cost_tier']}` "
                        f"·  est. cost: ${action['estimated_cost_usd']:.0f}")
            st.write(action["description"])
            st.caption(f"Triggered by: {action['triggered_by']}  |  priority score: {action['priority_score']}")

    st.subheader("Action Frequency Across All Prioritized Customers")
    all_actions = []
    for c in bundle["top_priority_customers"]:
        for a in c["recommended_actions"]:
            all_actions.append(a["action"])
    if all_actions:
        action_counts = pd.Series(all_actions).value_counts().reset_index()
        action_counts.columns = ["action", "count"]
        fig7 = px.bar(action_counts, x="count", y="action", orientation="h",
                      title="Most Frequently Recommended Retention Actions")
        st.plotly_chart(fig7, use_container_width=True)

# ---------------------------------------------------- REVENUE IMPACT TAB ---
with tabs[4]:
    st.subheader("Campaign ROI Simulator")
    curve_df = pd.DataFrame(bundle["budget_allocation_curve"])

    coverage = st.select_slider(
        "Budget coverage (% of prioritized customers treated)",
        options=curve_df["coverage_pct"].tolist(),
        value=curve_df["coverage_pct"].iloc[-1],
    )
    row = curve_df[curve_df["coverage_pct"] == coverage].iloc[0]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Customers treated", f"{int(row['customers_treated']):,}")
    m2.metric("Expected revenue saved", f"${row['expected_revenue_saved']:,.0f}")
    m3.metric("Program cost", f"${row['program_cost']:,.0f}")
    m4.metric("Net benefit / ROI", f"${row['net_benefit']:,.0f} ({row['roi_multiple']}x)")

    fig8 = go.Figure()
    fig8.add_trace(go.Scatter(x=curve_df["coverage_pct"], y=curve_df["expected_revenue_saved"],
                               mode="lines+markers", name="Expected revenue saved"))
    fig8.add_trace(go.Scatter(x=curve_df["coverage_pct"], y=curve_df["program_cost"],
                               mode="lines+markers", name="Program cost"))
    fig8.add_trace(go.Scatter(x=curve_df["coverage_pct"], y=curve_df["net_benefit"],
                               mode="lines+markers", name="Net benefit"))
    fig8.update_layout(title="Budget Allocation Curve — Where to Cap Campaign Size",
                        xaxis_title="% of prioritized customers treated", yaxis_title="USD")
    st.plotly_chart(fig8, use_container_width=True)

    st.info(
        "This curve typically shows diminishing ROI as coverage increases — use it to find "
        "the point where marginal net benefit turns negative, and cap the campaign there.",
        icon="💡",
    )

st.divider()
st.caption("Data engineering → ML churn model → Explainable AI → Recommendation engine → "
           "Prioritization → Revenue impact — all in one deployable decision support system.")
