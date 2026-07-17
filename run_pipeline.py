"""
Master Orchestration Script
==============================
Runs the ENTIRE lifecycle in order, exactly as described in the project
brief:

  1. Data engineering        -> src/data_engineering.py
  2. ML churn prediction     -> src/train_model.py
  3. Explainable AI          -> src/explainability.py
  4. Recommendation engine   -> src/recommendation_engine.py
  5. Customer prioritization -> src/prioritization.py
  6. Revenue impact analysis -> src/revenue_impact.py
  7. Dashboard data export   -> outputs/dashboard_data.json (consumed by
                                 dashboard/streamlit_app.py AND the static
                                 HTML dashboard)

Run with:  python run_pipeline.py
"""

import sys
import json
import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

from data_engineering import run_data_engineering_pipeline
from train_model import train_and_evaluate, score_all_customers, CATEGORICAL_FEATURES, NUMERIC_FEATURES
from explainability import run_global_explainability, explain_customer
from recommendation_engine import recommend_actions
from prioritization import compute_priority, tier_summary
from revenue_impact import run_campaign_simulation, budget_allocation_curve

OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)


def main(explain_top_n: int = 500, force_regenerate_data: bool = False):
    print("=" * 70)
    print("STEP 1/6 — Data Engineering")
    print("=" * 70)
    df = run_data_engineering_pipeline(force_regenerate=force_regenerate_data)

    print("\n" + "=" * 70)
    print("STEP 2/6 — ML Model Training (Churn Prediction)")
    print("=" * 70)
    pipeline, metrics, threshold = train_and_evaluate(df, model_type="gradient_boosting")
    features = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    scored = score_all_customers(df, pipeline)
    scored.to_csv(BASE_DIR / "data" / "processed" / "customers_scored.csv", index=False)

    print("\n" + "=" * 70)
    print("STEP 3/6 — Explainable AI (Global + Local)")
    print("=" * 70)
    global_importance = run_global_explainability()

    print(f"Computing local explanations for top {explain_top_n} highest-risk customers...")
    top_risk = scored.sort_values("churn_probability", ascending=False).head(explain_top_n)
    explanations_by_customer = {}
    for _, row in top_risk.iterrows():
        row_df = pd.DataFrame([row])
        exp = explain_customer(pipeline, features, row_df, top_k=5)
        explanations_by_customer[row["customer_id"]] = exp["top_factors"]

    print("\n" + "=" * 70)
    print("STEP 4/6 — Recommendation Engine (Retention Strategies)")
    print("=" * 70)
    recommendations_by_customer = {
        cust_id: recommend_actions(factors, max_actions=3)
        for cust_id, factors in explanations_by_customer.items()
    }
    print(f"Generated recommendations for {len(recommendations_by_customer)} customers.")

    print("\n" + "=" * 70)
    print("STEP 5/6 — Customer Prioritization (Business Metrics)")
    print("=" * 70)
    prioritized = compute_priority(scored)
    prioritized.to_csv(BASE_DIR / "data" / "processed" / "customers_prioritized.csv", index=False)
    tiers = tier_summary(prioritized)
    print(tiers.to_string(index=False))

    print("\n" + "=" * 70)
    print("STEP 6/6 — Revenue Impact Analysis")
    print("=" * 70)
    treatable = prioritized[prioritized["customer_id"].isin(explanations_by_customer)]
    campaign_summary, treated = run_campaign_simulation(treatable, explanations_by_customer, budget_coverage=1.0)
    curve = budget_allocation_curve(treatable, explanations_by_customer)
    print(json.dumps(campaign_summary, indent=2))

    # ---- Export everything the dashboard needs into one JSON payload ----
    print("\nExporting dashboard data bundle...")

    top_customers_export = []
    for _, row in prioritized.sort_values("priority_rank").head(explain_top_n).iterrows():
        cust_id = row["customer_id"]
        top_customers_export.append({
            "customer_id": cust_id,
            "churn_probability": round(float(row["churn_probability"]), 4),
            "estimated_clv": float(row["estimated_clv"]),
            "risk_adjusted_value": float(row["risk_adjusted_value"]),
            "priority_tier": row["priority_tier"],
            "contract": row["contract"],
            "tenure_months": int(row["tenure_months"]),
            "monthly_charges": float(row["monthly_charges"]),
            "top_factors": explanations_by_customer.get(cust_id, []),
            "recommended_actions": recommendations_by_customer.get(cust_id, []),
        })

    dashboard_bundle = {
        "model_metrics": metrics,
        "global_feature_importance": global_importance.head(12).to_dict(orient="records"),
        "tier_summary": tiers.to_dict(orient="records"),
        "campaign_summary": campaign_summary,
        "budget_allocation_curve": curve.to_dict(orient="records"),
        "top_priority_customers": top_customers_export,
        "dataset_overview": {
            "total_customers": int(len(df)),
            "overall_churn_rate": round(float(df["churn"].mean()), 4),
            "avg_clv": round(float(df["estimated_clv"].mean()), 2),
            "total_estimated_clv": round(float(df["estimated_clv"].sum()), 2),
        },
    }

    with open(OUTPUTS_DIR / "dashboard_data.json", "w") as f:
        json.dump(dashboard_bundle, f, indent=2)

    prioritized.to_csv(OUTPUTS_DIR / "customer_scores_full.csv", index=False)

    print(f"\nAll done. Dashboard data -> {OUTPUTS_DIR / 'dashboard_data.json'}")
    print(f"Full scored customer table -> {OUTPUTS_DIR / 'customer_scores_full.csv'}")
    print("\nNext: run the dashboard with  streamlit run dashboard/streamlit_app.py")


if __name__ == "__main__":
    main()
