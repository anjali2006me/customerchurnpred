"""
Revenue Impact Analysis Module
================================
Answers the question every executive actually asks: "If we run this
retention program, what does it do to the P&L?"

Combines:
  - churn_probability (from the ML model)
  - estimated_clv / risk_adjusted_value (from prioritization.py)
  - action effectiveness & cost (from recommendation_engine.py)

into a campaign-level simulation: expected revenue saved, program cost,
net ROI, and a segment-level (priority tier) breakdown, plus a simple
"what if we could only afford to treat the top N% of customers" curve —
the standard budget-allocation chart retention teams use to decide
campaign size.
"""

import pandas as pd
import numpy as np
from pathlib import Path

from recommendation_engine import recommend_actions, ACTION_LIBRARY

BASE_DIR = Path(__file__).resolve().parents[1]


def simulate_customer_impact(row, top_factors_by_customer: dict, acceptance_rate: float = 0.35) -> dict:
    """
    Estimates the revenue impact of treating ONE customer with their
    top recommended action, assuming a given offer-acceptance rate
    (the fraction of contacted customers who actually take the offer —
    a standard retention-marketing assumption, typically 20-40%).
    """
    top_factors = top_factors_by_customer.get(row["customer_id"], [])
    actions = recommend_actions(top_factors, max_actions=1)
    if not actions:
        return {"expected_revenue_saved": 0.0, "program_cost": 0.0}

    best_action = actions[0]
    action_obj = None
    for a in ACTION_LIBRARY.values():
        if a.name == best_action["action"]:
            action_obj = a
            break
    effectiveness = action_obj.effectiveness if action_obj else 0.1
    cost = action_obj.cost_usd if action_obj else 2.0

    # Expected value saved = P(churn) * CLV * P(offer accepted) * effectiveness of action if accepted
    expected_saved = row["churn_probability"] * row["estimated_clv"] * acceptance_rate * effectiveness
    return {"expected_revenue_saved": round(expected_saved, 2), "program_cost": round(cost, 2)}


def run_campaign_simulation(
    prioritized_df: pd.DataFrame,
    explanations_by_customer: dict,
    budget_coverage: float = 1.0,
    acceptance_rate: float = 0.35,
) -> dict:
    """
    budget_coverage: fraction (0-1) of the prioritized customer list the
    business can afford to contact, starting from the highest priority
    rank downward. This lets us answer "what if we can only afford to
    treat the top 20% of at-risk customers?"
    """
    df = prioritized_df.sort_values("priority_rank").copy()
    n_treat = int(len(df) * budget_coverage)
    treated = df.iloc[:n_treat].copy()

    impacts = treated.apply(
        lambda row: simulate_customer_impact(row, explanations_by_customer, acceptance_rate), axis=1
    )
    treated["expected_revenue_saved"] = [imp["expected_revenue_saved"] for imp in impacts]
    treated["program_cost"] = [imp["program_cost"] for imp in impacts]

    total_saved = treated["expected_revenue_saved"].sum()
    total_cost = treated["program_cost"].sum()
    total_at_stake = df["risk_adjusted_value"].sum()

    summary = {
        "customers_treated": int(n_treat),
        "customers_total": int(len(df)),
        "budget_coverage_pct": round(budget_coverage * 100, 1),
        "total_value_at_stake_all_customers": round(float(total_at_stake), 2),
        "expected_revenue_saved": round(float(total_saved), 2),
        "total_program_cost": round(float(total_cost), 2),
        "net_benefit": round(float(total_saved - total_cost), 2),
        "roi_multiple": round(float(total_saved / total_cost), 2) if total_cost > 0 else None,
        "acceptance_rate_assumption": acceptance_rate,
    }
    return summary, treated


def budget_allocation_curve(prioritized_df, explanations_by_customer, acceptance_rate=0.35,
                             coverage_points=(0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)):
    """Generates the classic 'expected savings vs. % of customers treated'
    curve, used to pick the most efficient campaign size."""
    rows = []
    for cov in coverage_points:
        summary, _ = run_campaign_simulation(prioritized_df, explanations_by_customer, cov, acceptance_rate)
        rows.append({
            "coverage_pct": summary["budget_coverage_pct"],
            "customers_treated": summary["customers_treated"],
            "expected_revenue_saved": summary["expected_revenue_saved"],
            "program_cost": summary["total_program_cost"],
            "net_benefit": summary["net_benefit"],
            "roi_multiple": summary["roi_multiple"],
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import joblib
    import json
    import sys
    sys.path.append(str(BASE_DIR / "src"))
    from explainability import explain_customer

    prioritized = pd.read_csv(BASE_DIR / "data" / "processed" / "customers_prioritized.csv")
    bundle = joblib.load(BASE_DIR / "models" / "churn_model.joblib")
    pipeline, features = bundle["pipeline"], bundle["features"]

    # Pre-compute local explanations for the top 1000 priority customers only
    # (expensive to do for the full base in a demo; production would cache this
    # nightly per customer as part of the same batch scoring job).
    top_n = prioritized.sort_values("priority_rank").head(1000)
    explanations_by_customer = {}
    for _, row in top_n.iterrows():
        row_df = pd.DataFrame([row])
        exp = explain_customer(pipeline, features, row_df, top_k=5)
        explanations_by_customer[row["customer_id"]] = exp["top_factors"]

    summary, treated = run_campaign_simulation(
        prioritized[prioritized["customer_id"].isin(explanations_by_customer)],
        explanations_by_customer, budget_coverage=1.0
    )
    print("[revenue_impact] Full-coverage campaign summary (top 1000 priority customers):")
    print(json.dumps(summary, indent=2))

    curve = budget_allocation_curve(
        prioritized[prioritized["customer_id"].isin(explanations_by_customer)],
        explanations_by_customer
    )
    print("\n[revenue_impact] Budget allocation curve:")
    print(curve.to_string(index=False))

    curve.to_csv(BASE_DIR / "data" / "processed" / "budget_allocation_curve.csv", index=False)
    treated.to_csv(BASE_DIR / "data" / "processed" / "campaign_simulation_top1000.csv", index=False)
