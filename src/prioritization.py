"""
Customer Prioritization Module
================================
Not every at-risk customer deserves the same retention effort. This
module converts (churn_probability, estimated_clv) into a single,
business-defensible priority score and tier, so retention teams work
the highest-value, highest-risk accounts first, and don't waste budget
on low-value or already-low-risk customers.

Core metric: Risk-Adjusted Value at Stake (RAVS)
    RAVS = churn_probability * estimated_clv

This is the expected revenue the business stands to lose from this
customer if nothing is done — the standard way real retention teams
rank accounts (it's the same logic as "expected loss" in credit risk).

Customers are then bucketed into actionable tiers using both RAVS and
raw churn probability, because a very high-CLV customer with moderate
risk may still deserve white-glove attention even if they aren't the
single highest-probability churner.
"""

import pandas as pd
import numpy as np


def compute_priority(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["risk_adjusted_value"] = (df["churn_probability"] * df["estimated_clv"]).round(2)

    # Percentile-based tiering keeps this robust across different customer bases
    value_pct = df["risk_adjusted_value"].rank(pct=True)
    risk_pct = df["churn_probability"].rank(pct=True)

    conditions = [
        (risk_pct >= 0.75) & (value_pct >= 0.75),
        (risk_pct >= 0.60) & (value_pct >= 0.50),
        (risk_pct >= 0.40) | (value_pct >= 0.40),
    ]
    choices = ["Critical - act now", "High - prioritize this week", "Medium - monitor / nurture"]
    df["priority_tier"] = np.select(conditions, choices, default="Low - standard lifecycle")

    df["priority_rank"] = df["risk_adjusted_value"].rank(ascending=False, method="first").astype(int)
    return df.sort_values("priority_rank")


def tier_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("priority_tier")
        .agg(
            customers=("customer_id", "count"),
            avg_churn_probability=("churn_probability", "mean"),
            total_value_at_stake=("risk_adjusted_value", "sum"),
            avg_clv=("estimated_clv", "mean"),
        )
        .round(2)
        .reset_index()
        .sort_values("total_value_at_stake", ascending=False)
    )
    return summary


if __name__ == "__main__":
    from pathlib import Path
    BASE_DIR = Path(__file__).resolve().parents[1]
    scored = pd.read_csv(BASE_DIR / "data" / "processed" / "customers_scored.csv")
    prioritized = compute_priority(scored)
    prioritized.to_csv(BASE_DIR / "data" / "processed" / "customers_prioritized.csv", index=False)

    print("[prioritization] Top 5 highest-priority customers:")
    print(prioritized[["customer_id", "churn_probability", "estimated_clv",
                        "risk_adjusted_value", "priority_tier"]].head(5).to_string(index=False))

    print("\n[prioritization] Tier summary:")
    print(tier_summary(prioritized).to_string(index=False))
