"""
Recommendation Engine — Personalized Retention Strategies
===========================================================
Translates the LOCAL explanation for each customer (from explainability.py)
into concrete, actionable retention offers. This is the "so what do we DO
about it" layer that turns a black-box probability into business action —
the piece most churn-prediction tutorials skip entirely.

Design: a rule base maps each top risk-driver to one or more candidate
retention actions with an estimated relative effectiveness and cost tier.
For each customer we combine the actions triggered by their top factors,
de-duplicate, rank by (effectiveness / cost), and return the best 1-3.

In a real system this rule base would itself be learned/tuned (e.g. an
uplift model or a bandit over offers) — here it is expressed transparently
so the business can audit and edit the logic directly.
"""

import pandas as pd
from dataclasses import dataclass, field


@dataclass
class Action:
    name: str
    description: str
    effectiveness: float   # estimated relative reduction in churn probability if accepted (0-1)
    cost_tier: str          # "low" / "medium" / "high"
    cost_usd: float          # approx monetary cost of offering this action per customer


ACTION_LIBRARY = {
    "contract": Action(
        name="Contract upgrade incentive",
        description="Offer a discounted 1- or 2-year contract to lock in tenure and lower month-to-month flight risk.",
        effectiveness=0.35, cost_tier="medium", cost_usd=25.0,
    ),
    "monthly_charges": Action(
        name="Bill relief / loyalty discount",
        description="Provide a temporary 10-15% loyalty discount to reduce price-driven churn pressure.",
        effectiveness=0.25, cost_tier="medium", cost_usd=30.0,
    ),
    "tech_support": Action(
        name="Free tech-support trial",
        description="Bundle a 3-month free tech-support add-on to reduce friction and support-driven dissatisfaction.",
        effectiveness=0.20, cost_tier="low", cost_usd=10.0,
    ),
    "online_security": Action(
        name="Security add-on bundle",
        description="Offer a discounted online-security package, which correlates with higher retention.",
        effectiveness=0.15, cost_tier="low", cost_usd=8.0,
    ),
    "payment_method": Action(
        name="Switch to autopay incentive",
        description="Incentivize a switch from electronic check to automatic bank/card payment with a small statement credit.",
        effectiveness=0.18, cost_tier="low", cost_usd=5.0,
    ),
    "num_support_calls": Action(
        name="Proactive care outreach",
        description="Trigger a proactive call from a retention specialist to resolve the recurring support issue directly.",
        effectiveness=0.30, cost_tier="high", cost_usd=45.0,
    ),
    "internet_service": Action(
        name="Fiber service review",
        description="Offer a technician-led service quality review for fiber customers reporting elevated risk.",
        effectiveness=0.18, cost_tier="medium", cost_usd=20.0,
    ),
    "total_charges": Action(
        name="Loyalty rewards credit",
        description="Apply an account credit reflecting cumulative spend to reinforce perceived value.",
        effectiveness=0.12, cost_tier="low", cost_usd=15.0,
    ),
    "avg_monthly_spend": Action(
        name="Right-size plan review",
        description="Proactively review the customer's plan to ensure they aren't overpaying for unused services.",
        effectiveness=0.20, cost_tier="low", cost_usd=5.0,
    ),
    "charge_per_service": Action(
        name="Bundle discount",
        description="Offer a multi-service bundle discount to improve perceived value-per-dollar.",
        effectiveness=0.15, cost_tier="low", cost_usd=8.0,
    ),
    "tenure_months": Action(
        name="New-customer onboarding boost",
        description="Enroll new/short-tenure customers in an enhanced onboarding + early-loyalty rewards track.",
        effectiveness=0.22, cost_tier="low", cost_usd=10.0,
    ),
    "is_new_customer": Action(
        name="New-customer onboarding boost",
        description="Enroll new/short-tenure customers in an enhanced onboarding + early-loyalty rewards track.",
        effectiveness=0.22, cost_tier="low", cost_usd=10.0,
    ),
    "high_support_burden": Action(
        name="Proactive care outreach",
        description="Trigger a proactive call from a retention specialist to resolve the recurring support issue directly.",
        effectiveness=0.30, cost_tier="high", cost_usd=45.0,
    ),
    "num_addon_services": Action(
        name="Bundle discount",
        description="Offer a multi-service bundle discount to improve perceived value-per-dollar.",
        effectiveness=0.15, cost_tier="low", cost_usd=8.0,
    ),
    "paperless_billing": Action(
        name="Billing experience check-in",
        description="Send a brief billing-clarity survey and offer a paper/email statement preference change.",
        effectiveness=0.08, cost_tier="low", cost_usd=2.0,
    ),
}

DEFAULT_ACTION = Action(
    name="General loyalty check-in",
    description="Send a personalized loyalty check-in email highlighting account value and available support.",
    effectiveness=0.08, cost_tier="low", cost_usd=2.0,
)


def recommend_actions(top_factors: list, max_actions: int = 3) -> list:
    """
    top_factors: list of dicts like
        {"feature": "contract", "display_name": "Contract type", "impact": 0.12, "direction": "increases risk"}
    Returns a ranked list of recommended actions (best first).
    """
    candidates = {}
    for factor in top_factors:
        if factor["direction"] != "increases risk":
            continue
        action = ACTION_LIBRARY.get(factor["feature"])
        if action is None:
            continue
        # weight effectiveness by how much this factor contributed to risk
        weighted_score = action.effectiveness * abs(factor["impact"])
        if action.name not in candidates or weighted_score > candidates[action.name][0]:
            candidates[action.name] = (weighted_score, action, factor["display_name"])

    if not candidates:
        return [{
            "action": DEFAULT_ACTION.name,
            "description": DEFAULT_ACTION.description,
            "cost_tier": DEFAULT_ACTION.cost_tier,
            "estimated_cost_usd": DEFAULT_ACTION.cost_usd,
            "triggered_by": "no strong risk driver identified",
            "priority_score": 0.05,
        }]

    ranked = sorted(candidates.values(), key=lambda x: x[0], reverse=True)[:max_actions]
    return [
        {
            "action": action.name,
            "description": action.description,
            "cost_tier": action.cost_tier,
            "estimated_cost_usd": action.cost_usd,
            "triggered_by": display_name,
            "priority_score": round(score, 4),
        }
        for score, action, display_name in ranked
    ]


def recommend_for_customer(explanation: dict, max_actions: int = 3) -> dict:
    actions = recommend_actions(explanation["top_factors"], max_actions=max_actions)
    return {
        "customer_id": explanation.get("customer_id"),
        "recommended_actions": actions,
    }


if __name__ == "__main__":
    # Quick smoke test with a synthetic explanation
    demo_explanation = {
        "customer_id": "CUST-DEMO",
        "top_factors": [
            {"feature": "contract", "display_name": "Contract type", "impact": 0.30, "direction": "increases risk"},
            {"feature": "tech_support", "display_name": "Tech support subscription", "impact": 0.15, "direction": "increases risk"},
            {"feature": "monthly_charges", "display_name": "Monthly charges", "impact": 0.10, "direction": "increases risk"},
        ],
    }
    result = recommend_for_customer(demo_explanation)
    import json
    print(json.dumps(result, indent=2))
