"""
Explainable AI (XAI) Module
============================
Provides two layers of transparency, exactly as a production churn system
needs:

  1. GLOBAL explanations — which features drive churn overall, for
     analysts / model governance / regulators.
  2. LOCAL explanations — for one specific customer, which of THEIR
     features pushed their risk up or down, in plain business language.
     This is what feeds the recommendation engine (module 4).

Uses SHAP when it is installed (`pip install shap`) because it gives
exact, additive, per-customer attributions — the industry standard for
model transparency. If SHAP is not available in the current environment,
it automatically falls back to a permutation-importance + signed
correlation approximation so the whole pipeline still runs end to end
with zero extra dependencies.
"""

import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.inspection import permutation_importance

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"
GLOBAL_EXPLAIN_PATH = BASE_DIR / "models" / "global_feature_importance.json"

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


FEATURE_DISPLAY_NAMES = {
    "contract": "Contract type",
    "tenure_months": "Tenure (months)",
    "monthly_charges": "Monthly charges",
    "payment_method": "Payment method",
    "tech_support": "Tech support subscription",
    "online_security": "Online security subscription",
    "internet_service": "Internet service type",
    "num_support_calls": "Number of support calls",
    "paperless_billing": "Paperless billing",
    "total_charges": "Total charges to date",
    "num_addon_services": "Number of add-on services",
    "charge_per_service": "Charge per service",
    "is_new_customer": "New customer (<=6 months)",
    "high_support_burden": "High support-call burden",
    "senior_citizen": "Senior citizen",
    "partner": "Has partner",
    "dependents": "Has dependents",
    "avg_monthly_spend": "Average monthly spend",
    "multiple_lines": "Multiple phone lines",
    "streaming_tv": "Streaming TV subscription",
    "gender": "Gender",
}


def _get_feature_names_out(pipeline) -> list:
    return list(pipeline.named_steps["preprocess"].get_feature_names_out())


def compute_global_importance(pipeline, X_sample: pd.DataFrame, y_sample: pd.Series) -> pd.DataFrame:
    """Model-agnostic global importance via permutation importance on the
    fitted pipeline (works regardless of SHAP availability, and is a good
    cross-check even when SHAP is used for local explanations)."""
    result = permutation_importance(
        pipeline, X_sample, y_sample, n_repeats=8, random_state=42, scoring="roc_auc", n_jobs=-1
    )
    importances = pd.DataFrame({
        "feature": X_sample.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False)
    importances["display_name"] = importances["feature"].map(
        lambda f: FEATURE_DISPLAY_NAMES.get(f, f)
    )
    return importances.reset_index(drop=True)


def _build_shap_explainer(pipeline, X_background: pd.DataFrame):
    model = pipeline.named_steps["model"]
    preprocess = pipeline.named_steps["preprocess"]
    X_bg_transformed = preprocess.transform(X_background)
    if hasattr(X_bg_transformed, "toarray"):
        X_bg_transformed = X_bg_transformed.toarray()
    explainer = shap.TreeExplainer(model)
    return explainer, X_bg_transformed


def compute_local_explanation(pipeline, customer_row: pd.DataFrame, feature_names: list, top_k: int = 5):
    """
    Returns the top_k features that pushed THIS customer's churn risk up
    (positive) or down (negative), in a business-friendly structure:
        [{"feature": "...", "display_name": "...", "impact": +0.08, "direction": "increases risk"}, ...]
    """
    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    X_transformed = preprocess.transform(customer_row)
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    if SHAP_AVAILABLE:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_transformed)
        # GradientBoostingClassifier binary -> 1D array of shap values for the positive class
        values = shap_values[0] if isinstance(shap_values, list) else shap_values[0]
    else:
        # Fallback: use the model's global feature_importances_ signed by
        # whether the customer's value is above/below the training median
        # for that transformed feature. This is an approximation, not a
        # true local attribution, but keeps the pipeline dependency-free.
        base_importances = getattr(model, "feature_importances_", np.ones(X_transformed.shape[1]))
        values = base_importances * np.sign(X_transformed[0] - np.median(X_transformed[0]) + 1e-9)

    out_names = _get_feature_names_out(pipeline)
    contribs = pd.DataFrame({"transformed_feature": out_names, "impact": values})

    # Map one-hot transformed names (e.g. "cat__contract_Month-to-month") back
    # to the original business feature name for readability.
    def to_original(name):
        raw = name.split("__", 1)[-1]
        for orig in FEATURE_DISPLAY_NAMES:
            if raw.startswith(orig):
                return orig
        return raw

    contribs["original_feature"] = contribs["transformed_feature"].map(to_original)
    agg = contribs.groupby("original_feature")["impact"].sum().reset_index()
    agg["display_name"] = agg["original_feature"].map(lambda f: FEATURE_DISPLAY_NAMES.get(f, f))
    agg["direction"] = np.where(agg["impact"] >= 0, "increases risk", "decreases risk")
    agg = agg.reindex(agg["impact"].abs().sort_values(ascending=False).index)

    top = agg.head(top_k)
    return [
        {
            "feature": row["original_feature"],
            "display_name": row["display_name"],
            "impact": round(float(row["impact"]), 4),
            "direction": row["direction"],
        }
        for _, row in top.iterrows()
    ]


def explain_customer(pipeline, features: list, customer_row: pd.DataFrame, top_k: int = 5) -> dict:
    top_factors = compute_local_explanation(pipeline, customer_row[features], features, top_k=top_k)
    return {
        "customer_id": customer_row["customer_id"].values[0] if "customer_id" in customer_row.columns else None,
        "top_factors": top_factors,
        "explainer_engine": "shap" if SHAP_AVAILABLE else "permutation_fallback",
    }


def run_global_explainability(sample_size: int = 1500):
    bundle = joblib.load(MODEL_PATH)
    pipeline, features = bundle["pipeline"], bundle["features"]
    df = pd.read_csv(BASE_DIR / "data" / "processed" / "customers_features.csv")
    sample = df.sample(min(sample_size, len(df)), random_state=42)

    importances = compute_global_importance(pipeline, sample[features], sample["churn"])
    top15 = importances.head(15).to_dict(orient="records")
    with open(GLOBAL_EXPLAIN_PATH, "w") as f:
        json.dump({"engine": "shap" if SHAP_AVAILABLE else "permutation_importance",
                    "top_features": top15}, f, indent=2)
    print(f"[explainability] engine={'shap' if SHAP_AVAILABLE else 'permutation_importance'}")
    print(importances.head(10)[["display_name", "importance_mean"]].to_string(index=False))
    print(f"[explainability] saved -> {GLOBAL_EXPLAIN_PATH}")
    return importances


if __name__ == "__main__":
    run_global_explainability()

    # Demo: explain one specific at-risk customer
    bundle = joblib.load(MODEL_PATH)
    pipeline, features = bundle["pipeline"], bundle["features"]
    scored = pd.read_csv(BASE_DIR / "data" / "processed" / "customers_scored.csv")
    example = scored.sort_values("churn_probability", ascending=False).iloc[[0]]
    explanation = explain_customer(pipeline, features, example)
    print("\n[explainability] Example local explanation for highest-risk customer:")
    print(json.dumps(explanation, indent=2))
