"""
Machine Learning Module — Churn Prediction
============================================
Trains a gradient-boosted classifier to predict churn probability per
customer. Uses only scikit-learn (no XGBoost dependency) so the project
runs anywhere with zero extra installs; swapping in XGBoost/LightGBM
later is a drop-in change (see NOTE at bottom).
"""

import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, f1_score,
    classification_report, confusion_matrix, average_precision_score
)

BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_PATH = BASE_DIR / "data" / "processed" / "customers_features.csv"
MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"

CATEGORICAL_FEATURES = [
    "gender", "partner", "dependents", "contract", "payment_method",
    "paperless_billing", "internet_service", "multiple_lines",
    "tech_support", "online_security", "streaming_tv",
]
NUMERIC_FEATURES = [
    "senior_citizen", "tenure_months", "monthly_charges", "total_charges",
    "num_support_calls", "avg_monthly_spend", "is_new_customer",
    "high_support_burden", "num_addon_services", "charge_per_service",
]
TARGET = "churn"
ID_COL = "customer_id"


def build_pipeline(model_type: str = "gradient_boosting") -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )

    if model_type == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=400, max_depth=8, min_samples_leaf=15,
            class_weight="balanced", random_state=42, n_jobs=-1
        )
    else:
        clf = GradientBoostingClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=3,
            subsample=0.9, random_state=42
        )

    return Pipeline(steps=[("preprocess", preprocessor), ("model", clf)])


def find_best_threshold(y_true, y_prob) -> float:
    """Choose the probability threshold that maximizes F1 (business could
    instead optimize for a cost-based metric — see revenue_impact.py)."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1_scores = 2 * precision * recall / (precision + recall + 1e-9)
    best_idx = int(np.argmax(f1_scores[:-1])) if len(thresholds) else 0
    return float(thresholds[best_idx]) if len(thresholds) else 0.5


def train_and_evaluate(df: pd.DataFrame, model_type: str = "gradient_boosting"):
    features = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    X = df[features]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline(model_type)
    pipeline.fit(X_train, y_train)

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    threshold = find_best_threshold(y_train, pipeline.predict_proba(X_train)[:, 1])
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "model_type": model_type,
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        "average_precision": round(average_precision_score(y_test, y_prob), 4),
        "f1_at_threshold": round(f1_score(y_test, y_pred), 4),
        "decision_threshold": round(threshold, 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "churn_rate_overall": round(y.mean(), 4),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "features": features, "threshold": threshold}, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"[train_model] ROC-AUC={metrics['roc_auc']}  PR-AUC={metrics['average_precision']}  "
          f"F1@thr={metrics['f1_at_threshold']}  threshold={metrics['decision_threshold']}")
    print(f"[train_model] model saved -> {MODEL_PATH}")
    return pipeline, metrics, threshold


def score_all_customers(df: pd.DataFrame, pipeline: Pipeline) -> pd.DataFrame:
    """Scores the FULL customer base (not just the test split) — this is
    what a production batch job would do nightly."""
    features = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    df = df.copy()
    df["churn_probability"] = pipeline.predict_proba(df[features])[:, 1]
    return df


if __name__ == "__main__":
    df = pd.read_csv(PROCESSED_PATH)
    pipeline, metrics, threshold = train_and_evaluate(df, model_type="gradient_boosting")
    scored = score_all_customers(df, pipeline)
    scored.to_csv(BASE_DIR / "data" / "processed" / "customers_scored.csv", index=False)
    print(f"[train_model] scored {len(scored)} customers -> customers_scored.csv")

# NOTE: To use XGBoost instead, `pip install xgboost` and swap the model in
# build_pipeline() for `xgboost.XGBClassifier(n_estimators=300, max_depth=4,
# learning_rate=0.05, eval_metric='logloss')`. The rest of the pipeline
# (ColumnTransformer, thresholding, scoring) is unchanged.
