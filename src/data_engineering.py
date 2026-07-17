"""
Data Engineering Module
========================
Responsible for:
  1. Ingesting raw customer data (here: a realistic synthetic telecom
     dataset generated with controlled statistical relationships, so the
     rest of the pipeline behaves like it would on a real telco churn
     dataset such as IBM's "Telco Customer Churn").
  2. Cleaning (missing values, type coercion, de-duplication).
  3. Feature engineering (derived business features used by every
     downstream module: ML model, XAI, recommender, prioritization,
     revenue impact).

In a real deployment, `load_raw_data()` would instead read from a
warehouse (Snowflake/BigQuery), a CRM export, or a streaming source
(Kafka -> data lake). Everything downstream is agnostic to that change
as long as the output schema is respected.
"""

import numpy as np
import pandas as pd
from pathlib import Path

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "telecom_customers.csv"
PROCESSED_PATH = Path(__file__).resolve().parents[1] / "data" / "processed" / "customers_features.csv"

RANDOM_SEED = 42


def generate_synthetic_data(n_customers: int = 7000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Generates a realistic synthetic telecom customer base.

    The churn label is NOT random -- it is generated from a logistic
    function of the underlying features, mirroring real-world churn
    drivers (short tenure, month-to-month contracts, high charges,
    no tech support, electronic check payment, etc). This gives the
    downstream ML model genuine, learnable signal and lets XAI recover
    sensible feature importances.
    """
    rng = np.random.default_rng(seed)

    customer_id = [f"CUST-{100000 + i}" for i in range(n_customers)]
    gender = rng.choice(["Male", "Female"], n_customers)
    senior_citizen = rng.choice([0, 1], n_customers, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], n_customers, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], n_customers, p=[0.3, 0.7])

    tenure = rng.integers(0, 73, n_customers)  # months
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"], n_customers, p=[0.55, 0.24, 0.21]
    )
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        n_customers, p=[0.34, 0.23, 0.22, 0.21]
    )
    paperless_billing = rng.choice(["Yes", "No"], n_customers, p=[0.59, 0.41])
    internet_service = rng.choice(["DSL", "Fiber optic", "No"], n_customers, p=[0.34, 0.44, 0.22])
    tech_support = np.where(internet_service == "No", "No internet service",
                             rng.choice(["Yes", "No"], n_customers, p=[0.4, 0.6]))
    online_security = np.where(internet_service == "No", "No internet service",
                                rng.choice(["Yes", "No"], n_customers, p=[0.36, 0.64]))
    streaming_tv = np.where(internet_service == "No", "No internet service",
                             rng.choice(["Yes", "No"], n_customers, p=[0.45, 0.55]))
    multiple_lines = rng.choice(["Yes", "No", "No phone service"], n_customers, p=[0.42, 0.48, 0.10])

    base_charge = np.where(internet_service == "Fiber optic", 70,
                   np.where(internet_service == "DSL", 45, 20))
    monthly_charges = np.round(
        base_charge + rng.normal(15, 12, n_customers) +
        (multiple_lines == "Yes") * 8 +
        (streaming_tv == "Yes") * 10, 2
    ).clip(18.0, 150.0)

    total_charges = np.round(monthly_charges * tenure * rng.uniform(0.92, 1.05, n_customers) + 1, 2)

    num_support_calls = rng.poisson(1.4, n_customers) + (tech_support == "No").astype(int) * rng.poisson(0.8, n_customers)

    # ---- Logistic churn-probability model (the "ground truth" business process) ----
    z = (
        -1.6
        - 0.045 * tenure
        + 0.019 * monthly_charges
        + (contract == "Month-to-month") * 1.15
        + (contract == "One year") * 0.25
        + (payment_method == "Electronic check") * 0.55
        + (tech_support == "No") * 0.45
        + (online_security == "No") * 0.30
        + (internet_service == "Fiber optic") * 0.35
        + (paperless_billing == "Yes") * 0.20
        + 0.12 * num_support_calls
        + (senior_citizen == 1) * 0.25
        - (partner == "Yes") * 0.15
        - (dependents == "Yes") * 0.20
    )
    churn_prob = 1 / (1 + np.exp(-z))
    churn = rng.binomial(1, churn_prob)

    df = pd.DataFrame({
        "customer_id": customer_id,
        "gender": gender,
        "senior_citizen": senior_citizen,
        "partner": partner,
        "dependents": dependents,
        "tenure_months": tenure,
        "contract": contract,
        "payment_method": payment_method,
        "paperless_billing": paperless_billing,
        "internet_service": internet_service,
        "multiple_lines": multiple_lines,
        "tech_support": tech_support,
        "online_security": online_security,
        "streaming_tv": streaming_tv,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "num_support_calls": num_support_calls,
        "churn": churn,
    })

    # Inject a small amount of realistic messiness for the "data engineering" step
    # to actually have something to clean.
    missing_idx = rng.choice(df.index, size=int(0.015 * n_customers), replace=False)
    df.loc[missing_idx, "total_charges"] = np.nan
    dup_idx = rng.choice(df.index, size=int(0.01 * n_customers), replace=False)
    df = pd.concat([df, df.loc[dup_idx]], ignore_index=True)

    return df


def load_raw_data(force_regenerate: bool = False) -> pd.DataFrame:
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    if RAW_PATH.exists() and not force_regenerate:
        return pd.read_csv(RAW_PATH)
    df = generate_synthetic_data()
    df.to_csv(RAW_PATH, index=False)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Deduplication, missing-value imputation, type coercion."""
    df = df.drop_duplicates(subset="customer_id").copy()

    # Impute missing total_charges with monthly_charges * tenure (business rule)
    mask = df["total_charges"].isna()
    df.loc[mask, "total_charges"] = df.loc[mask, "monthly_charges"] * df.loc[mask, "tenure_months"]
    df["total_charges"] = df["total_charges"].fillna(df["total_charges"].median())

    df["tenure_months"] = df["tenure_months"].clip(lower=0)
    df["monthly_charges"] = df["monthly_charges"].clip(lower=0)
    df["churn"] = df["churn"].astype(int)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates business-meaningful derived features used across the whole
    platform (model, explainability narratives, recommender, CLV calc).
    """
    df = df.copy()

    df["avg_monthly_spend"] = (df["total_charges"] / df["tenure_months"].replace(0, 1)).round(2)
    df["tenure_years"] = (df["tenure_months"] / 12).round(2)
    df["is_new_customer"] = (df["tenure_months"] <= 6).astype(int)
    df["high_support_burden"] = (df["num_support_calls"] >= 3).astype(int)
    df["num_addon_services"] = (
        (df["tech_support"] == "Yes").astype(int)
        + (df["online_security"] == "Yes").astype(int)
        + (df["streaming_tv"] == "Yes").astype(int)
        + (df["multiple_lines"] == "Yes").astype(int)
    )
    df["charge_per_service"] = (df["monthly_charges"] / (df["num_addon_services"] + 1)).round(2)

    # Estimated Customer Lifetime Value (simplified business formula):
    # CLV = monthly_charges * expected remaining lifetime (months), discounted
    # Expected remaining lifetime is contract-dependent as a business assumption.
    contract_expected_life = df["contract"].map(
        {"Month-to-month": 10, "One year": 20, "Two year": 34}
    )
    df["expected_remaining_months"] = contract_expected_life
    df["estimated_clv"] = (df["monthly_charges"] * df["expected_remaining_months"]).round(2)

    return df


def run_data_engineering_pipeline(force_regenerate: bool = False) -> pd.DataFrame:
    raw = load_raw_data(force_regenerate=force_regenerate)
    cleaned = clean_data(raw)
    featured = engineer_features(cleaned)
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    featured.to_csv(PROCESSED_PATH, index=False)
    print(f"[data_engineering] raw={len(raw)} rows -> cleaned/featured={len(featured)} rows")
    print(f"[data_engineering] saved -> {PROCESSED_PATH}")
    return featured


if __name__ == "__main__":
    run_data_engineering_pipeline(force_regenerate=True)
