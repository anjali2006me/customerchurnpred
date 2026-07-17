# Customer Churn Retention Platform
### An end-to-end, AI-enabled decision support system — not just a model.

This project demonstrates the **complete lifecycle** of a business-ready ML application:

```
Data Engineering  →  ML Churn Prediction  →  Explainable AI  →  Recommendation Engine
       →  Customer Prioritization  →  Revenue Impact Analysis  →  BI Dashboard
```

Every stage is a real, runnable Python module. Nothing here is a toy notebook —
this is structured the way a data science team would actually ship it.

---

## 1. Project Structure

```
churn_platform/
├── data/
│   ├── raw/                        # synthetic raw customer data (generated on first run)
│   └── processed/                  # cleaned + feature-engineered + scored customer tables
├── models/
│   ├── churn_model.joblib          # trained sklearn pipeline
│   ├── metrics.json                # model evaluation metrics
│   └── global_feature_importance.json
├── src/
│   ├── data_engineering.py         # STAGE 1: ingest, clean, feature-engineer
│   ├── train_model.py              # STAGE 2: train + evaluate churn classifier
│   ├── explainability.py           # STAGE 3: SHAP / permutation-based XAI (global + local)
│   ├── recommendation_engine.py    # STAGE 4: rule-based retention action recommender
│   ├── prioritization.py           # STAGE 5: CLV-based customer prioritization
│   └── revenue_impact.py           # STAGE 6: campaign ROI / revenue-impact simulation
├── dashboard/
│   └── streamlit_app.py            # STAGE 7: full interactive Streamlit BI dashboard
├── outputs/
│   ├── dashboard_data.json         # single JSON bundle consumed by any front end
│   └── customer_scores_full.csv    # full scored + prioritized customer base
├── run_pipeline.py                 # orchestrates all 6 stages end-to-end
├── requirements.txt
└── README.md
```

Also included at the top level: **`retention_command_center.html`** — a
self-contained, no-install interactive dashboard (open it directly in any
browser, no server needed) built from one real run of this pipeline.

---

## 2. How each business capability maps to code

| Business capability | Module | What it actually does |
|---|---|---|
| **Data Engineering** | `src/data_engineering.py` | Generates/ingests a realistic telecom customer dataset, cleans it (dedup, imputation), and engineers business features: CLV, tenure buckets, support-burden flags, service bundling ratios. |
| **ML Churn Prediction** | `src/train_model.py` | Trains a Gradient Boosting classifier (scikit-learn) on a one-hot + numeric feature pipeline, picks an F1-optimal decision threshold, and batch-scores the full customer base. |
| **Explainable AI** | `src/explainability.py` | Computes **global** feature importance (what drives churn overall) and **local** per-customer explanations (why *this* customer is at risk) — using SHAP if installed, with an automatic permutation-importance fallback. |
| **Recommendation Engine** | `src/recommendation_engine.py` | Maps each customer's top risk drivers to a ranked list of concrete retention offers (contract incentive, bill relief, proactive outreach, etc.), each with an effectiveness and cost assumption. |
| **Customer Prioritization** | `src/prioritization.py` | Computes **Risk-Adjusted Value at Stake** (churn probability × CLV) and buckets customers into actionable tiers (Critical / High / Medium / Low) so retention teams work the right accounts first. |
| **Revenue Impact Analysis** | `src/revenue_impact.py` | Simulates a retention campaign: expected revenue saved, program cost, net benefit, ROI multiple, and a budget-allocation curve showing diminishing returns as campaign size grows. |
| **BI Dashboard** | `dashboard/streamlit_app.py` + `retention_command_center.html` | Ties every stage above into one interactive, web-based decision support tool for retention/ops teams. |

---

## 3. Quick Start

### Option A — just look at the dashboard (zero install)
Open `retention_command_center.html` directly in any browser. It's fully
self-contained (data is embedded) and needs no server, no Python, nothing.

### Option B — run the full pipeline yourself

```bash
# 1. Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the entire lifecycle end-to-end
python run_pipeline.py

# 4. Launch the live, always-up-to-date BI dashboard
streamlit run dashboard/streamlit_app.py
```

`run_pipeline.py` prints progress for all 6 stages and writes:
- `models/churn_model.joblib` — the trained model
- `data/processed/customers_prioritized.csv` — full scored + prioritized base
- `outputs/dashboard_data.json` — everything the dashboard needs
- `outputs/customer_scores_full.csv` — full customer table for BI tools (Tableau/PowerBI/Excel)

---

## 4. Design decisions worth knowing

- **Synthetic but realistic data.** `generate_synthetic_data()` doesn't
  assign churn randomly — it derives it from a logistic function of tenure,
  contract type, charges, support calls, etc., mirroring known real-world
  churn drivers (similar structure to IBM's public Telco Customer Churn
  dataset). This means the model, XAI, and recommendations all learn genuine,
  interpretable patterns. **Swap in your real customer data** by replacing
  `load_raw_data()` — everything downstream (features, model, XAI,
  recommendations, prioritization, ROI) works unchanged as long as the
  column schema matches.

- **No hard dependency on XGBoost or SHAP.** The pipeline runs on
  scikit-learn alone (GradientBoostingClassifier + permutation importance),
  so it works anywhere with zero extra installs. If you `pip install shap`
  and/or `xgboost`, the code automatically uses them for better local
  explanations / a stronger model — see the `NOTE` at the bottom of
  `train_model.py` and the `SHAP_AVAILABLE` check in `explainability.py`.

- **CLV is a simplified business formula**
  (`monthly_charges × expected_remaining_months`, where remaining months is
  contract-dependent). In a real deployment, replace
  `engineer_features()`'s CLV calc with your finance team's actual CLV model.

- **Recommendation engine is a transparent rule base**, not a black box —
  every retention action, its assumed effectiveness, and its cost are
  defined explicitly in `ACTION_LIBRARY` in `recommendation_engine.py`, so
  the business can audit and edit the logic directly. In production this
  would evolve into an uplift model or bandit that learns real acceptance
  rates from campaign history.

- **Revenue impact assumes a 35% offer-acceptance rate** (typical for
  retention marketing) — change `acceptance_rate` in `revenue_impact.py`
  once you have real campaign response data.

---

## 5. Extending this into a "real" production system

1. Swap `load_raw_data()` for a warehouse query (Snowflake/BigQuery/Redshift).
2. Schedule `run_pipeline.py` as a nightly batch job (Airflow/Prefect/cron).
3. Push `outputs/dashboard_data.json` to an object store (S3) and point the
   static HTML dashboard at it via `fetch()` instead of embedding data inline.
4. Wrap `train_model.py`'s scoring function behind a REST endpoint
   (FastAPI) for real-time scoring at the moment a customer contacts support.
5. Replace the rule-based recommender with a trained uplift model once you
   have A/B test data on which offers actually reduce churn per segment.
