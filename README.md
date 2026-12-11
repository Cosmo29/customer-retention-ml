# Cell2Cell Customer Retention & Drift Platform

Business-optimized telecom churn prediction, **Persuadables-band uplift targeting with capacity caps & A/B holdouts**, **fast cached SHAP explainability**, **dual-mode (Proactive / Reactive) `BlendedGBDT` scoring**, **SQLite + PSI/KS/TVD causal drift monitoring**, and **automated champion/challenger retraining** built on the Cell2Cell dataset (`51,047` subscribers, USD unit economics).

---

## Key Capabilities

- **Leakage-Free Feature & Encoding Pipeline:** Coerces `"Unknown"` `HandsetPrice` (`56.78%` of rows) to `NaN` with zero pre-split imputation, adds 5 behavioral interaction features (`recurring_vs_total_rev`, `inbound_outbound_ratio`, `peak_offpeak_ratio`, `equipment_to_tenure_ratio`, `calls_per_minute`), applies in-fold `SimpleImputer(strategy="median", add_indicator=True)`, and combines `ServiceAreaEncoder` (frequency + missing flag + Top-20 OHE) with leak-free in-fold `sklearn.preprocessing.TargetEncoder` (`ServiceArea_target_enc`) across `747` service areas.
- **Blended GBDT Ensemble & Calibration:** Compares Optuna-tuned `XGBoost`, `LightGBM`, `CatBoost`, and `BlendedGBDT` (`XGBoost + LightGBM + CatBoost`) in 5-fold CV, wrapping the winning `BlendedGBDT` with 5-fold Platt (`sigmoid`) calibration.
- **Fast Single-Fold Cached SHAP:** Uses `TreeExplainer` with in-memory caching and `fast_single_fold=True` (fold-0 `XGBoost + LightGBM + CatBoost` explainers warmed on FastAPI and Streamlit startup) for `~300ms` warm single-customer Top-5 SHAP drivers (`~32x` faster than uncached full-ensemble SHAP).
- **Dual Operational Modes (`proactive` vs. `reactive`):**
  - **Proactive Outbound (`$2.00` contact, `25%` save rate):** Excludes post-retention-call features (`RetentionCalls`, `RetentionOffersAccepted`, `MadeCallToRetentionTeam`) to prevent target leakage in outbound campaigns.
  - **Reactive Save Desk (`$5.00` agent cost, `35%` save rate):** Incorporates inbound retention-call history for live save-desk triage.
- **US Telecom Unit Economics (USD):** `12`-month LTV at `50%` service gross margin (`GROSS_MARGIN = 0.50`) with segment offer tiers (`3%` Low-Value `<= $50`, `4%` Medium-Value `$50–$80`, `5%` High-Value `> $80`).
- **Persuadables Targeting, Capacity Cap & Deterministic A/B Holdout:** Targets `PERSUADABLE` subscribers (`0.30 <= p <= 0.75`, `+EV`) while skipping `SURE_THING` (`< 0.30`) and `LOST_CAUSE` (`> 0.75`), supports `max_targets` monthly budget caps ranked by expected net profit, and assigns deterministic SHA-256 `CONTROL_NO_OFFER` vs. `TREATMENT` holdouts (`$0` spend on controls) for causal uplift measurement.
- **Production Telemetry, Causal Drift & Promotion Gate:** SQLite `PredictionStore` logs predictions, uplift quadrants, `treatment_group`, and delayed outcomes; `compute_drift_report` tracks numeric PSI/KS, categorical PSI/TVD, prediction shift, realized USD ROI, and `ab_causal_uplift`; `scripts/retrain_if_drifted.py` automates drift-triggered champion/challenger non-regression promotion.

---

## Holdout Test Results (`n = 10,210`, 20% Stratified Split)

Shared split across both modes: `40,837` train (`28.82%` churn) / `10,210` held-out test (`28.81%` churn).

### Model Discrimination & Calibration

| Mode | Model Family | Features (`Raw -> Proc`) | Calibration | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Brier |
|---|---|---|---|---:|---:|---:|---:|
| **Proactive Outbound** | `BlendedGBDT` | `65 -> 143` | `sigmoid` | `0.6847` | **0.6835** | **0.4614** | **0.1871** |
| **Reactive Save Desk** | `BlendedGBDT` | `69 -> 148` | `sigmoid` | `0.6868` | **0.6862** | **0.4645** | **0.1866** |

### Targeting Strategy Comparison (USD)

| Mode | Strategy | Customers Targeted | Recall | Precision | Lift | Spend ($) | Expected Net Profit ($) | ROI |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Proactive | **Persuadables (+EV in 0.30–0.75)** | `4,561` (`44.7%`) | `62.95%` | `40.61%` | `1.41x` | `$69,408` | **`$80,980`** | **`1.17x`** |
| Proactive | **Top-30% Risk Ranking** | `3,063` (`30.0%`) | `47.14%` | `45.28%` | `1.57x` | `$46,262` | **`$63,991`** | **`1.38x`** |
| Proactive | Blanket Treat-All (`100%`) | `10,210` (`100%`) | `100.00%` | `28.81%` | `1.00x` | `$166,566` | `$83,443` | `0.50x` |
| Reactive | **Persuadables (+EV in 0.30–0.75)** | `4,480` (`43.9%`) | `61.96%` | `40.69%` | `1.41x` | `$82,179` | **`$126,487`** | **`1.54x`** |
| Reactive | **Top-30% Risk Ranking** | `3,063` (`30.0%`) | `47.59%` | `45.71%` | `1.59x` | `$55,539` | **`$101,838`** | **`1.83x`** |
| Reactive | Blanket Treat-All (`100%`) | `10,210` (`100%`) | `100.00%` | `28.81%` | `1.00x` | `$197,196` | `$152,816` | `0.77x` |

### Top Global SHAP Churn Drivers (Proactive)

1. `MonthsInService` (`0.1748`)
2. `CurrentEquipmentDays` (`0.1646`)
3. `PercChangeMinutes` (`0.1521`)
4. `MonthlyMinutes` (`0.0848`)
5. `UniqueSubs` (`0.0841`)
6. `equipment_to_tenure_ratio` (`0.0806`)
7. `drop_block_rate` (`0.0684`)
8. `CreditRating_5-Low` (`0.0642`)
9. `equipment_age_years` (`0.0639`)
10. `AgeHH1` (`0.0607`)

---

## Project Structure

```text
customer-retention-ml/
├── .github/workflows/ci.yml       # GitHub Actions pytest CI pipeline (Python 3.11)
├── Dockerfile                     # Python 3.11-slim + libgomp1 container image
├── docker-compose.yml             # API (:8000) + Streamlit (:8501) sharing ./artifacts
├── backend/
│   ├── config.py                  # USD telecom economics, schema & mode constants
│   ├── api.py                     # FastAPI dual-mode inference, SHAP, A/B holdout, auth & drift API
│   ├── core/data_loader.py        # Validation, cleaning, feature engineering, profiling & inference prep
│   ├── models/classifier.py       # ServiceAreaEncoder, TargetEncoder, BlendedGBDT, cached SHAP, baseline
│   ├── monitoring/drift.py        # Numeric PSI/KS, categorical PSI/TVD, prediction, ROI & A/B uplift drift
│   └── utils/
│       ├── business_metrics.py    # USD ROI, Top-K, Persuadables, capacity cap & deterministic A/B holdout
│       └── store.py               # SQLite PredictionStore with automatic schema migration
├── frontend/
│   └── app.py                     # 3-Tab Streamlit UI (Single+SHAP, Batch Uplift/Cap/A-B, Drift & Causal ROI)
├── notebooks/
│   ├── churn_analysis.ipynb       # Executed executive summary notebook
│   ├── data_preprocessing_walkthrough.ipynb
│   ├── training_walkthrough.ipynb
│   └── monitoring_walkthrough.ipynb
├── scripts/
│   ├── train.py                   # Dual-mode Optuna + BlendedGBDT + calibration + SHAP + figure pipeline
│   └── retrain_if_drifted.py      # Drift-triggered champion/challenger retrain & atomic promotion gate
├── tests/                         # Unit & integration tests (data, metrics, pipeline, train, monitoring, API, gate)
├── artifacts/                     # churn_model.joblib, training_metadata.json, predictions.db
└── docs/figures/                  # feature_importance, threshold_and_profit_curve, calibration_curve, proactive_vs_reactive
```

---

## Quick Start & Deployment

### 1. Environment Setup (Python 3.11 + `uv`)

```powershell
uv venv --python 3.11 .venv
uv pip install -r requirements.txt
```

### 2. Train Dual-Mode Models & Export Artifacts

```powershell
.venv\Scripts\python.exe scripts/train.py
```

### 3. Run Full Test Suite

```powershell
.venv\Scripts\python.exe -m pytest -v
```

### 4. Start Streamlit Dashboard & FastAPI Service

```powershell
.venv\Scripts\streamlit.exe run frontend/app.py
.venv\Scripts\uvicorn.exe backend.api:app --reload
```

Or run both services together via Docker Compose:

```bash
docker compose up --build
```

### 5. Security & Runtime Environment Variables

- `ALLOWED_ORIGINS` — Comma-separated CORS origins (defaults to `http://localhost:8501,http://127.0.0.1:8501,http://localhost:8000,http://127.0.0.1:8000`).
- `RETENTION_API_KEY` — Optional shared secret; when set, requires matching `X-API-Key` header on `/predict`, `/predict/batch`, `/outcomes`, `/metrics`, and `/monitoring/drift` (`GET /` remains public for health checks).
- `PREDICTIONS_DB_PATH` — Optional SQLite database path override (defaults to `artifacts/predictions.db`).

### 6. Automated Drift-Triggered Retraining Gate

```powershell
.venv\Scripts\python.exe scripts/retrain_if_drifted.py --dry-run
```

API endpoints:
- `GET /` — Public health check, active modes, and cutoffs
- `GET /model/info?mode=proactive|reactive` — Mode metrics, Top-K & Persuadables tables, SHAP features
- `POST /predict` — Single-customer churn risk, uplift quadrant, `treatment_group`, USD economics, and Top-5 SHAP drivers
- `POST /predict/batch` — Vectorized batch scoring with `targeting_mode: "persuadables" | "topk"`, `max_targets`, and `holdout_rate`
- `POST /outcomes` — Record delayed churn and offer-acceptance ground truth
- `GET /metrics?mode=proactive|reactive` — SQLite operational, uplift, and A/B treatment metrics
- `GET /monitoring/drift?mode=proactive|reactive` — PSI/KS/TVD data, score, realized USD ROI, and `ab_causal_uplift` report
