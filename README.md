# Cell2Cell Customer Retention & Drift Platform

Business-optimized telecom churn prediction, **two-tier ROI-gated Persuadables uplift targeting (`0.40–0.75, ROI >= 1.0x` paid offers + `$0.25` check-ins) with capacity caps & A/B holdouts**, **fast cached SHAP explainability**, **dual-mode (Proactive / Reactive) learned-weight `BlendedGBDT` scoring**, **SQLite + PSI/KS/TVD causal drift monitoring**, and **automated champion/challenger retraining** built on the Cell2Cell dataset (`51,047` subscribers, USD unit economics).

---

## Key Capabilities

- **Leakage-Free Feature & Encoding Pipeline:** Coerces `"Unknown"` `HandsetPrice` (`56.78%` of rows) to `NaN` with zero pre-split imputation, adds 9 behavioral & non-linear interaction features (`recurring_vs_total_rev`, `inbound_outbound_ratio`, `peak_offpeak_ratio`, `equipment_to_tenure_ratio`, `calls_per_minute`, `revenue_vs_minutes_trend`, `active_sub_ratio`, `overage_to_recurring_ratio`, `equipment_x_tenure_log`), applies in-fold `SimpleImputer(strategy="median", add_indicator=True)`, and combines `ServiceAreaEncoder` (frequency + missing flag + Top-20 OHE) with leak-free in-fold `sklearn.preprocessing.TargetEncoder` (`ServiceArea_target_enc`) across `747` service areas.
- **Multi-Family Optuna Tuning, Learned Blend Weights & Calibration:** Tunes `XGBoost` (`20` trials), `LightGBM` (`15` trials), and `CatBoost` (`10` trials) in 5-fold CV optimizing `0.5 * ROC-AUC + 0.5 * PR-AUC`, learns non-negative simplex weights `(XGB, LGB, CAT)` via `learn_blend_weights`, selects `BlendedGBDT` only when it strictly outperforms all individual models on CV, and applies 5-fold Platt (`sigmoid`) calibration.
- **Fast Single-Fold Cached SHAP:** Uses `TreeExplainer` with in-memory caching and `fast_single_fold=True` (fold-0 `XGBoost + LightGBM + CatBoost` explainers warmed on FastAPI and Streamlit startup) for fast warm single-customer Top-5 SHAP drivers.
- **Dual Operational Modes (`proactive` vs. `reactive`):**
  - **Proactive Outbound (`$2.00` contact, `25%` save rate):** Excludes post-retention-call features (`RetentionCalls`, `RetentionOffersAccepted`, `MadeCallToRetentionTeam`) to prevent target leakage in outbound campaigns.
  - **Reactive Save Desk (`$5.00` agent cost, `35%` save rate):** Incorporates inbound retention-call history for live save-desk triage.
- **US Telecom Unit Economics (USD):** `12`-month LTV at `50%` service gross margin (`GROSS_MARGIN = 0.50`) with segment offer tiers (`3%` Low-Value `<= $50`, `4%` Medium-Value `$50–$80`, `5%` High-Value `> $80`).
- **Two-Tier ROI-Gated Outreach, Capacity Cap & A/B Holdout (`min_roi = 1.0`):**
  - `NO_OFFER` (`p < 0.30`): skip incentives (`$0.00`).
  - `LOW_COST_CHECKIN` (`0.30 <= p < 0.40`, or `0.40–0.75` with `prob_weighted_roi < min_roi`): `$0.25` automated quality check-in (no promo credit).
  - `PAID_RETENTION_OFFER` (`0.40 <= p <= 0.75` and `prob_weighted_roi >= min_roi`): targeted retention offer + contact cost, with `max_targets` EV-ranked budget caps and deterministic SHA-256 `CONTROL_NO_OFFER` vs. `TREATMENT` holdouts.
  - `ESCALATED_REVIEW` (`p > 0.75`): specialist root-cause review without burning promo credit.
- **Production Telemetry, Causal Drift & Promotion Gate:** SQLite `PredictionStore` logs predictions, uplift quadrants, `treatment_group`, and delayed outcomes; `compute_drift_report` tracks numeric PSI/KS, categorical PSI/TVD, prediction shift, realized USD ROI, and `ab_causal_uplift`; `scripts/retrain_if_drifted.py` automates drift-triggered champion/challenger non-regression promotion.

---

## Holdout Test Results (`n = 10,210`, 20% Stratified Split)

Shared split across both modes: `40,837` train (`28.82%` churn) / `10,210` held-out test (`28.81%` churn).

### Model Discrimination & Calibration

| Mode | Model Family & Learned Weights (`XGB/LGB/CAT`) | Features (`Raw -> Proc`) | Calibration | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Brier |
|---|---|---|---:|---:|---:|---:|---:|
| **Proactive Outbound** | `BlendedGBDT (0.53 / 0.18 / 0.29)` | `69 -> 150` | `sigmoid` | `0.6852` | **0.6835** | **0.4624** | **0.1871** |
| **Reactive Save Desk** | `BlendedGBDT (0.41 / 0.23 / 0.36)` | `73 -> 155` | `sigmoid` | `0.6875` | **0.6860** | **0.4667** | **0.1865** |

### Targeting Strategy Comparison (USD)

| Mode | Strategy | Customers Targeted | Recall | Precision | Lift | Spend ($) | Expected Net Profit ($) | ROI |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Proactive | **Top-10% Risk Ranking** | `1,021` (`10.0%`) | `19.31%` | **`55.63%`** | `1.93x` | `$15,241` | **`$28,315`** | **`1.86x`** |
| Proactive | **Paid Tier (`0.40–0.75, ROI >= 1.0x`)** | `2,008` (`19.7%`) | `33.72%` | **`49.40%`** | `1.71x` | `$30,533` | **`$51,164`** | **`1.68x`** |
| Proactive | **Two-Tier Combined (`Paid + $0.25 Check-In`)** | `4,583` (`2,008` paid + `2,575` check-in) | `63.49%` | `40.76%` | `1.41x` | `$31,177` | **`$64,139`** | **`2.06x`** |
| Proactive | Persuadables (`+EV in 0.30–0.75`) | `4,548` (`44.5%`) | `62.98%` | `40.74%` | `1.41x` | `$69,351` | `$80,438` | `1.16x` |
| Proactive | Top-30% Risk Ranking | `3,063` (`30.0%`) | `47.21%` | `45.35%` | `1.57x` | `$46,080` | `$64,262` | `1.39x` |
| Proactive | Blanket Treat-All (`100%`) | `10,210` (`100%`) | `100.00%` | `28.81%` | `1.00x` | `$166,566` | `$83,443` | `0.50x` |
| Reactive | **Top-10% Risk Ranking** | `1,021` (`10.0%`) | `19.37%` | **`55.83%`** | `1.94x` | `$18,262` | **`$43,722`** | **`2.39x`** |
| Reactive | **Paid Tier (`0.40–0.75, ROI >= 1.0x`)** | `2,051` (`20.1%`) | `34.16%` | **`49.00%`** | `1.70x` | `$39,467` | **`$83,195`** | **`2.11x`** |
| Reactive | **Two-Tier Combined (`Paid + $0.25 Check-In`)** | `4,570` (`2,051` paid + `2,519` check-in) | `63.60%` | `40.94%` | `1.42x` | `$40,097` | **`$94,862`** | **`2.37x`** |
| Reactive | Persuadables (`+EV in 0.30–0.75`) | `4,506` (`44.1%`) | `62.64%` | `40.90%` | `1.42x` | `$82,252` | `$126,292` | `1.54x` |
| Reactive | Top-30% Risk Ranking | `3,063` (`30.0%`) | `47.48%` | `45.61%` | `1.58x` | `$55,588` | `$101,841` | `1.83x` |
| Reactive | Blanket Treat-All (`100%`) | `10,210` (`100%`) | `100.00%` | `28.81%` | `1.00x` | `$197,196` | `$152,816` | `0.77x` |

### Top Global SHAP Churn Drivers (Proactive)

1. `CurrentEquipmentDays` (`0.1606`)
2. `MonthsInService` (`0.1574`)
3. `revenue_vs_minutes_trend` (`0.0910`)
4. `equipment_to_tenure_ratio` (`0.0793`)
5. `MonthlyMinutes` (`0.0747`)
6. `drop_block_rate` (`0.0709`)
7. `equipment_age_years` (`0.0677`)
8. `CreditRating_5-Low` (`0.0650`)
9. `PercChangeMinutes` (`0.0616`)
10. `AgeHH1` (`0.0569`)

---

## Project Structure

```text
customer-retention-ml/
├── .github/workflows/ci.yml       # GitHub Actions pytest CI pipeline (Python 3.11)
├── Dockerfile                     # Python 3.11-slim + libgomp1 container image
├── docker-compose.yml             # API (:8000) + Streamlit (:8501) sharing ./artifacts
├── backend/
│   ├── config.py                  # USD telecom economics, two-tier outreach & Optuna constants
│   ├── api.py                     # FastAPI dual-mode inference, SHAP, two-tier ROI, auth & drift API
│   ├── core/data_loader.py        # Validation, cleaning, feature engineering, profiling & inference prep
│   ├── models/classifier.py       # ServiceAreaEncoder, TargetEncoder, BlendedGBDT, cached SHAP, baseline
│   ├── monitoring/drift.py        # Numeric PSI/KS, categorical PSI/TVD, prediction, ROI & A/B uplift drift
│   └── utils/
│       ├── business_metrics.py    # USD ROI, Top-K, Persuadables, two-tier outreach, cap & A/B holdout
│       └── store.py               # SQLite PredictionStore with automatic schema migration
├── frontend/
│   └── app.py                     # 4-Tab Streamlit UI (Overview, Single+SHAP, Batch ROI, Drift Monitor)
├── notebooks/
│   ├── churn_analysis.ipynb       # Executed executive summary notebook
│   ├── data_preprocessing_walkthrough.ipynb
│   ├── training_walkthrough.ipynb
│   └── monitoring_walkthrough.ipynb
├── scripts/
│   ├── train.py                   # Multi-model Optuna + learned blend + calibration + SHAP + figure export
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
- `POST /predict` — Single-customer churn risk, `outreach_tier`, `treatment_group`, USD economics, and Top-5 SHAP drivers
- `POST /predict/batch` — Vectorized batch scoring with `targeting_mode: "persuadables" | "topk"`, `min_roi`, `max_targets`, and `holdout_rate`
- `POST /outcomes` — Record delayed churn and offer-acceptance ground truth
- `GET /metrics?mode=proactive|reactive` — SQLite operational, uplift, and A/B treatment metrics
- `GET /monitoring/drift?mode=proactive|reactive` — PSI/KS/TVD data, score, realized USD ROI, and `ab_causal_uplift` report
