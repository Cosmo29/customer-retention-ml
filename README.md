# Cell2Cell Customer Retention & Drift Platform

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Ensembles](https://img.shields.io/badge/Models-XGBoost%20%7C%20LightGBM%20%7C%20CatBoost-2563EB)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-33%20Passed-16A34A)

Production telecom churn prediction and retention ROI optimization platform built on the **Cell2Cell dataset (`51,047` subscribers, USD unit economics)**. Combines a leakage-free multi-GBDT ensemble (`BlendedGBDT`), Platt probability calibration, fast cached SHAP explanations, **two-tier ROI-gated outreach (`PAID_RETENTION_OFFER` + `$0.25` `LOW_COST_CHECKIN`)**, deterministic A/B holdouts, SQLite + PSI/KS/TVD drift monitoring, and automated champion/challenger retraining.

---

## Executive Highlights (`n = 10,210` Holdout Exam)

| Metric | Proactive Outbound (`$2` / `25%` save) | Reactive Save Desk (`$5` / `35%` save) | Impact vs. Baseline |
|---|---:|---:|---|
| **Paid-Offer Non-Churner Waste** | `1,034` *(down from `2,701`)* | `1,053` *(down from `2,648`)* | **`-61.7%` / `-60.2%` fewer wasted discounts** |
| **Paid-Tier Precision (`0.40–0.75, ROI >= 1.0x`)** | **`49.01%`** (`+8.27 pp`) | **`48.91%`** (`+7.79 pp`) | `1.70x` lift vs. `28.81%` base churn |
| **Two-Tier Combined ROI (`Paid + $0.25 Check-In`)** | **`2.04x`** (`$63,879` net) | **`2.37x`** (`$94,792` net) | Preserves `63.6%–63.9%` churn recall |
| **Top-10% Risk Ranking Precision / ROI** | **`54.95%`** / `1.85x` | **`55.34%`** / `2.34x` | `$28,966` / `$43,398` net profit |
| **Total Spend vs. Blanket Treat-All** | `$31,242` *(vs. `$166,566`)* | `$39,945` *(vs. `$197,196`)* | **`$135K+` / `$157K+` budget saved** |

---

## End-to-End Architecture

```mermaid
flowchart LR
    A["Raw Cell2Cell CSV<br/>(51,047 rows, 58 cols)"] --> B["Clean & Feature Engine<br/>(Preserve NaNs, +14 ratios & LTV)"]
    B --> C{"Dual Operational Modes<br/>80/20 Stratified Split"}
    C -->|"Proactive (74 cols)"| D["In-Fold ColumnTransformer<br/>Median+Missing Flag, ServiceArea & TargetEnc"]
    C -->|"Reactive (78 cols)"| D
    D --> E["5-Fold Optuna (XGB, LGB, CAT)<br/>+ Learned Blend + Platt Sigmoid"]
    E --> F["Two-Tier ROI Decision Gate<br/>(NO_OFFER / $0.25 Check-In / Paid / Review)"]
    F --> G["FastAPI (/predict, /batch)<br/>& 4-Tab Streamlit UI + SHAP"]
    G --> H["SQLite Telemetry & Drift<br/>(PSI, KS, TVD, A/B Uplift)"]
    H -->|"Drift / Performance Drop"| I["Champion/Challenger<br/>Retrain Gate"]
```

---

## Key Capabilities

### 1. Leakage-Free Feature & Encoding Pipeline ([data_loader.py](backend/core/data_loader.py), [classifier.py](backend/models/classifier.py))
- Keeps `"Unknown"` `HandsetPrice` (`56.78%` of rows) and sparse fields as `NaN` prior to splitting—zero pre-split imputation leakage.
- Engineers **14 domain, behavioral, trend, and continuous ratio features**:
  `recurring_vs_total_rev`, `inbound_outbound_ratio`, `peak_offpeak_ratio`, `equipment_to_tenure_ratio`, `calls_per_minute`, `revenue_vs_minutes_trend`, `active_sub_ratio`, `overage_to_recurring_ratio`, `equipment_x_tenure_log`, `trend_divergence_scaled`, `minutes_per_recurring_dollar`, `handset_to_rev_ratio`, `care_per_drop_ratio`, `offpeak_call_share` (plus `care_call_rate`, `drop_block_rate`, `revenue_per_minute`, `equipment_age_years`, `is_new_customer`, `overage_ratio`, `has_handset_price`, and USD `LTV`).
- Applies in-fold `SimpleImputer(strategy="median", add_indicator=True)`, `ServiceAreaEncoder` (frequency, missing flag, Top-20 One-Hot), and in-fold `TargetEncoder` (`ServiceArea_target_enc`) across `747` service areas.

### 2. Dual-Mode Multi-GBDT Ensemble & Calibration ([train.py](scripts/train.py))
- **Proactive Outbound (`$2.00` contact, `25%` save rate):** Drops post-retention-call features (`RetentionCalls`, `RetentionOffersAccepted`, `MadeCallToRetentionTeam`, `made_retention_call`) so outbound campaigns never leak call-desk outcomes.
- **Reactive Save Desk (`$5.00` agent call, `35%` save rate):** Includes inbound retention-call history for live agent triage.
- **Optuna + Learned Blend + Calibration:** Tunes `XGBoost` (`20` trials), `LightGBM` (`15` trials), and `CatBoost` (`10` trials) in 5-fold CV optimizing `0.5 * ROC-AUC + 0.5 * PR-AUC`, learns non-negative simplex weights `(XGB, LGB, CAT)` via `learn_blend_weights`, promotes `BlendedGBDT` only when it strictly beats every single family on CV, and wraps with 5-fold Platt (`sigmoid`) calibration.

### 3. Two-Tier ROI-Gated Outreach & A/B Holdouts ([business_metrics.py](backend/utils/business_metrics.py))
Instead of sending paid `3%–5%` LTV discounts to every subscriber in the `0.30–0.75` band, outreach is routed through a strict expected-ROI hurdle (`MIN_EXPECTED_ROI = 1.0`, `LOW_COST_CHECKIN_USD = 0.25`):

| Outreach Tier | Rule | Intervention Cost | Action |
|---|---|---:|---|
| **`NO_OFFER`** | `churn_prob < 0.30` | `$0.00` | Sure-Thing guard; keep in organic lifecycle nurture |
| **`LOW_COST_CHECKIN`** | `0.30 <= p < 0.40`, or `0.40–0.75` with `prob_weighted_roi < min_roi` | `$0.25` | Automated SMS/in-app quality check-in (no promo credit) |
| **`PAID_RETENTION_OFFER`** | `0.40 <= p <= 0.75` **and** `prob_weighted_roi >= min_roi` | `$2/$5` + `3%–5%` LTV offer | Targeted retention offer, ranked by EV with optional `max_targets` cap |
| **`ESCALATED_REVIEW`** | `churn_prob > 0.75` | `$0.00` | Lost-Cause guard; specialist root-cause review without burning discounts |

Supports deterministic SHA-256 `CONTROL_NO_OFFER` vs. `TREATMENT` holdout assignment (`holdout_rate`), fast cached fold-0 `TreeExplainer` SHAP (`fast_single_fold=True`), SQLite telemetry ([store.py](backend/utils/store.py)), PSI/KS/TVD & causal uplift monitoring ([drift.py](backend/monitoring/drift.py)), and automated champion/challenger promotion ([retrain_if_drifted.py](scripts/retrain_if_drifted.py)).

---

## EDA Discoveries (Univariate, Bivariate & Multivariate)

Systematic EDA in [churn_analysis.ipynb](notebooks/churn_analysis.ipynb) uncovered strong non-linear churn pockets and missingness signals:

- **1-Year Tenure & Equipment Cliffs:** Accounts at `<= 9` months churn at only **`15.8%`**, then spike to **`36.9%`** at `10–12` months; `CurrentEquipmentDays` jumps from `19.9%` (`153–247d`) to **`36.2%`** (`329–432d`).
- **Peak 2D Hotspot (`46.7%` churn):** Newer customers (`<= 11m`) carrying an older handset (`330–515d`, `n = 871`) churn at **`46.7%`** vs. **`17.0%`** for long-tenure (`25m+`) customers with newer devices.
- **Usage vs. Bill Shock:** Growing usage (`PercChangeMinutes > +100`) keeps churn low (`21.5%–22.5%`) unless accompanied by a bill hike (`> +$15`, jumping to **`30.6%`**).
- **Missingness & Device Signals:** Missing `MonthlyRevenue` (`n = 156`) churns at **`44.87%`**, `"Unknown"` `HandsetPrice` (`56.78%` of rows) churns at **`30.17%`** vs. `27.04%` known, and non-web-capable phones (`HandsetWebCapable = No`) churn at **`37.35%`** vs. **`27.89%`** (`+9.46 pp`).

| Bivariate Churn Drivers | Multivariate Churn Hotspots |
| :---: | :---: |
| ![Bivariate Churn Drivers](docs/figures/eda_bivariate.png) | ![Multivariate Churn Heatmaps](docs/figures/eda_multivariate.png) |

---

## Holdout Test Results (`n = 10,210`, 20% Stratified Split)

Shared stratified split across both modes: `40,837` train (`28.82%` churn) / `10,210` held-out test (`28.81%` churn).

### Model Discrimination & Calibration

| Mode | Model & Learned Weights (`XGB/LGB/CAT`) | Features (`Raw -> Proc`) | Calibration | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test Brier |
|---|---|---|---:|---:|---:|---:|---:|
| **Proactive Outbound** | `BlendedGBDT (0.47 / 0.31 / 0.22)` | `74 -> 158` | `sigmoid` | `0.6851` *(uncal `.6853`)* | **0.6834** | **0.4609** | **0.1872** |
| **Reactive Save Desk** | `BlendedGBDT (0.41 / 0.31 / 0.28)` | `78 -> 163` | `sigmoid` | `0.6871` *(uncal `.6873`)* | **0.6851** | **0.4636** | **0.1868** |

### Targeting Strategy Comparison (USD)

| Mode | Strategy | Customers Targeted | Recall | Precision | Lift | Spend ($) | Expected Net Profit ($) | ROI |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Proactive | **Top-10% Risk Ranking** | `1,021` (`10.0%`) | `19.07%` | **`54.95%`** | `1.91x` | `$15,676` | **`$28,966`** | **`1.85x`** |
| Proactive | **Paid Tier (`0.40–0.75, ROI >= 1.0x`)** | `2,028` (`19.9%`) | `33.79%` | **`49.01%`** | `1.70x` | `$30,601` | **`$50,830`** | **`1.66x`** |
| Proactive | **Two-Tier Combined (`Paid + $0.25 Check-In`)** | `4,592` (`2,028` paid + `2,564` check-in) | `63.60%` | `40.74%` | `1.41x` | `$31,242` | **`$63,879`** | **`2.04x`** |
| Proactive | Persuadables (`+EV in 0.30–0.75`) | `4,558` (`44.6%`) | `63.12%` | `40.74%` | `1.41x` | `$69,148` | `$80,731` | `1.17x` |
| Proactive | Top-30% Risk Ranking | `3,063` (`30.0%`) | `47.04%` | `45.18%` | `1.57x` | `$46,034` | `$64,723` | `1.41x` |
| Proactive | Blanket Treat-All (`100%`) | `10,210` (`100%`) | `100.00%` | `28.81%` | `1.00x` | `$166,566` | `$83,443` | `0.50x` |
| Reactive | **Top-10% Risk Ranking** | `1,021` (`10.0%`) | `19.20%` | **`55.34%`** | `1.92x` | `$18,563` | **`$43,398`** | **`2.34x`** |
| Reactive | **Paid Tier (`0.40–0.75, ROI >= 1.0x`)** | `2,061` (`20.2%`) | `34.26%` | **`48.91%`** | `1.70x` | `$39,321` | **`$82,696`** | **`2.10x`** |
| Reactive | **Two-Tier Combined (`Paid + $0.25 Check-In`)** | `4,559` (`2,061` paid + `2,498` check-in) | `63.90%` | `41.24%` | `1.43x` | `$39,945` | **`$94,792`** | **`2.37x`** |
| Reactive | Persuadables (`+EV in 0.30–0.75`) | `4,497` (`44.0%`) | `62.85%` | `41.12%` | `1.43x` | `$81,969` | **`$128,827`** | `1.57x` |
| Reactive | Top-30% Risk Ranking | `3,063` (`30.0%`) | `47.59%` | `45.71%` | `1.59x` | `$55,382` | `$103,133` | `1.86x` |
| Reactive | Blanket Treat-All (`100%`) | `10,210` (`100%`) | `100.00%` | `28.81%` | `1.00x` | `$197,196` | `$152,816` | `0.77x` |

### Top-10 Global SHAP Churn Drivers (Proactive)

| Rank | Feature | Mean \|SHAP\| | Feature | Mean \|SHAP\| |
|---:|---|---:|---|---:|
| 1 | `CurrentEquipmentDays` | `0.1768` | `equipment_age_years` *(Rank 6)* | `0.0592` |
| 2 | `MonthsInService` | `0.1542` | `AgeHH1` *(Rank 7)* | `0.0574` |
| 3 | `equipment_to_tenure_ratio` | `0.0758` | `PercChangeMinutes` *(Rank 8)* | `0.0571` |
| 4 | `drop_block_rate` | `0.0666` | `TotalRecurringCharge` *(Rank 9)* | `0.0568` |
| 5 | `CreditRating_5-Low` | `0.0623` | `recurring_vs_total_rev` *(Rank 10)* | `0.0559` |

*(In Reactive mode, `trend_divergence_scaled` also enters Top-10 at Rank 7 with `0.0581`.)*

| Proactive vs. Reactive Holdout | Threshold Profit & Top-K Lift |
| :---: | :---: |
| ![Proactive vs Reactive](docs/figures/proactive_vs_reactive.png) | ![Threshold and Profit Curve](docs/figures/threshold_and_profit_curve.png) |
| **Global SHAP Importances** | **Platt Sigmoid Calibration** |
| ![Feature Importance SHAP](docs/figures/feature_importance.png) | ![Calibration Curve](docs/figures/calibration_curve.png) |

---

## Interactive Notebooks & Documentation

- [notebooks/churn_analysis.ipynb](notebooks/churn_analysis.ipynb) — Executive analysis, systematic EDA, Proactive vs. Reactive comparison, SHAP, & drift check
- [notebooks/data_preprocessing_walkthrough.ipynb](notebooks/data_preprocessing_walkthrough.ipynb) — Interactive schema validation, cleaning, feature engineering, & `ColumnTransformer` walkthrough
- [notebooks/training_walkthrough.ipynb](notebooks/training_walkthrough.ipynb) — Interactive Optuna tuning, learned blend weights, calibration, & business evaluation walkthrough
- [notebooks/monitoring_walkthrough.ipynb](notebooks/monitoring_walkthrough.ipynb) — Interactive SQLite telemetry, PSI/KS/TVD drift, & A/B causal uplift walkthrough
- [docs/DEV_CYCLE_REPORT.md](docs/DEV_CYCLE_REPORT.md) — Chronological engineering log, metrics, and design rationale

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
├── notebooks/                     # 4 executed interactive walkthrough & analysis notebooks
├── scripts/
│   ├── train.py                   # Multi-model Optuna + learned blend + calibration + SHAP + figure export
│   └── retrain_if_drifted.py      # Drift-triggered champion/challenger retrain & atomic promotion gate
├── tests/                         # 33 unit & integration tests (data, metrics, pipeline, train, drift, API, gate)
├── artifacts/                     # churn_model.joblib, training_metadata.json, predictions.db
└── docs/figures/                  # Model curves + Univariate/Bivariate/Multivariate EDA charts
```

---

## Quick Start & Deployment

### 1. Environment Setup (Python 3.11 + `uv`)

```powershell
uv venv --python 3.11 .venv
uv pip install -r requirements.txt
```

### 2. Train Dual-Mode Models & Run Tests

```powershell
# Windows PowerShell (use .venv/bin/python on Linux/macOS)
.venv\Scripts\python.exe scripts/train.py
.venv\Scripts\python.exe -m pytest -v
```

### 3. Launch Streamlit Dashboard & FastAPI Service

```powershell
.venv\Scripts\streamlit.exe run frontend/app.py
.venv\Scripts\uvicorn.exe backend.api:app --reload
```

Or run both services together via Docker Compose (`API :8000` + `UI :8501`):

```bash
docker compose up --build
```

### 4. Example API Call (`POST /predict`)

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "CustomerID": "CUST_104",
    "mode": "proactive",
    "min_roi": 1.0,
    "MonthlyRevenue": 115.0,
    "MonthlyMinutes": 620.0,
    "TotalRecurringCharge": 85.0,
    "CustomerCareCalls": 4.0,
    "DroppedCalls": 6.0,
    "BlockedCalls": 1.0,
    "MonthsInService": 14,
    "CurrentEquipmentDays": 620,
    "PercChangeMinutes": -140.0
  }'
```

### 5. Automated Drift-Triggered Retraining Gate

```powershell
.venv\Scripts\python.exe scripts/retrain_if_drifted.py --dry-run
```

### Runtime Environment Variables & API Reference

- `ALLOWED_ORIGINS` — Comma-separated CORS origins (defaults to `http://localhost:8501,http://127.0.0.1:8501,http://localhost:8000,http://127.0.0.1:8000`).
- `RETENTION_API_KEY` — Optional shared secret; requires matching `X-API-Key` header on `/predict`, `/predict/batch`, `/outcomes`, `/metrics`, and `/monitoring/drift` (`GET /` stays public).
- `PREDICTIONS_DB_PATH` — Optional SQLite path override (defaults to `artifacts/predictions.db`).

| Endpoint | Purpose |
|---|---|
| `GET /` | Public health check, loaded modes, USD currency, and cutoffs |
| `GET /model/info?mode=proactive\|reactive` | Mode metrics, Top-K & Persuadables benchmarks, Top-10 SHAP drivers |
| `POST /predict` | Single-customer churn risk, `outreach_tier`, `treatment_group`, USD ROI, Top-5 SHAP drivers |
| `POST /predict/batch` | Vectorized batch scoring (`persuadables` \| `topk`, `min_roi`, `max_targets`, `holdout_rate`) |
| `POST /outcomes` | Record delayed churn and offer-acceptance ground truth |
| `GET /metrics?mode=proactive\|reactive` | SQLite operational, uplift, and A/B treatment metrics |
| `GET /monitoring/drift?mode=proactive\|reactive` | PSI/KS/TVD data drift, score drift, realized USD ROI, and `ab_causal_uplift` |
