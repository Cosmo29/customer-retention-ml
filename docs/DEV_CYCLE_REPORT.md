# Customer Retention ML — v1 Dev Cycle Report

> **Project:** Cell2Cell Telecom Churn Prediction & Retention ROI Optimization  
> **Status:** **v1 Complete & Verified** (`24 / 24` tests passing across 6 test files)

---

## 1. Dev Cycle Log (Steps 1–4)

| Step | What Was Built | Verification & Key Output |
| :--- | :--- | :--- |
| **Step 1: Data & Profiling** | `uv` + Python 3.11 `.venv`, [config.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/backend/config.py), [data_loader.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/backend/core/data_loader.py), [test_data_loader.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/tests/test_data_loader.py) | `9 passed`; profiled `51,047 x 58` Cell2Cell rows (`28.82%` churn, `56.78%` `"Unknown"` `HandsetPrice`, `747` `ServiceArea`s, `50.49%` empirical retention offer acceptance) |
| **Step 2: Preprocessing & CV Benchmark** | Leakage-free `ColumnTransformer` + `ServiceAreaEncoder`, 5-fold CV benchmark (`LogisticRegression`, `LightGBM`, `CatBoost`, `XGBoost`), per-customer FN/FP & ROI in [business_metrics.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/backend/utils/business_metrics.py), [classifier.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/backend/models/classifier.py) | `18 passed`; `XGBoost` led 5-fold CV (`0.68165` ROC-AUC vs `0.62047` LogisticRegression); retention-call leakage exclusion confirmed (`+0.003` lift not worth post-decision leakage) |
| **Step 3: Tuning, Calibration, Top-K & SHAP** | Optuna XGBoost tuning (`80%` train split), `uncalibrated` vs `sigmoid` vs `isotonic` CV comparison, Top-K targeting lift, global + single-customer `SHAP`, drift `reference_profile`, 3 charts, [train.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/scripts/train.py), [test_train.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/tests/test_train.py) | `21 passed`; `sigmoid` calibration selected (`0.68262` train CV ROC-AUC, `0.18729` Brier); 20% holdout test `0.68167` ROC-AUC; Top-30% `7.67x` ROI; saved `churn_model.joblib` & [training_metadata.json](file:///C:/Users/Vikya/Documents/customer-retention-ml/artifacts/training_metadata.json) |
| **Step 4: Serving, UI, Store & Drift** | SQLite store ([store.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/backend/utils/store.py)), PSI/KS & outcome monitor ([drift.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/backend/monitoring/drift.py)), Cell2Cell FastAPI ([api.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/backend/api.py)), 3-tab Streamlit UI ([app.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/frontend/app.py)), [test_monitoring.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/tests/test_monitoring.py), [test_api.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/tests/test_api.py) | **`24 passed` in 14.19s**; Streamlit compiled/imported cleanly (`cutoff: 0.352238`); live `TestClient` verified `/predict`, `/predict/batch`, `/outcomes`, `/metrics`, and `/monitoring/drift` |

### Step 4 Verification Highlights
- **Pytest suite (all 6 files):** `.venv\Scripts\python.exe -m pytest -v` → **24 passed** in `14.19s` (`test_api.py`: 1, `test_business_metrics.py`: 5, `test_data_loader.py`: 9, `test_monitoring.py`: 2, `test_pipeline.py`: 4, `test_train.py`: 3).
- **Live FastAPI checks against `artifacts/churn_model.joblib`:**
  - `POST /predict` (with `HandsetPrice="Unknown"`, `ServiceArea=None`): HTTP `200`, `churn_probability = 0.30411`, `will_churn = False` (below `0.3522` cutoff), `ltv_inr = ₹8,366.40`, `intervention_cost_inr = ₹183.66`, `expected_roi = 17.22x`, Top-5 SHAP drivers returned.
  - `POST /predict/batch` (`25` real Cell2Cell rows, `top_k=0.30`): HTTP `200`, `targeted_count = 8`, `total_investment_inr = ₹2,630.95`, `expected_gross_saved_inr = ₹21,278.50`, `expected_net_profit_inr = ₹18,647.55`, `expected_roi = 7.09x` (`52.85 ms` latency).
  - `GET /monitoring/drift` (`26` logged predictions): HTTP `200`, `status = "ALERT"` (`MonthsInService` PSI `12.341`, KS `0.9670`, `p = 2.31e-35`; prediction PSI `0.2299` `WARN`). **Why:** the first 25 rows of `cell2celltrain.csv` are sorted by `CustomerID` and represent legacy `53–61` month subscribers (vs dataset average `18.78` months), confirming the drift monitor accurately catches real population shifts.

---

## 2. v1 System Summary

### End-to-End System Flow
```
Raw CSV / API JSON ─▶ Zero-Leakage Cleaning & Domain Features (data_loader.py)
                            │
                            ▼
        In-Pipeline ColumnTransformer (Median + Missing Indicators, Top-20 + Freq ServiceArea, OHE)
                            │
                            ▼
     Optuna-Tuned XGBoost + Sigmoid Calibration (artifacts/churn_model.joblib)
                            │
            ┌───────────────┼───────────────────┐
            ▼               ▼                   ▼
     Top-30% Risk &    Local SHAP          SQLite Store (predictions.db)
     Per-Customer ROI  Top-5 Drivers       + PSI/KS & Outcome Monitor (drift.py)
```

### Model Performance (20% Held-Out Test Set, `n = 10,210`, `28.81%` Churn)
- **Model & Calibration:** Optuna-tuned `XGBoost` (`max_depth=3`, `n_estimators=350`, `lr=0.1189`) + `sigmoid` (Platt) calibration (`include_retention_features=False`, zero leakage).
- **Metrics:** `ROC-AUC = 0.68167` | `PR-AUC = 0.45851` | `Brier Score = 0.18751` | Calibrated mean probability `0.2880` (matches true `0.2882` base rate).
- **Top Global Churn Drivers (SHAP):** `CurrentEquipmentDays`, `MonthsInService`, `PercChangeMinutes`, `MonthlyMinutes`, `UniqueSubs`, `equipment_age_years`, `TotalRecurringCharge`, `drop_block_rate`, `AgeHH1`, `CreditRating_5-Low`.

### Investment vs. Profit ROI (20% Holdout Test)
| Strategy | Customers Targeted | Churners Captured | Campaign Spend | Expected Net Profit | ROI | Lift vs Random |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Top 10% Risk | 1,021 | 19.20% | ₹403,505 | ₹3,729,682 | **9.24x** | **1.92x** |
| Top 20% Risk | 2,042 | 34.16% | ₹818,708 | ₹6,767,327 | **8.27x** | **1.71x** |
| **Top 30% Risk (Default)** | **3,063** (`>= 0.3522`) | **46.94%** | **₹1,205,311** | **₹9,242,542** | **7.67x** | **1.56x** (`+₹3.54M` vs random) |
| Blanket Treat-All (100%) | 10,210 | 100.00% | ₹4,234,391 | ₹19,006,400 | 4.49x | 1.00x |

### Monitoring & Maintenance
- **Prediction & Outcome Logging:** Every single and batch prediction is saved to SQLite (`artifacts/predictions.db`) with payload, calibrated score, LTV, cost, latency, and optional delayed ground-truth fields (`actual_churn`, `offer_sent`, `offer_accepted`).
- **Drift Detection (`drift.py`):** Evaluates incoming batches (`>= 20` samples) against the training `reference_profile` using PSI (`OK <= 0.10 < WARN <= 0.25 < ALERT`), two-sample KS tests for numeric features, TVD/PSI for categoricals (`ServiceArea` Top-20 bucketing), prediction-score shift, and realized vs. expected ROI once outcomes arrive.

---

## 3. Analysis & Key Engineering Decisions (Plain-English Why)

| Decision | Why We Made It |
| :--- | :--- |
| **Preserve `NaN`s in `clean_data()`** | `56.78%` of `HandsetPrice` values are `"Unknown"` and 14 columns have missing rows. Imputing inside `ColumnTransformer` (fit on train folds only) prevents train-test leakage and preserves missingness indicators. |
| **Exclude retention-call columns by default** | `MadeCallToRetentionTeam == "Yes"` churns at `45.04%` vs `28.24%`, reflecting reactive post-decision calls; ablation showed only `+0.00318` AUC lift—not worth risking target leakage. |
| **Use `sigmoid` over `isotonic` calibration** | Both lowered Brier to `~0.187`, but smooth Platt `sigmoid` scaling preserved slightly higher ranking ROC-AUC (`0.68262` vs `0.68255`) and PR-AUC (`0.46370`) without step-function ties. |
| **Recommend Top-30% targeting over unconstrained cutoff** | Small `1–2%` LTV discounts (~₹408 cost vs ~₹8,204 expected save) make break-even ~5% < 28.8% base rate, collapsing unconstrained thresholds to 100% blanket treatment. Top-30% focuses budget on highest-risk subscribers (`1.56x` lift, `7.67x` ROI). |

---

## 4. Open Questions (For After v1)

Now that **v1** is built, tested, and running end-to-end, please confirm these 4 business/product preferences before planning v2:
1. **Telecom Gross Margin (`0.35` vs `0.60–0.70`):** Should `GROSS_MARGIN` remain conservative at `0.35` (net contribution margin) or move to typical wireless gross margin (`0.60–0.70`)?
2. **Proactive vs. Reactive Mode:** Will the model run strictly proactively (weekly batch outreach before customers call), or also inside an inbound retention desk workflow?
3. **Reporting Currency (`INR` vs `USD`):** Cell2Cell revenue is recorded in USD (`USD_TO_INR = 83`). Should production dashboards keep INR, switch to USD, or provide a currency toggle?
4. **Campaign Capacity & True Offer Size:** Confirm your retention team's monthly outreach capacity (e.g., Top 20–30% vs fixed headcount) and real offer cost (`1–2%` LTV + `₹100` contact vs larger bill credits/device subsidies).
