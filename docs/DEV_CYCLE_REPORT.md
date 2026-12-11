# Customer Retention ML — Dev Cycle Report

> **Project:** Cell2Cell Telecom Churn Prediction & Retention ROI Optimization  
> **Status:** Complete & Verified (`31 / 31` tests passing across 7 test files; all 4 notebooks executed; CI & Docker configured)

---

## 1. Dev Cycle Log

| Stage | What Was Built | Verification & Key Output |
| :--- | :--- | :--- |
| **Steps 1–4: Core Cell2Cell Pipeline** | Leakage-free `ColumnTransformer` + `ServiceAreaEncoder`, 5-fold CV benchmark, Optuna XGBoost + `sigmoid` calibration, SHAP, SQLite store, PSI/KS drift monitor, FastAPI & 3-tab Streamlit UI | `24 passed`; established `0.6817` ROC-AUC baseline & live drift alerting |
| **Steps A–B: USD Dual-Mode & Persuadables** | USD economics (`50%` margin, `3–5%` offers, `$2/$5` contact, `25%/35%` save rates), dual **Proactive / Reactive** training, **Persuadables (`0.30–0.75 +EV`)** targeting, 4 notebooks, README, unified serving/UI | `25 passed in 16.38s`; Proactive `0.6784` AUC (`1.14x` Persuadables ROI), Reactive `0.6838` AUC (`1.58x` Persuadables ROI) |
| **Improvement Step 1: Feature & Ensemble Lift** | +5 behavioral/billing shock features in [data_loader.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/backend/core/data_loader.py), in-fold `ServiceAreaTargetEncoder` + `BlendedGBDTClassifier` (`XGBoost + LightGBM + CatBoost`) + `_EXPLAINER_CACHE` / `warm_shap_explainers` in [classifier.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/backend/models/classifier.py), updated [train.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/scripts/train.py) | `24 passed in 31.16s` (core 4 files); Proactive holdout ROC-AUC **`0.67840 → 0.68352` (`+0.00512`)**, Persuadables Profit **`+$1,806`**; warm SHAP `11.5s → 818 ms` |
| **Improvement Step 2: Fast SHAP, A/B Holdout, Ops & Docs** | Fast single-fold SHAP (`fast_single_fold=True`, startup warming), deterministic SHA-256 `assign_treatment_group` (`TREATMENT` / `CONTROL_NO_OFFER`), `max_targets` profit ranking, SQLite `ALTER TABLE` migration, `ab_causal_uplift` in [drift.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/backend/monitoring/drift.py), `ALLOWED_ORIGINS` + optional `X-API-Key` in [api.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/backend/api.py), [retrain_if_drifted.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/scripts/retrain_if_drifted.py), [ci.yml](file:///C:/Users/Vikya/Documents/customer-retention-ml/.github/workflows/ci.yml), [Dockerfile](file:///C:/Users/Vikya/Documents/customer-retention-ml/Dockerfile), [docker-compose.yml](file:///C:/Users/Vikya/Documents/customer-retention-ml/docker-compose.yml), synced 4 notebooks & [README.md](file:///C:/Users/Vikya/Documents/customer-retention-ml/README.md) | **`31 passed in 91.75s`** across all 7 test files; warm SHAP **`298.20 ms`** (`~32x` faster vs `9,701.60 ms` uncached full ensemble); all 4 notebooks executed (`nbclient` exit 0); `0` stale tokens |

---

## 2. Final Holdout Benchmark (`n = 10,210`, 20% Stratified Split)

### Before vs. After Feature & Ensemble Improvement

| Mode | Metric | Previous (`XGBoost` Only) | Final (`BlendedGBDT` + New Features) | Change |
| :--- | :--- | :---: | :---: | :---: |
| **Proactive Outbound** | ROC-AUC | `0.67840` | **`0.68352`** | **`+0.00512`** |
| **Proactive Outbound** | PR-AUC | `0.45526` | **`0.46142`** | **`+0.00616`** |
| **Proactive Outbound** | Brier Score | `0.18809` | **`0.18712`** | **`-0.00097`** |
| **Proactive Outbound** | Top-30% Net Profit / ROI | `$62,812` / `1.318x` | **`$63,991` / `1.383x`** | **`+$1,179`** (`+0.065x`) |
| **Proactive Outbound** | Persuadables Net Profit / ROI | `$79,174` / `1.137x` | **`$80,980` / `1.167x`** | **`+$1,806`** (`+0.030x`) |
| **Reactive Save Desk** | ROC-AUC | `0.68377` | **`0.68619`** | **`+0.00242`** |
| **Reactive Save Desk** | PR-AUC | `0.46420` | **`0.46447`** | `+0.00027` |
| **Reactive Save Desk** | Brier Score | `0.18696` | **`0.18660`** | **`-0.00036`** |
| **Reactive Save Desk** | Top-30% Net Profit | `$101,482` | **`$101,838`** | **`+$356`** |

### Step 2 Verification Summary
- **Tests:** `.venv\Scripts\python.exe -m pytest -v` → **31 passed, 0 failed in 91.75s** across `test_api.py`, `test_business_metrics.py`, `test_data_loader.py`, `test_monitoring.py`, `test_pipeline.py`, `test_retrain_gate.py`, and `test_train.py`.
- **Single-Row SHAP Latency (`fast_single_fold=True`):** Startup warming (`warm_shap_explainers(bundle, max_folds=1)`) + fold-0 `XGBoost + LightGBM + CatBoost` reduced warm inference explanation latency to **`298.20 ms`** (vs. `9,701.60 ms` uncached full-ensemble cold start — **~32x faster**).
- **Retrain Gate, App, CI/Docker & Notebooks:** `scripts/retrain_if_drifted.py --help` and `--dry-run` exited 0 (`SKIPPED` when drift is `INSUFFICIENT_DATA`), `frontend/app.py` compiled and imported cleanly, `.github/workflows/ci.yml` and `docker-compose.yml` parsed cleanly with `yaml.safe_load`, and all 4 notebooks in `notebooks/` executed cleanly top-to-bottom via `nbclient` (exit 0).

---

## 3. Analysis & Decisions (Plain-English Why)

1. **Ensemble + Target Encoding + Domain Ratios:** Blending `XGBoost`, `LightGBM`, and `CatBoost` (`BlendedGBDTClassifier`) with leak-free in-fold `ServiceAreaTargetEncoder` and behavioral ratios (notably `equipment_to_tenure_ratio`, ranked #6 in Global Proactive SHAP) improved both discrimination (`+0.0051` AUC) and Persuadables profit (`+$1,806` on 20% test).
2. **Fast Single-Fold Cached SHAP:** Explaining fold-0's 3 GBDTs (`max_folds=1`) warmed at API/UI startup preserves consistent local driver attribution while avoiding `15`-explainer overhead on every `/predict` request.
3. **Deterministic A/B Holdouts & Capacity-Constrained Ranking:** Hashing `customer_id` via SHA-256 guarantees stable `"TREATMENT"` vs. `"CONTROL_NO_OFFER"` splits (`$0` spend on controls) so `compute_drift_report()` can measure real `ab_causal_uplift` (`treated_retention_rate - control_retention_rate` + `incremental_saves`) once outcomes arrive. When `max_targets` is set, sorting `+EV` Persuadables by `expected_net_profit_usd` descending maximizes dollar return per outreach slot.
4. **Production Ops & Safe Promotion:** Configurable `ALLOWED_ORIGINS` and optional `RETENTION_API_KEY` harden the API without slowing local dev, while `scripts/retrain_if_drifted.py` prevents bad challenger models from replacing production unless ROC-AUC (`-0.002`), Brier (`+0.002`), and Top-30% ROI (`98%`) non-regression gates all pass.

---

## 4. Open Questions (For Future Iterations)

1. **Post-Launch Causal Save Rate Validation:** Once live A/B `"CONTROL_NO_OFFER"` outcomes accumulate in `predictions.db`, compare observed `ab_causal_uplift` against the `25%` proactive / `35%` reactive assumptions.
2. **Automated Retrain Schedule:** Confirm whether `scripts/retrain_if_drifted.py` should run on a weekly cron schedule or trigger strictly on `ALERT` drift events.
