# Customer Retention ML — Dev Cycle Report

> **Project:** Cell2Cell Telecom Churn Prediction & Retention ROI Optimization  
> **Status:** Complete & Verified (`33 / 33` tests passing; clean-CI simulation passed; all 4 notebooks executed; 4-tab Showcase UI & API verified)

---

## 1. Dev Cycle Log

| Stage | What Was Built | Verification & Key Output |
| :--- | :--- | :--- |
| **Core Pipeline & Dual-Mode USD Setup** | Leakage-free `ColumnTransformer`, `ServiceAreaEncoder` + in-fold `TargetEncoder`, USD economics (`50%` margin, `3–5%` offers, `$2/$5` contact, `25%/35%` save rates), Proactive/Reactive modes, Persuadables (`0.30–0.75 +EV`), fast single-fold SHAP, A/B holdouts, SQLite + PSI/KS drift, CI & Docker | `31 passed in 91.75s`; established `BlendedGBDT` baseline (`0.68352` Proactive / `0.68619` Reactive ROC-AUC) |
| **Precision & Stacking Step 1: Multi-GBDT Optuna & Trend Features** | +4 behavioral/trend features in [data_loader.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/backend/core/data_loader.py) (`revenue_vs_minutes_trend` #3 SHAP, `active_sub_ratio`, `overage_to_recurring_ratio`, `equipment_x_tenure_log`); Optuna across XGBoost (20 trials), LightGBM (15 trials), CatBoost (10 trials) optimizing `0.5 * ROC-AUC + 0.5 * PR-AUC` + simplex `learn_blend_weights` in [train.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/scripts/train.py) | `26 passed in 22.84s`; Proactive PR-AUC `0.46142 → 0.46237` (`55.63%` Top-10% Prec); Reactive PR-AUC `0.46447 → 0.46673` (`55.83%` Top-10% Prec) |
| **Precision & Stacking Step 2: Two-Tier `min_roi` Decision Layer & Sync** | `MIN_EXPECTED_ROI = 1.0`, `LOW_COST_CHECKIN_USD = 0.25`, `PAID_OFFER_LOWER_PROB = 0.40` in [config.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/backend/config.py); `classify_outreach_tier` & `min_roi` gating in [business_metrics.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/backend/utils/business_metrics.py); `outreach_tier` + `min_roi` in [api.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/backend/api.py); non-destructive additions to 4-tab Showcase UI ([app.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/frontend/app.py)); all 4 notebooks, [README.md](file:///C:/Users/Vikya/Documents/customer-retention-ml/README.md) & tests synced | **`33 passed in 57.64s`**; clean-CI simulation **`4 passed in 73.11s`**; all 4 notebooks executed (`nbclient` exit 0); `app.py` compiled/imported cleanly; `0` stale currency/version tokens |

---

## 2. Final Strategy & Holdout Benchmark (`n = 10,210`, 20% Stratified Split)

### Model Discrimination & Calibration (`BlendedGBDT` + Platt `sigmoid`)
- **Proactive Outbound (`69 → 150` features, learned weights `0.53 / 0.18 / 0.29`):** ROC-AUC **`0.68354`**, PR-AUC **`0.46237`**, Brier **`0.18709`**, Top-10% Precision **`55.63%`** (`1.86x` ROI).
- **Reactive Save Desk (`73 → 155` features, learned weights `0.41 / 0.23 / 0.36`):** ROC-AUC **`0.68603`**, PR-AUC **`0.46673`**, Brier **`0.18653`**, Top-10% Precision **`55.83%`** (`2.39x` ROI).

### Two-Tier ROI-Gated Outreach vs. Baseline Policies (USD)

| Mode | Strategy | Targeted (`Paid + Check-In`) | Non-Churners Given Paid Offer | Precision | Recall | Spend ($) | Net Profit ($) | ROI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Proactive** | `Persuadables (+EV 0.30–0.75)` | `4,548` | `2,695` | `40.74%` | `62.98%` | `$69,351` | `$80,438` | `1.16x` |
| **Proactive** | **`Paid Tier (0.40–0.75, ROI >= 1.0x)`** | **`2,008`** | **`1,016` (`-1,679` / `-62.3%`)** | **`49.40%` (`+8.66 pp`)** | `33.72%` | **`$30,533`** (`$136,033` saved vs Blanket) | **`$51,164`** | **`1.68x`** |
| **Proactive** | **`Two-Tier Combined (Paid + $0.25 Check-In)`** | **`4,583`** (`2,008` + `2,575`) | **`1,016`** | `40.76%` | **`63.49%`** | **`$31,177`** | **`$64,139`** | **`2.06x`** |
| **Reactive** | `Persuadables (+EV 0.30–0.75)` | `4,506` | `2,663` | `40.90%` | `62.64%` | `$82,252` | `$126,292` | `1.54x` |
| **Reactive** | **`Paid Tier (0.40–0.75, ROI >= 1.0x)`** | **`2,051`** | **`1,046` (`-1,617` / `-60.7%`)** | **`49.00%` (`+8.10 pp`)** | `34.16%` | **`$39,467`** | **`$83,195`** | **`2.11x`** |
| **Reactive** | **`Two-Tier Combined (Paid + $0.25 Check-In)`** | **`4,570`** (`2,051` + `2,519`) | **`1,046`** | `40.94%` | **`63.60%`** | **`$40,097`** | **`$94,862`** | **`2.37x`** |

---

## 3. Analysis & Decisions (Plain-English Why)

1. **How the Two-Tier `min_roi` Hurdle Cut Paid-Offer Waste by >60%:**
   - Because Cell2Cell's empirical separation plateaus near `~0.684–0.686` ROC-AUC, sending paid `3–5%` discounts across the full `0.30–0.75` band still gives discounts to ~2,695 non-churners on the 20% test set.
   - Raising the paid-offer gate to **`0.40–0.75` AND `prob_weighted_roi >= 1.0x`** (`PAID_RETENTION_OFFER`) eliminated **`1,679` non-churner discounts (`-62.3%`)** in Proactive mode and **`1,617` (`-60.7%`)** in Reactive mode, lifting paid-offer precision by **`+8.1 to +8.7` percentage points** (`~49.0–49.4%`) and boosting ROI to **`1.68x` (Proactive) / `2.11x` (Reactive)**.
   - Routing the remaining `0.30–0.40` (and sub-hurdle `0.40–0.75`) accounts to **`LOW_COST_CHECKIN` (`$0.25` automated check-in)** keeps **`~63.5–63.6%` recall** intact while lifting overall campaign ROI to **`2.06x` (Proactive)** and **`2.37x` (Reactive)**.
2. **UI, CI & Production Readiness:**
   - The user's 4-tab Showcase UI in [app.py](file:///C:/Users/Vikya/Documents/customer-retention-ml/frontend/app.py) was preserved cleanly with minimal, non-destructive additions (`warm_shap_explainers`, `outreach_tier`, `min_roi_filter`, `OutreachTier` CSV export).
   - Clean-CI simulation (with gitignored `artifacts/churn_model.joblib` hidden) passed (`4 passed in 73.11s`), confirming GitHub Actions CI can train a smoke bundle on the fly and pass end-to-end.

---

## 4. Open Questions (For Future Iterations)

1. **A/B Calibration of `$0.25` Check-In Save Rate:** Once live `LOW_COST_CHECKIN` campaigns run alongside `PAID_RETENTION_OFFER` and `"CONTROL_NO_OFFER"` holdouts, verify observed lift in `predictions.db`.
2. **Seasonal `min_roi` Adjustment:** Tune `MIN_EXPECTED_ROI` (`1.0` default) based on quarterly retention budget vs. subscriber growth targets.
