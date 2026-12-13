"""Leakage-free preprocessing, model training, probability calibration, and 5-fold CV benchmarking."""

from __future__ import annotations

import time
import warnings
import weakref
from typing import Any, Callable

import numpy as np
import pandas as pd
import shap
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier  # noqa: F401 - preloads OpenMP runtime DLLs on Windows
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier

try:
    from backend.config import (
        CONTACT_COST_USD,
        DRIFT_N_BINS,
        ID_TARGET_AND_DERIVED_COLUMNS,
        OFFER_SUCCESS_RATE,
        RANDOM_STATE,
        RETENTION_LEAKAGE_COLUMNS,
        SERVICE_AREA_TOP_N,
        TARGET_ENCODER_CV_SPLITS,
    )
    from backend.utils.business_metrics import optimize_threshold
except ImportError:  # When backend/ is directly on sys.path
    from config import (
        CONTACT_COST_USD,
        DRIFT_N_BINS,
        ID_TARGET_AND_DERIVED_COLUMNS,
        OFFER_SUCCESS_RATE,
        RANDOM_STATE,
        RETENTION_LEAKAGE_COLUMNS,
        SERVICE_AREA_TOP_N,
        TARGET_ENCODER_CV_SPLITS,
    )
    from utils.business_metrics import optimize_threshold

CATEGORICAL_DTYPES = ["object", "string", "str", "category"]
_EXPLAINER_CACHE: dict[tuple[int, str], Any] = {}


class ServiceAreaEncoder(BaseEstimator, TransformerMixin):
    """Leak-free encoder for high-cardinality ServiceArea: frequency, missing flag, and top-N OHE."""

    def __init__(self, top_n: int = SERVICE_AREA_TOP_N) -> None:
        self.top_n = top_n

    @staticmethod
    def _extract_series(X: Any) -> pd.Series:
        if isinstance(X, pd.DataFrame):
            if X.shape[1] != 1:
                raise ValueError(f"ServiceAreaEncoder expects 1 column, got {X.shape[1]}.")
            return X.iloc[:, 0]
        arr = np.asarray(X)
        if arr.ndim == 2:
            if arr.shape[1] != 1:
                raise ValueError(f"ServiceAreaEncoder expects 1 column, got {arr.shape[1]}.")
            arr = arr[:, 0]
        return pd.Series(arr)

    def _bucket_labels(self, series: pd.Series) -> pd.Series:
        is_na = series.isna()
        cleaned = series.fillna("").astype(str).str.strip()
        is_empty = cleaned == ""
        missing_mask = is_na | is_empty
        bucketed = np.where(
            missing_mask,
            "Missing",
            np.where(cleaned.isin(self.top_areas_set_), cleaned, "Other"),
        )
        return pd.Series(bucketed, index=series.index, dtype="object")

    def fit(self, X: Any, y: Any = None) -> "ServiceAreaEncoder":
        series = self._extract_series(X)
        is_na = series.isna()
        cleaned = series.fillna("").astype(str).str.strip()
        non_empty = cleaned[~is_na & (cleaned != "")]

        counts = non_empty.value_counts()
        self.top_areas_ = counts.head(self.top_n).index.tolist()
        self.top_areas_set_ = set(self.top_areas_)
        denom = float(max(len(series), 1))
        self.freq_map_ = (counts / denom).to_dict()

        bucketed_df = self._bucket_labels(series).to_frame(name="ServiceArea_bucket")
        self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.ohe_.fit(bucketed_df)
        self.n_features_in_ = 1
        return self

    def transform(self, X: Any) -> np.ndarray:
        series = self._extract_series(X)
        is_na = series.isna()
        cleaned = series.fillna("").astype(str).str.strip()
        missing_mask = is_na | (cleaned == "")

        is_missing_col = missing_mask.to_numpy(dtype=float).reshape(-1, 1)
        freq_vals = cleaned.map(self.freq_map_).fillna(0.0).to_numpy(dtype=float)
        freq_col = np.where(missing_mask.to_numpy(), 0.0, freq_vals).reshape(-1, 1)

        bucketed_df = self._bucket_labels(series).to_frame(name="ServiceArea_bucket")
        ohe_matrix = self.ohe_.transform(bucketed_df)
        return np.hstack([freq_col, is_missing_col, ohe_matrix])

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        ohe_names = self.ohe_.get_feature_names_out(["ServiceArea_bucket"])
        return np.asarray(["ServiceArea_freq", "ServiceArea_missing", *ohe_names], dtype=object)


class ServiceAreaTargetEncoder(BaseEstimator, TransformerMixin):
    """Leakage-free in-fold OOF TargetEncoder for ServiceArea handling NaNs and unseen areas."""

    def __init__(self, cv_splits: int = TARGET_ENCODER_CV_SPLITS, random_state: int = RANDOM_STATE) -> None:
        self.cv_splits = cv_splits
        self.random_state = random_state

    @staticmethod
    def _normalize_2d(X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=object)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        s = pd.Series(arr[:, 0], dtype="object").fillna("Missing").astype(str).str.strip()
        s = s.replace("", "Missing")
        return s.to_numpy(dtype=object).reshape(-1, 1)

    def _build_encoder(self, y_arr: np.ndarray) -> TargetEncoder:
        _, counts = np.unique(y_arr, return_counts=True)
        min_class = int(counts.min()) if len(counts) > 0 else 2
        n_splits = max(2, min(int(self.cv_splits), min_class))
        cv_gen = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        return TargetEncoder(categories="auto", target_type="binary", smooth="auto", cv=cv_gen)

    def fit(self, X: Any, y: Any = None) -> "ServiceAreaTargetEncoder":
        if y is None:
            raise ValueError("ServiceAreaTargetEncoder requires target 'y' during fit.")
        y_arr = np.asarray(y, dtype=int)
        X_clean = self._normalize_2d(X)
        self.encoder_ = self._build_encoder(y_arr)
        self.encoder_.fit(X_clean, y_arr)
        self.n_features_in_ = 1
        return self

    def fit_transform(self, X: Any, y: Any = None) -> np.ndarray:
        if y is None:
            raise ValueError("ServiceAreaTargetEncoder requires target 'y' during fit_transform.")
        y_arr = np.asarray(y, dtype=int)
        X_clean = self._normalize_2d(X)
        self.encoder_ = self._build_encoder(y_arr)
        self.n_features_in_ = 1
        return self.encoder_.fit_transform(X_clean, y_arr)

    def transform(self, X: Any) -> np.ndarray:
        X_clean = self._normalize_2d(X)
        return self.encoder_.transform(X_clean)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray(["ServiceArea_target_enc"], dtype=object)


class BlendedGBDTClassifier(ClassifierMixin, BaseEstimator):
    """Sklearn-compatible soft-voting blend of XGBoost, LightGBM, and CatBoost."""

    def __init__(
        self,
        xgb_params: dict[str, Any] | None = None,
        lgb_params: dict[str, Any] | None = None,
        cat_params: dict[str, Any] | None = None,
        weights: tuple[float, float, float] | list[float] = (1.0, 1.0, 1.0),
        scale_pos_weight: float | None = None,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.xgb_params = xgb_params
        self.lgb_params = lgb_params
        self.cat_params = cat_params
        self.weights = weights
        self.scale_pos_weight = scale_pos_weight
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "BlendedGBDTClassifier":
        y_arr = np.asarray(y, dtype=int)
        spw = (
            float((y_arr == 0).sum()) / float(max((y_arr == 1).sum(), 1))
            if self.scale_pos_weight is None
            else float(self.scale_pos_weight)
        )

        default_xgb = {
            "n_estimators": 350,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "min_child_weight": 5,
            "reg_alpha": 0.5,
            "reg_lambda": 2.0,
        }
        default_lgb = {
            "n_estimators": 400,
            "learning_rate": 0.04,
            "num_leaves": 31,
            "min_child_samples": 40,
            "subsample": 0.85,
            "subsample_freq": 1,
            "colsample_bytree": 0.85,
            "reg_alpha": 0.5,
            "reg_lambda": 2.0,
        }
        default_cat = {
            "iterations": 450,
            "learning_rate": 0.05,
            "depth": 6,
            "l2_leaf_reg": 5.0,
        }

        xgb_cfg = {**default_xgb, **(self.xgb_params or {})}
        lgb_cfg = {**default_lgb, **(self.lgb_params or {})}
        cat_cfg = {**default_cat, **(self.cat_params or {})}

        self.xgb_ = XGBClassifier(
            **xgb_cfg,
            scale_pos_weight=spw,
            eval_metric="logloss",
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.lgb_ = LGBMClassifier(
            **lgb_cfg,
            scale_pos_weight=spw,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1,
        )
        self.cat_ = CatBoostClassifier(
            **cat_cfg,
            scale_pos_weight=spw,
            random_seed=self.random_state,
            thread_count=-1,
            verbose=0,
        )

        self.xgb_.fit(X, y_arr)
        self.lgb_.fit(X, y_arr)
        self.cat_.fit(X, y_arr)

        self.estimators_ = [self.xgb_, self.lgb_, self.cat_]
        w_arr = np.asarray(self.weights, dtype=float)
        if w_arr.shape != (3,) or np.any(w_arr < 0) or np.sum(w_arr) <= 0:
            raise ValueError(f"weights must be 3 non-negative numbers with positive sum, got {self.weights}.")
        self.weights_ = w_arr / np.sum(w_arr)
        self.classes_ = np.unique(y_arr)
        self.n_features_in_ = int(np.asarray(X).shape[1])

        norm_imps = []
        for est in self.estimators_:
            imp = np.asarray(est.feature_importances_, dtype=float)
            total = float(imp.sum())
            norm_imps.append(imp / total if total > 0 else imp)
        self.feature_importances_ = np.average(norm_imps, axis=0, weights=self.weights_)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        probs = [est.predict_proba(X) for est in self.estimators_]
        blended = np.zeros_like(probs[0], dtype=float)
        for p, w in zip(probs, self.weights_):
            blended += float(w) * p
        return blended

    def predict(self, X: Any) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


def prepare_feature_matrix(
    df: pd.DataFrame,
    include_retention_features: bool = False,
) -> pd.DataFrame:
    """Drop ID/target/derived columns (and leakage columns unless enabled) and normalize dtypes."""
    drop_cols = list(ID_TARGET_AND_DERIVED_COLUMNS)
    if not include_retention_features:
        drop_cols.extend(RETENTION_LEAKAGE_COLUMNS)

    X = df.drop(columns=drop_cols, errors="ignore").copy()

    cat_cols = X.select_dtypes(include=CATEGORICAL_DTYPES).columns.tolist()
    cat_set = set(cat_cols)

    for col in X.columns:
        if col in cat_set:
            # Convert nullable string/category dtypes to object with np.nan for SimpleImputer
            s = X[col].astype("object")
            X[col] = s.where(pd.notna(s), np.nan)
        else:
            # Convert pandas nullable numeric/boolean extension dtypes (e.g., Int64, boolean) to float64
            X[col] = pd.to_numeric(X[col], errors="coerce").astype("float64")

    return X


def build_preprocessor(
    X_sample: pd.DataFrame,
    service_area_top_n: int = SERVICE_AREA_TOP_N,
    scale_numeric: bool = True,
    target_encoder_cv: int = TARGET_ENCODER_CV_SPLITS,
    random_state: int = RANDOM_STATE,
) -> ColumnTransformer:
    """Build leakage-free ColumnTransformer with numeric imputer, ServiceArea freq+OHE+TargetEncoder, and OHE."""
    has_service_area = "ServiceArea" in X_sample.columns
    numeric_cols = X_sample.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [
        col
        for col in X_sample.select_dtypes(include=CATEGORICAL_DTYPES).columns.tolist()
        if col != "ServiceArea"
    ]

    transformers: list[tuple[str, Any, list[str]]] = []

    if numeric_cols:
        num_steps: list[tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ]
        if scale_numeric:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), numeric_cols))

    if has_service_area:
        transformers.append(
            ("service_area", ServiceAreaEncoder(top_n=service_area_top_n), ["ServiceArea"])
        )
        transformers.append(
            (
                "service_area_te",
                ServiceAreaTargetEncoder(cv_splits=target_encoder_cv, random_state=random_state),
                ["ServiceArea"],
            )
        )

    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _model_specs(scale_pos_weight: float, random_state: int) -> dict[str, tuple[bool, Callable[[], Any]]]:
    """Return model configurations keyed by model name: (scale_numeric, estimator_factory)."""
    return {
        "LogisticRegression": (
            True,
            lambda: LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=random_state,
            ),
        ),
        "LightGBM": (
            False,
            lambda: LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                random_state=random_state,
                n_jobs=-1,
                verbose=-1,
            ),
        ),
        "CatBoost": (
            False,
            lambda: CatBoostClassifier(
                iterations=300,
                learning_rate=0.05,
                depth=6,
                scale_pos_weight=scale_pos_weight,
                random_seed=random_state,
                thread_count=-1,
                verbose=0,
            ),
        ),
        "XGBoost": (
            False,
            lambda: XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        "BlendedGBDT": (
            False,
            lambda: BlendedGBDTClassifier(
                scale_pos_weight=scale_pos_weight,
                random_state=random_state,
            ),
        ),
    }


def _evaluate_probabilities(
    model_name: str,
    calibration_state: str,
    y_true: np.ndarray,
    probs: np.ndarray,
    ltv: np.ndarray,
    segments: pd.Series | None,
    fit_time_s: float,
    contact_cost: float,
    success_rate: float,
) -> dict[str, Any]:
    """Compute statistical, calibration, and business ROI metrics from OOF probabilities."""
    preds_050 = (probs >= 0.50).astype(int)
    opt = optimize_threshold(
        y_true=y_true,
        y_pred_proba=probs,
        ltv_usd=ltv,
        segments=segments,
        contact_cost=contact_cost,
        success_rate=success_rate,
    )
    opt_thresh = float(opt["optimal_threshold"])
    preds_opt = (probs >= opt_thresh).astype(int)
    impact_opt = opt["impact_at_optimal"]

    return {
        "model": model_name,
        "calibration": calibration_state,
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "brier_score": float(brier_score_loss(y_true, probs)),
        "recall_050": float(recall_score(y_true, preds_050, zero_division=0)),
        "precision_050": float(precision_score(y_true, preds_050, zero_division=0)),
        "f1_050": float(f1_score(y_true, preds_050, zero_division=0)),
        "optimal_threshold": opt_thresh,
        "recall_opt": float(recall_score(y_true, preds_opt, zero_division=0)),
        "precision_opt": float(precision_score(y_true, preds_opt, zero_division=0)),
        "f1_opt": float(f1_score(y_true, preds_opt, zero_division=0)),
        "expected_net_profit_usd": float(impact_opt["expected_net_profit_usd"]),
        "roi": float(impact_opt["roi"]),
        "total_investment_usd": float(impact_opt["total_investment_usd"]),
        "gross_saved_usd": float(impact_opt["gross_saved_value_usd"]),
        "fit_time_s": float(fit_time_s),
    }


def benchmark_models(
    df: pd.DataFrame,
    include_retention_features: bool = False,
    n_splits: int = 5,
    model_names: list[str] | None = None,
    calibration_cv: int = 3,
    service_area_top_n: int = SERVICE_AREA_TOP_N,
    contact_cost: float = CONTACT_COST_USD,
    success_rate: float = OFFER_SUCCESS_RATE,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run stratified k-fold CV benchmarking with uncalibrated and isotonic-calibrated OOF predictions."""
    if "Churn" not in df.columns or "LTV" not in df.columns:
        raise ValueError("DataFrame must include 'Churn' and 'LTV' columns (run clean_data & engineer_features first).")

    y = df["Churn"].to_numpy(dtype=int)
    ltv = df["LTV"].to_numpy(dtype=float)
    segments = df["customer_segment"] if "customer_segment" in df.columns else None
    X = prepare_feature_matrix(df, include_retention_features=include_retention_features)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    selected_models = model_names or ["LogisticRegression", "LightGBM", "CatBoost", "XGBoost"]

    records: list[dict[str, Any]] = []
    oof_predictions: dict[str, dict[str, np.ndarray]] = {}

    for model_name in selected_models:
        oof_uncal = np.zeros(len(df), dtype=float)
        oof_cal = np.zeros(len(df), dtype=float)
        uncal_fit_time = 0.0
        cal_fit_time = 0.0

        for train_idx, val_idx in skf.split(X, y):
            X_tr, y_tr = X.iloc[train_idx], y[train_idx]
            X_val = X.iloc[val_idx]

            neg_count = float((y_tr == 0).sum())
            pos_count = float(max((y_tr == 1).sum(), 1))
            spw = neg_count / pos_count

            specs = _model_specs(scale_pos_weight=spw, random_state=random_state)
            if model_name not in specs:
                raise ValueError(f"Unknown model '{model_name}'. Available: {list(specs.keys())}")

            scale_numeric, estimator_factory = specs[model_name]
            base_pipe = Pipeline(
                [
                    (
                        "preprocessor",
                        build_preprocessor(
                            X_tr,
                            service_area_top_n=service_area_top_n,
                            scale_numeric=scale_numeric,
                        ),
                    ),
                    ("model", estimator_factory()),
                ]
            )

            t0 = time.perf_counter()
            uncal_pipe = clone(base_pipe)
            uncal_pipe.fit(X_tr, y_tr)
            uncal_fit_time += time.perf_counter() - t0
            oof_uncal[val_idx] = uncal_pipe.predict_proba(X_val)[:, 1]

            t1 = time.perf_counter()
            cal_clf = CalibratedClassifierCV(
                estimator=clone(base_pipe),
                method="isotonic",
                cv=calibration_cv,
            )
            cal_clf.fit(X_tr, y_tr)
            cal_fit_time += time.perf_counter() - t1
            oof_cal[val_idx] = cal_clf.predict_proba(X_val)[:, 1]

        oof_predictions[model_name] = {
            "uncalibrated": oof_uncal,
            "calibrated": oof_cal,
        }

        records.append(
            _evaluate_probabilities(
                model_name=model_name,
                calibration_state="uncalibrated",
                y_true=y,
                probs=oof_uncal,
                ltv=ltv,
                segments=segments,
                fit_time_s=uncal_fit_time,
                contact_cost=contact_cost,
                success_rate=success_rate,
            )
        )
        records.append(
            _evaluate_probabilities(
                model_name=model_name,
                calibration_state="isotonic",
                y_true=y,
                probs=oof_cal,
                ltv=ltv,
                segments=segments,
                fit_time_s=cal_fit_time,
                contact_cost=contact_cost,
                success_rate=success_rate,
            )
        )

    summary_df = pd.DataFrame(records).sort_values(
        by=["expected_net_profit_usd", "roc_auc"],
        ascending=[False, False],
    ).reset_index(drop=True)

    return {
        "summary": summary_df,
        "oof_predictions": oof_predictions,
        "include_retention_features": include_retention_features,
        "n_splits": n_splits,
        "n_features_raw": int(X.shape[1]),
    }


def _extract_weighted_estimators(
    fitted_model: Any,
    max_folds: int | None = None,
) -> list[tuple[Any, float]]:
    """Unwrap Pipeline, CalibratedClassifierCV, and BlendedGBDTClassifier into (tree_est, weight) pairs."""
    if isinstance(fitted_model, CalibratedClassifierCV):
        cal_classifiers = list(fitted_model.calibrated_classifiers_)
        if max_folds is not None:
            cal_classifiers = cal_classifiers[: max(1, int(max_folds))]
        n_folds = max(len(cal_classifiers), 1)
        fold_weight = 1.0 / float(n_folds)
        pairs: list[tuple[Any, float]] = []
        for cc in cal_classifiers:
            est = cc.estimator
            if isinstance(est, Pipeline) and "model" in est.named_steps:
                est = est.named_steps["model"]
            if isinstance(est, BlendedGBDTClassifier):
                for sub_est, sub_w in zip(est.estimators_, est.weights_):
                    pairs.append((sub_est, fold_weight * float(sub_w)))
            else:
                pairs.append((est, fold_weight))
        return pairs

    est = fitted_model.named_steps["model"] if isinstance(fitted_model, Pipeline) and "model" in fitted_model.named_steps else fitted_model
    if isinstance(est, BlendedGBDTClassifier):
        return [(sub_est, float(sub_w)) for sub_est, sub_w in zip(est.estimators_, est.weights_)]
    return [(est, 1.0)]


def _extract_base_estimators(fitted_model: Any) -> list[Any]:
    """Unwrap fitted model into flat list of underlying estimators."""
    return [est for est, _ in _extract_weighted_estimators(fitted_model)]


def _explainer_cache_key(est: Any) -> tuple[int, str]:
    return (id(est), type(est).__name__)


def _get_tree_explainer(est: Any) -> Any:
    """Return a cached shap.TreeExplainer for the fitted tree estimator."""
    key = _explainer_cache_key(est)
    cached = _EXPLAINER_CACHE.get(key)
    if cached is not None:
        return cached
    explainer = shap.TreeExplainer(est)
    _EXPLAINER_CACHE[key] = explainer
    weakref.finalize(est, _EXPLAINER_CACHE.pop, key, None)
    return explainer


def warm_shap_explainers(bundle_or_model: Any, max_folds: int | None = 1) -> int:
    """Pre-warm cached TreeExplainer objects for a bundle, mode sub-bundle, or fitted model."""
    models_to_warm: list[Any] = []
    if isinstance(bundle_or_model, dict):
        if isinstance(bundle_or_model.get("modes"), dict):
            for mode_sub in bundle_or_model["modes"].values():
                if "model" in mode_sub:
                    models_to_warm.append(mode_sub["model"])
        elif "model" in bundle_or_model:
            models_to_warm.append(bundle_or_model["model"])
    else:
        models_to_warm.append(bundle_or_model)

    count = 0
    for model in models_to_warm:
        for est, _ in _extract_weighted_estimators(model, max_folds=max_folds):
            _get_tree_explainer(est)
            count += 1
    return count


def _normalize_shap_array(shap_values: Any) -> np.ndarray:
    """Normalize SHAP output across versions into 2D (n_samples, n_features) for class 1."""
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[-1], dtype=float)
    else:
        arr = np.asarray(shap_values, dtype=float)
    if arr.ndim == 3:
        arr = arr[:, :, -1]
    return arr


def _compute_shap_matrix(
    fitted_model: Any,
    X_proc: np.ndarray,
    max_folds: int | None = None,
) -> np.ndarray:
    """Compute weighted TreeExplainer SHAP matrix using cached explainers."""
    weighted_ests = _extract_weighted_estimators(fitted_model, max_folds=max_folds)
    shap_sum: np.ndarray | None = None
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="LightGBM binary classifier with TreeExplainer shap values output has changed*",
            category=UserWarning,
        )
        for est, weight in weighted_ests:
            if float(weight) <= 0.0:
                continue
            explainer = _get_tree_explainer(est)
            sv = _normalize_shap_array(explainer.shap_values(X_proc))
            contrib = sv * float(weight)
            shap_sum = contrib if shap_sum is None else (shap_sum + contrib)
    return shap_sum


def compute_shap_summary(
    fitted_model: Any,
    preprocessor: ColumnTransformer,
    X_sample: pd.DataFrame,
    top_n: int = 10,
    max_rows: int = 2000,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Compute global mean |SHAP| feature importance summary across transformed features."""
    X_in = prepare_feature_matrix(X_sample, include_retention_features=True)
    if hasattr(preprocessor, "feature_names_in_"):
        expected_cols = list(preprocessor.feature_names_in_)
        X_in = X_in.reindex(columns=expected_cols)

    if len(X_in) > max_rows:
        X_in = X_in.sample(n=max_rows, random_state=random_state)

    X_proc = preprocessor.transform(X_in)
    feature_names = preprocessor.get_feature_names_out()
    shap_mat = _compute_shap_matrix(fitted_model, X_proc)

    summary = (
        pd.DataFrame(
            {
                "feature": [str(name) for name in feature_names],
                "mean_abs_shap": np.abs(shap_mat).mean(axis=0),
                "mean_shap": shap_mat.mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return summary


def explain_single_prediction(
    bundle_or_parts: dict[str, Any] | tuple[Any, ColumnTransformer],
    X_row_df: pd.DataFrame,
    top_n: int = 5,
    fast_single_fold: bool = True,
) -> list[dict[str, Any]]:
    """Return top-N local SHAP drivers for a single customer row."""
    if isinstance(bundle_or_parts, dict):
        fitted_model = bundle_or_parts["model"]
        preprocessor = bundle_or_parts["preprocessor"]
        include_ret = bool(bundle_or_parts.get("include_retention_features", False))
        feature_columns = bundle_or_parts.get("feature_columns")
    else:
        fitted_model, preprocessor = bundle_or_parts
        include_ret = True
        feature_columns = list(getattr(preprocessor, "feature_names_in_", [])) or None

    row_df = X_row_df.iloc[[0]].copy() if len(X_row_df) > 1 else X_row_df.copy()
    X_in = prepare_feature_matrix(row_df, include_retention_features=include_ret)
    if feature_columns:
        X_in = X_in.reindex(columns=list(feature_columns))

    X_proc = preprocessor.transform(X_in)
    feature_names = preprocessor.get_feature_names_out()
    shap_row = _compute_shap_matrix(
        fitted_model,
        X_proc,
        max_folds=1 if fast_single_fold else None,
    )[0]

    contributions = [
        {
            "feature": str(feature_names[idx]),
            "value": float(X_proc[0, idx]),
            "shap_value": float(shap_row[idx]),
            "direction": "increases_churn" if shap_row[idx] > 0 else "decreases_churn",
        }
        for idx in range(len(feature_names))
    ]
    contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
    return contributions[:top_n]


def _quantile_histogram(values: np.ndarray, n_bins: int) -> tuple[list[float], list[float]]:
    """Compute deduplicated quantile bin edges and reference proportions."""
    if len(values) == 0:
        return [0.0, 0.0], [1.0]
    raw_edges = np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(raw_edges)
    if len(edges) < 2:
        val = float(edges[0])
        return [val, val], [1.0]
    counts, _ = np.histogram(values, bins=edges)
    total = float(counts.sum())
    proportions = (counts / total).tolist() if total > 0 else [0.0] * (len(edges) - 1)
    return [float(e) for e in edges], [float(p) for p in proportions]


def build_reference_profile(
    X_train_raw: pd.DataFrame,
    train_probs: np.ndarray,
    n_bins: int = DRIFT_N_BINS,
    service_area_top_n: int = SERVICE_AREA_TOP_N,
) -> dict[str, Any]:
    """Build training reference baseline for numeric, categorical, ServiceArea, and probability drift."""
    X_norm = prepare_feature_matrix(X_train_raw, include_retention_features=True)
    n_rows = max(len(X_norm), 1)

    numeric_cols = X_norm.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_norm.select_dtypes(include=CATEGORICAL_DTYPES).columns.tolist()

    numeric_profile: dict[str, dict[str, Any]] = {}
    for col in numeric_cols:
        series = X_norm[col]
        valid = series.dropna().to_numpy(dtype=float)
        missing_rate = float(series.isna().sum() / n_rows)
        if len(valid) == 0:
            numeric_profile[col] = {
                "mean": 0.0,
                "std": 0.0,
                "median": 0.0,
                "p05": 0.0,
                "p95": 0.0,
                "missing_rate": missing_rate,
                "bin_edges": [0.0, 0.0],
                "bin_proportions": [1.0],
            }
            continue
        edges, proportions = _quantile_histogram(valid, n_bins=n_bins)
        numeric_profile[col] = {
            "mean": float(np.mean(valid)),
            "std": float(np.std(valid)),
            "median": float(np.median(valid)),
            "p05": float(np.quantile(valid, 0.05)),
            "p95": float(np.quantile(valid, 0.95)),
            "missing_rate": missing_rate,
            "bin_edges": edges,
            "bin_proportions": proportions,
        }

    categorical_profile: dict[str, dict[str, Any]] = {}
    for col in cat_cols:
        series = X_norm[col]
        missing_rate = float(series.isna().sum() / n_rows)
        cleaned = series.fillna("Missing").astype(str).str.strip().replace("", "Missing")
        if col == "ServiceArea":
            non_missing = cleaned[cleaned != "Missing"]
            top_areas = non_missing.value_counts().head(service_area_top_n).index.tolist()
            top_set = set(top_areas)
            bucketed = np.where(
                cleaned == "Missing",
                "Missing",
                np.where(cleaned.isin(top_set), cleaned, "Other"),
            )
            props = pd.Series(bucketed).value_counts(normalize=True).to_dict()
            categorical_profile[col] = {
                "top_areas": top_areas,
                "proportions": {str(k): float(v) for k, v in props.items()},
                "missing_rate": missing_rate,
            }
        else:
            props = cleaned.value_counts(normalize=True).to_dict()
            categorical_profile[col] = {
                "proportions": {str(k): float(v) for k, v in props.items()},
                "missing_rate": missing_rate,
            }

    probs_arr = np.asarray(train_probs, dtype=float)
    prob_edges, prob_props = _quantile_histogram(probs_arr, n_bins=n_bins)

    return {
        "n_rows": int(len(X_norm)),
        "n_bins": int(n_bins),
        "numeric": numeric_profile,
        "categorical": categorical_profile,
        "train_probs": {
            "mean": float(np.mean(probs_arr)),
            "std": float(np.std(probs_arr)),
            "median": float(np.median(probs_arr)),
            "p05": float(np.quantile(probs_arr, 0.05)),
            "p95": float(np.quantile(probs_arr, 0.95)),
            "bin_edges": prob_edges,
            "bin_proportions": prob_props,
        },
    }


def get_feature_importance(model: Any, feature_names: list[str] | np.ndarray, top_n: int = 15) -> pd.DataFrame | None:
    """Extract normalized weighted feature importances from an estimator, pipeline, or calibrated blend."""
    weighted = _extract_weighted_estimators(model)
    importances: list[np.ndarray] = []
    weights: list[float] = []
    for est, w in weighted:
        if hasattr(est, "feature_importances_"):
            imp = np.asarray(est.feature_importances_, dtype=float)
        elif hasattr(est, "coef_"):
            imp = np.abs(np.asarray(est.coef_[0], dtype=float))
        else:
            continue
        total = float(imp.sum())
        importances.append(imp / total if total > 0 else imp)
        weights.append(float(w))

    if not importances:
        return None

    avg_importance = np.average(importances, axis=0, weights=weights)
    return (
        pd.DataFrame({"feature": feature_names, "importance": avg_importance})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
