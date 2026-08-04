"""ML models for churn prediction with business optimization."""

import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score,
    classification_report, confusion_matrix
)
from imblearn.over_sampling import SMOTE
from config import RANDOM_STATE


def preprocess_features(df, fit_scaler=True, scaler=None):
    """Encode categorical and scale numeric features."""
    df = df.copy()

    feature_cols = df.drop(['customerID', 'Churn'], axis=1, errors='ignore')
    if 'customer_segment' in feature_cols.columns:
        feature_cols = feature_cols.drop('customer_segment', axis=1)

    numeric_cols = feature_cols.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = feature_cols.select_dtypes(include=['object']).columns.tolist()

    df_encoded = pd.get_dummies(feature_cols, columns=categorical_cols, drop_first=True)
    df_encoded = df_encoded.fillna(0)

    if fit_scaler:
        scaler = StandardScaler()
        df_encoded[numeric_cols] = scaler.fit_transform(df_encoded[numeric_cols])
    else:
        df_encoded[numeric_cols] = scaler.transform(df_encoded[numeric_cols])

    return df_encoded, scaler


def handle_imbalance(X_train, y_train, method='smote'):
    """Handle class imbalance."""
    if method == 'smote':
        smote = SMOTE(random_state=RANDOM_STATE)
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        return X_resampled, y_resampled
    return X_train, y_train


def train_model(model_name: str, X_train, y_train, X_test, y_test) -> dict:
    """Train model and return metrics."""
    models = {
        'LogisticRegression': LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
            class_weight='balanced'
        ),
        'RandomForest': RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=RANDOM_STATE,
            class_weight='balanced'
        ),
        'XGBoost': XGBClassifier(
            subsample=0.8,
            scale_pos_weight=3.8,
            reg_lambda=1.0,
            reg_alpha=0.5,
            n_estimators=150,
            min_child_weight=1,
            max_depth=4,
            learning_rate=0.03,
            gamma=0,
            colsample_bytree=0.95,
            random_state=RANDOM_STATE,
            eval_metric='logloss',
            n_jobs=-1
        )
    }

    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}")

    model = models[model_name]

    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - start

    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None

    results = {
        'model_name': model_name,
        'model': model,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'auc_roc': roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None,
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'classification_report': classification_report(y_test, y_pred, output_dict=True),
        'train_time': train_time
    }

    return results


def optimize_threshold(y_test, y_pred_proba, cost_fn_loss=18000, cost_fp_loss=500):
    """Find threshold that minimizes business cost."""
    thresholds = np.arange(0.1, 0.9, 0.05)
    costs = []

    for thresh in thresholds:
        y_pred_custom = (y_pred_proba >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred_custom).ravel()

        # Missing churner costs 79x more than false alarm
        cost = (fn * cost_fn_loss) + (fp * cost_fp_loss)
        costs.append(cost)

    optimal_idx = np.argmin(costs)

    return {
        'optimal_threshold': thresholds[optimal_idx],
        'min_cost': costs[optimal_idx],
        'thresholds': thresholds,
        'costs': costs
    }


def get_feature_importance(model, feature_names, top_n=10):
    """Extract feature importance from trained model."""
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importance = np.abs(model.coef_[0])
    else:
        return None

    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False).head(top_n)

    return importance_df


def print_results(results):
    """Print model results."""
    print(f"\n{'='*60}")
    print(f"{results['model_name']} Results")
    print(f"{'='*60}")
    print(f"Training time: {results['train_time']:.2f}s")
    print(f"Accuracy:  {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall:    {results['recall']:.4f}")
    print(f"F1-Score:  {results['f1']:.4f}")
    if results['auc_roc']:
        print(f"AUC-ROC:   {results['auc_roc']:.4f}")
    print(f"\nConfusion Matrix:")
    print(results['confusion_matrix'])
