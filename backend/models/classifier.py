"""ML models for churn prediction with business optimization."""

import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)
from imblearn.over_sampling import SMOTE

RANDOM_STATE = 42


def preprocess_features(df, fit_scaler=True, scaler=None):
    """Encode categorical and scale numeric features."""
    df = df.copy()

    # Drop ID and segment (not features)
    feature_cols = df.drop(['customerID', 'Churn'], axis=1, errors='ignore')
    if 'customer_segment' in feature_cols.columns:
        feature_cols = feature_cols.drop('customer_segment', axis=1)

    # Separate numeric and categorical
    numeric_cols = feature_cols.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = feature_cols.select_dtypes(include=['object']).columns.tolist()

    # One-hot encode categorical
    df_encoded = pd.get_dummies(feature_cols, columns=categorical_cols, drop_first=True)

    # Fill any remaining NaN values (important for SMOTE)
    df_encoded = df_encoded.fillna(0)

    # Scale numeric features
    if fit_scaler:
        scaler = StandardScaler()
        df_encoded[numeric_cols] = scaler.fit_transform(df_encoded[numeric_cols])
    else:
        df_encoded[numeric_cols] = scaler.transform(df_encoded[numeric_cols])

    return df_encoded, scaler


def handle_imbalance(X_train, y_train, method='smote'):
    """Handle class imbalance."""
    if method == 'smote':
        # SMOTE can overfit on small datasets—monitor train vs test performance
        smote = SMOTE(random_state=RANDOM_STATE)
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        return X_resampled, y_resampled
    elif method == 'class_weight':
        # Class weights handled in model initialization
        return X_train, y_train
    else:
        return X_train, y_train


def train_model(model_name, X_train, y_train, X_test, y_test):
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
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
            eval_metric='logloss',
            scale_pos_weight=2.7  # Handles imbalance (ratio of neg/pos classes)
        )
    }

    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}")

    model = models[model_name]

    # Train
    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - start

    # Predict
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None

    # Metrics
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
    """
    Find optimal threshold based on business cost.

    False Negative (missed churner): Customer leaves, lose LTV (₹18,000)
    False Positive (wrong prediction): Waste retention offer (₹500)
    """
    thresholds = np.arange(0.1, 0.9, 0.05)
    costs = []

    for threshold in thresholds:
        y_pred_custom = (y_pred_proba >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred_custom).ravel()

        # Business cost calculation
        cost = (fn * cost_fn_loss) + (fp * cost_fp_loss)
        costs.append(cost)

    optimal_idx = np.argmin(costs)
    optimal_threshold = thresholds[optimal_idx]
    min_cost = costs[optimal_idx]

    return {
        'optimal_threshold': optimal_threshold,
        'min_cost': min_cost,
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
