# ML models - trying LogisticRegression, RandomForest, and XGBoost
# XGBoost ended up being the best one

import time
from typing import Any, Dict, List, Tuple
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


def preprocess_features(
    df: pd.DataFrame, 
    fit_scaler: bool = True, 
    scaler: StandardScaler = None
) -> Tuple[pd.DataFrame, StandardScaler]:
    """
    One-hot encodes categorical variables and scales numerical variables.
    
    Args:
        df: Input DataFrame containing features.
        fit_scaler: If True, fit a new StandardScaler. If False, use the provided scaler.
        scaler: Pre-fitted StandardScaler instance to use if fit_scaler is False.
        
    Returns:
        A tuple of (preprocessed DataFrame, StandardScaler).
    """
    df = df.copy()

    # drop target and ID columns if present
    feature_cols = df.drop(['customerID', 'Churn'], axis=1, errors='ignore')
    if 'customer_segment' in feature_cols.columns:
        feature_cols = feature_cols.drop('customer_segment', axis=1)

    numeric_cols = feature_cols.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = feature_cols.select_dtypes(include=['object']).columns.tolist()

    # one-hot encode categoricals; drop_first to avoid multicollinearity
    df_encoded = pd.get_dummies(feature_cols, columns=categorical_cols, drop_first=True)

    # fill missing values to prevent issues in SMOTE/training
    df_encoded = df_encoded.fillna(0)

    if fit_scaler:
        scaler = StandardScaler()
        df_encoded[numeric_cols] = scaler.fit_transform(df_encoded[numeric_cols])
    else:
        if scaler is None:
            raise ValueError("Pre-fitted scaler must be provided when fit_scaler is False")
        df_encoded[numeric_cols] = scaler.transform(df_encoded[numeric_cols])

    return df_encoded, scaler


def handle_imbalance(
    X_train: pd.DataFrame, 
    y_train: pd.Series, 
    method: str = 'smote'
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Handles class imbalance using oversampling.
    
    Args:
        X_train: Training feature DataFrame.
        y_train: Training target Series.
        method: Resampling method name ('smote' or 'class_weight').
        
    Returns:
        A tuple of (balanced features, balanced targets).
    """
    if method == 'smote':
        # SMOTE can overfit on very small datasets; verify performance metrics on test set
        smote = SMOTE(random_state=RANDOM_STATE)
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        return X_resampled, y_resampled
    return X_train, y_train


def train_model(
    model_name: str, 
    X_train: pd.DataFrame, 
    y_train: pd.Series, 
    X_test: pd.DataFrame, 
    y_test: pd.Series
) -> Dict[str, Any]:
    """
    Trains a classification model and evaluates its performance.
    
    Args:
        model_name: Name of the model class to train.
        X_train: Balanced training features.
        y_train: Balanced training labels.
        X_test: Processed test features.
        y_test: Test labels.
        
    Returns:
        Dictionary containing evaluation metrics and the trained model.
    """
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


def optimize_threshold(
    y_test: pd.Series, 
    y_pred_proba: np.ndarray, 
    cost_fn_loss: float = 18000.0, 
    cost_fp_loss: float = 500.0
) -> Dict[str, Any]:
    """
    Finds the probability decision threshold that minimizes total business cost.
    
    Missing a churner (FN) costs much more than a false positive retention offer (FP).
    Tuning the decision threshold balances these asymmetric costs.
    """
    thresholds = np.arange(0.1, 0.9, 0.05)
    costs = []

    for thresh in thresholds:
        y_pred_custom = (y_pred_proba >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred_custom).ravel()

        # cost function: FN penalty (lost LTV) + FP penalty (wasted budget)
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


def get_feature_importance(
    model: Any, 
    feature_names: List[str], 
    top_n: int = 10
) -> pd.DataFrame:
    """Extracts and sorts feature importances from a trained model."""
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


def print_results(results: Dict[str, Any]) -> None:
    """Print performance evaluation results to the console."""
    print(f"\n{'='*60}")
    print("{} Results".format(results['model_name']))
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
