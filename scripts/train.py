# Training pipeline for churn prediction
# 8 steps: load -> clean -> features -> preprocess -> train -> select -> threshold -> save
#
# Run: python scripts/train.py

import sys
from pathlib import Path
import joblib
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from core.data_loader import (
    load_data, clean_data, engineer_features,
    calculate_churn_rate, get_customer_segments, print_data_summary,
    calculate_retention_offers
)
from models.classifier import (
    preprocess_features, handle_imbalance, train_model,
    optimize_threshold, get_feature_importance, print_results
)
from utils.business_metrics import calculate_business_impact, print_business_impact

from config import (
    RANDOM_STATE, TEST_SIZE,
    OFFER_SUCCESS_RATE
)

ROOT = Path(__file__).parent.parent
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"
ARTIFACTS = ROOT / "artifacts"
FIGURES = ROOT / "docs" / "figures"


def main():
    ARTIFACTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    # ========== STEP 1: LOAD AND CLEAN ==========
    print("="*70)
    print("STEP 1: LOAD AND CLEAN DATA")
    print("="*70)

    df = load_data(DATA_PATH)
    print(f"Raw data shape: {df.shape}")

    df = clean_data(df)
    print_data_summary(df)

    churn_stats = calculate_churn_rate(df)
    print(f"\nChurn Statistics:")
    for key, value in churn_stats.items():
        print(f"  {key}: {value}")

    # ========== STEP 2: FEATURES ==========
    print("\n" + "="*70)
    print("STEP 2: FEATURE ENGINEERING")
    print("="*70)

    df = engineer_features(df)
    print(f"Features added: LTV, revenue_per_month, is_new_customer, customer_segment")

    segments = get_customer_segments(df)
    print(f"\nCustomer Segments:")
    print(segments)

    # ========== STEP 3: PREPROCESSING ==========
    print("\n" + "="*70)
    print("STEP 3: PREPROCESSING")
    print("="*70)

    X = df.drop(['Churn'], axis=1)
    y = df['Churn']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    X_train_processed, scaler = preprocess_features(X_train, fit_scaler=True)
    X_test_processed, _ = preprocess_features(X_test, fit_scaler=False, scaler=scaler)

    print(f"Processed features: {X_train_processed.shape[1]}")

    # SMOTE to handle the 73-27 imbalance
    print("\nApplying SMOTE for class imbalance...")
    X_train_balanced, y_train_balanced = handle_imbalance(X_train_processed, y_train, method='smote')
    print(f"After SMOTE: {len(X_train_balanced)} samples")
    # tried class_weight='balanced' first but SMOTE gave better recall (~82% vs ~78%)

    # ========== STEP 4: TRAIN ==========
    print("\n" + "="*70)
    print("STEP 4: TRAIN MODELS")
    print("="*70)

    models_to_try = ['LogisticRegression', 'RandomForest', 'XGBoost']
    results_list = []

    for model_name in models_to_try:
        print(f"\nTraining {model_name}...")
        result = train_model(model_name, X_train_balanced, y_train_balanced, X_test_processed, y_test)
        results_list.append(result)
        print_results(result)

    # ========== STEP 5: PICK BEST ==========
    print("\n" + "="*70)
    print("STEP 5: SELECT BEST MODEL")
    print("="*70)

    # select by business-weighted score: 70% recall + 30% AUC
    # because missing a churner (FN) costs 36x more than a wasted offer (FP),
    # so recall (churner catch rate) matters more than overall ranking
    best = max(results_list, key=lambda r: 0.7 * r['recall'] + 0.3 * (r['auc_roc'] or 0))
    print(f"\nBest model: {best['model_name']}")
    print(f"AUC-ROC: {best['auc_roc']:.4f}")
    print(f"Accuracy: {best['accuracy']:.4f}")
    print(f"Recall: {best['recall']:.4f}")

    feature_importance = get_feature_importance(best['model'], X_train_processed.columns, top_n=10)
    if feature_importance is not None:
        print(f"\nTop 10 Churn Predictors:")
        print(feature_importance.to_string(index=False))

        plt.figure(figsize=(10, 6))
        plt.barh(feature_importance['feature'], feature_importance['importance'])
        plt.xlabel('Importance')
        plt.title('Top 10 Features - {}'.format(best['model_name']))
        plt.tight_layout()
        plt.savefig(FIGURES / 'feature_importance.png', dpi=150)
        print(f"\nSaved feature_importance.png")
        plt.close()

    # ========== STEP 6: OPTIMIZE THRESHOLD ==========
    print("\n" + "="*70)
    print("STEP 6: THRESHOLD OPTIMIZATION")
    print("="*70)

    # tried default 0.5 first but we were missing too many churners
    # lowering threshold catches more churners at the cost of some false positives
    # but FP only costs Rs 500 while FN costs Rs 18,000 so its worth it
    threshold_results = optimize_threshold(
        y_test,
        best['y_pred_proba'],
        cost_fn_loss=18000,
        cost_fp_loss=500
    )

    print(f"Optimal threshold: {threshold_results['optimal_threshold']:.2f}")
    print(f"Minimum business cost: Rs {threshold_results['min_cost']:,.0f}")
    print(f"(Default threshold 0.5 would cost more)")

    plt.figure(figsize=(10, 6))
    plt.plot(threshold_results['thresholds'], threshold_results['costs'], marker='o')
    plt.axvline(threshold_results['optimal_threshold'], color='red', linestyle='--',
                label=f'Optimal: {threshold_results["optimal_threshold"]:.2f}')
    plt.axvline(0.5, color='gray', linestyle='--', alpha=0.5, label='Default: 0.50')
    plt.xlabel('Prediction Threshold')
    plt.ylabel('Business Cost (Rs)')
    plt.title('Threshold Optimization (Cost-Sensitive)')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES / 'threshold_optimization.png', dpi=150)
    print(f"Saved threshold_optimization.png")
    plt.close()

    # ========== STEP 7: BUSINESS IMPACT ==========
    print("\n" + "="*70)
    print("STEP 7: BUSINESS IMPACT ANALYSIS")
    print("="*70)

    # compute average LTV from the USD-converted data (not hardcoded)
    avg_ltv = round(df['LTV'].mean())
    print(f"\nAverage Customer LTV (USD->INR): Rs {avg_ltv:,}")

    # Calculate dynamic retention offers based on segment average LTV
    retention_offers = calculate_retention_offers(df)
    print(f"\nDynamic Retention Offers (segment-based):")
    for segment, offer_cost in retention_offers.items():
        print(f"  {segment}: Rs {offer_cost:,.0f}")

    # weighted retention cost based on actual segment distribution
    # instead of flat ₹500 for everyone
    segment_counts = df['customer_segment'].value_counts()
    total = len(df)
    weighted_retention_cost = round(
        (segment_counts.get('Low-Value', 0) / total * retention_offers['Low-Value']) +
        (segment_counts.get('Medium-Value', 0) / total * retention_offers['Medium-Value']) +
        (segment_counts.get('High-Value', 0) / total * retention_offers['High-Value'])
    )
    print(f"Weighted Retention Cost (segment-based): Rs {weighted_retention_cost:,}")

    y_pred_optimized = (best['y_pred_proba'] >= threshold_results['optimal_threshold']).astype(int)
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    opt_accuracy = accuracy_score(y_test, y_pred_optimized)
    opt_precision = precision_score(y_test, y_pred_optimized)
    opt_recall = recall_score(y_test, y_pred_optimized)
    opt_f1 = f1_score(y_test, y_pred_optimized)

    impact = calculate_business_impact(
        y_test,
        y_pred_optimized,
        customer_ltv_avg=avg_ltv,
        retention_cost=weighted_retention_cost,
        success_rate=OFFER_SUCCESS_RATE
    )

    print_business_impact(impact, retention_offers=retention_offers)

    # ========== STEP 8: SAVE ==========
    print("\n" + "="*70)
    print("STEP 8: SAVE MODEL")
    print("="*70)

    model_bundle = {
        'model': best['model'],
        'scaler': scaler,
        'feature_names': X_train_processed.columns.tolist(),
        'model_name': best['model_name'],
        'threshold': threshold_results['optimal_threshold'],
        'retention_offers': retention_offers,
        'metrics': {
            'accuracy': opt_accuracy,
            'auc_roc': best['auc_roc'],
            'recall': opt_recall,
            'precision': opt_precision,
            'f1': opt_f1
        },
        'business_impact': impact
    }

    artifact_path = ARTIFACTS / 'churn_model.joblib'
    joblib.dump(model_bundle, artifact_path)

    print(f"Saved: {artifact_path}")
    print("Size: {:.1f} MB".format(artifact_path.stat().st_size / 1e6))

    # ========== DONE ==========
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print(f"\nModel Performance (at Optimized Threshold {threshold_results['optimal_threshold']:.2f}):")
    print(f"   Accuracy: {opt_accuracy:.2%}")
    print(f"   AUC-ROC:  {best['auc_roc']:.4f}")
    print(f"   Recall:   {opt_recall:.2%}")

    print(f"\nBusiness Impact:")
    print(f"   Annual Savings: Rs {impact['net_savings']:,.0f}")
    print(f"   ROI: {impact['roi']:.1f}x")
    print(f"   Customers Saved: {impact['customers_retained']:,}")

    print(f"\nNext Steps:")
    print(f"   1. Run UI: streamlit run frontend/app.py")
    print(f"   2. Review figures in docs/figures/")
    print(f"   3. Study docs/INTERVIEW_DEFENSE.md")


if __name__ == "__main__":
    main()
