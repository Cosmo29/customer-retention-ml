"""Tests for automated drift-triggered champion/challenger retraining and promotion gate."""

import json
import sys
from pathlib import Path

import joblib
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.retrain_if_drifted import evaluate_promotion_gate, run_retrain_gate
from scripts.train import run_training_pipeline


def _sample_meta(pro_auc=0.68, pro_brier=0.188, pro_roi=1.35, rea_auc=0.685, rea_brier=0.187, rea_roi=1.80) -> dict:
    return {
        "modes": {
            "proactive": {
                "test_metrics": {"roc_auc": pro_auc, "brier_score": pro_brier},
                "topk_test_summary": [{"k_fraction": 0.30, "roi": pro_roi}],
            },
            "reactive": {
                "test_metrics": {"roc_auc": rea_auc, "brier_score": rea_brier},
                "topk_test_summary": [{"k_fraction": 0.30, "roi": rea_roi}],
            },
        }
    }


def test_evaluate_promotion_gate_pass_and_fail_cases():
    champ = _sample_meta()

    # Pass within tolerances
    good_challenger = _sample_meta(
        pro_auc=0.679,
        pro_brier=0.189,
        pro_roi=1.33,
        rea_auc=0.684,
        rea_brier=0.188,
        rea_roi=1.78,
    )
    res_pass = evaluate_promotion_gate(champ, good_challenger)
    assert res_pass["passed"] is True
    assert res_pass["checks"]["proactive"]["passed"] is True
    assert res_pass["checks"]["reactive"]["passed"] is True

    # Fail on proactive AUC regression > 0.002
    bad_auc = _sample_meta(pro_auc=0.675)
    res_fail_auc = evaluate_promotion_gate(champ, bad_auc)
    assert res_fail_auc["passed"] is False
    assert res_fail_auc["checks"]["proactive"]["roc_auc"]["passed"] is False

    # Fail on reactive ROI drop > 2%
    bad_roi = _sample_meta(rea_roi=1.70)
    res_fail_roi = evaluate_promotion_gate(champ, bad_roi)
    assert res_fail_roi["passed"] is False
    assert res_fail_roi["checks"]["reactive"]["top30_roi"]["passed"] is False


def test_run_retrain_gate_skips_when_insufficient_data_and_promotes_on_force(tmp_path: Path):
    artifacts_dir = tmp_path / "artifacts"
    figures_dir = tmp_path / "figures"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "predictions.db"

    # Seed an initial champion bundle & very weak baseline metadata so forced challenger passes gate
    prod_model_path = ROOT_DIR / "artifacts" / "churn_model.joblib"
    if prod_model_path.exists():
        prod_bundle = joblib.load(prod_model_path)
        joblib.dump(prod_bundle, artifacts_dir / "churn_model.joblib")
    else:
        run_training_pipeline(
            data_path=ROOT_DIR / "data" / "cell2celltrain.csv",
            n_trials=1,
            cv_splits=2,
            artifacts_dir=artifacts_dir,
            figures_dir=figures_dir,
            max_rows=200,
        )
    weak_meta = _sample_meta(pro_auc=0.25, pro_brier=0.45, pro_roi=-1.0, rea_auc=0.25, rea_brier=0.45, rea_roi=-1.0)
    (artifacts_dir / "training_metadata.json").write_text(json.dumps(weak_meta), encoding="utf-8")

    # 1. Empty DB -> SKIPPED (INSUFFICIENT_DATA, not ALERT)
    skip_res = run_retrain_gate(
        artifacts_dir=artifacts_dir,
        figures_dir=figures_dir,
        db_path=db_path,
        data_path=ROOT_DIR / "data" / "cell2celltrain.csv",
        force=False,
        dry_run=True,
        max_rows=200,
        n_trials=2,
        min_samples=20,
    )
    assert skip_res["status"] == "SKIPPED"
    assert skip_res["drift_status"] == "INSUFFICIENT_DATA"

    # 2. Force + dry_run on 200-row sample -> DRY_RUN_PASSED (champion unchanged)
    dry_res = run_retrain_gate(
        artifacts_dir=artifacts_dir,
        figures_dir=figures_dir,
        db_path=db_path,
        data_path=ROOT_DIR / "data" / "cell2celltrain.csv",
        force=True,
        dry_run=True,
        max_rows=200,
        n_trials=2,
    )
    assert dry_res["status"] == "DRY_RUN_PASSED"
    assert not (artifacts_dir / "churn_model.backup.joblib").exists()

    # 3. Force + promote -> PROMOTED + backup created
    promo_res = run_retrain_gate(
        artifacts_dir=artifacts_dir,
        figures_dir=figures_dir,
        db_path=db_path,
        data_path=ROOT_DIR / "data" / "cell2celltrain.csv",
        force=True,
        dry_run=False,
        max_rows=200,
        n_trials=2,
    )
    assert promo_res["status"] == "PROMOTED"
    assert (artifacts_dir / "churn_model.backup.joblib").exists()
    promoted_meta = json.loads((artifacts_dir / "training_metadata.json").read_text(encoding="utf-8"))
    assert promoted_meta["n_total"] == 200
