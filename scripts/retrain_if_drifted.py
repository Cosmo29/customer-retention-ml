"""Automated drift-triggered champion/challenger retraining and promotion gate.

Usage:
  .venv\\Scripts\\python.exe scripts/retrain_if_drifted.py [--force] [--dry-run] [--max-rows N]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import joblib

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import DATA_PATH, N_OPTUNA_TRIALS
from backend.monitoring.drift import compute_drift_report
from backend.utils.store import PredictionStore
from scripts.train import run_training_pipeline

ARTIFACTS_DIR = ROOT / "artifacts"
FIGURES_DIR = ROOT / "docs" / "figures"


def _extract_top30_roi(mode_meta: dict[str, Any]) -> float:
    """Extract Top-30% holdout ROI from a mode metadata dictionary."""
    for row in mode_meta.get("topk_test_summary", []):
        if abs(float(row.get("k_fraction", -1.0)) - 0.30) < 1e-6:
            return float(row["roi"])
    return float(mode_meta.get("test_metrics", {}).get("roi_at_threshold", 0.0))


def evaluate_promotion_gate(
    champion_meta: dict[str, Any],
    challenger_meta: dict[str, Any],
) -> dict[str, Any]:
    """Verify challenger meets non-regression thresholds across both proactive and reactive modes."""
    checks: dict[str, dict[str, Any]] = {}
    all_passed = True

    for mode in ("proactive", "reactive"):
        champ_mode = champion_meta.get("modes", {}).get(mode)
        chall_mode = challenger_meta.get("modes", {}).get(mode)
        if not champ_mode or not chall_mode:
            checks[mode] = {"passed": False, "reason": f"Missing '{mode}' metadata."}
            all_passed = False
            continue

        champ_tm = champ_mode["test_metrics"]
        chall_tm = chall_mode["test_metrics"]
        champ_auc = float(champ_tm["roc_auc"])
        chall_auc = float(chall_tm["roc_auc"])
        champ_brier = float(champ_tm["brier_score"])
        chall_brier = float(chall_tm["brier_score"])
        champ_roi = _extract_top30_roi(champ_mode)
        chall_roi = _extract_top30_roi(chall_mode)

        auc_ok = chall_auc >= (champ_auc - 0.002)
        brier_ok = chall_brier <= (champ_brier + 0.002)
        roi_ok = chall_roi >= (champ_roi * 0.98)
        mode_passed = bool(auc_ok and brier_ok and roi_ok)
        all_passed = all_passed and mode_passed

        checks[mode] = {
            "passed": mode_passed,
            "roc_auc": {"champion": champ_auc, "challenger": chall_auc, "passed": auc_ok},
            "brier_score": {"champion": champ_brier, "challenger": chall_brier, "passed": brier_ok},
            "top30_roi": {"champion": champ_roi, "challenger": chall_roi, "passed": roi_ok},
        }

    return {"passed": all_passed, "checks": checks}


def _atomic_copy(src: Path, dst: Path) -> None:
    """Copy src to dst atomically via a temporary file in dst.parent."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.name}.tmp")
    shutil.copy2(src, tmp_dst)
    os.replace(tmp_dst, dst)


def run_retrain_gate(
    artifacts_dir: Path = ARTIFACTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    db_path: str | Path | None = None,
    data_path: str | Path = DATA_PATH,
    force: bool = False,
    dry_run: bool = False,
    max_rows: int | None = None,
    n_trials: int = N_OPTUNA_TRIALS,
    min_samples: int = 20,
    limit: int = 500,
) -> dict[str, Any]:
    """Check proactive drift, retrain challenger if ALERT (or --force), and promote on gate pass."""
    model_path = artifacts_dir / "churn_model.joblib"
    meta_path = artifacts_dir / "training_metadata.json"
    backup_path = artifacts_dir / "churn_model.backup.joblib"

    drift_status = "NO_CHAMPION"
    if model_path.exists():
        champion_bundle = joblib.load(model_path)
        pro_ref = champion_bundle.get("modes", {}).get("proactive", champion_bundle)["reference_profile"]
        store = PredictionStore(db_path=db_path)
        recent = store.get_recent_predictions(limit=limit, mode="proactive")
        drift_report = compute_drift_report(
            records=recent,
            reference_profile=pro_ref,
            min_samples=min_samples,
            mode="proactive",
        )
        drift_status = str(drift_report["overall_status"])
        if drift_status != "ALERT" and not force:
            return {
                "status": "SKIPPED",
                "drift_status": drift_status,
                "sample_count": drift_report["sample_count"],
                "message": f"Proactive drift status is '{drift_status}' (not ALERT). Pass --force to retrain.",
            }

    champion_meta: dict[str, Any] | None = None
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            champion_meta = json.load(f)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        tmp_artifacts = tmp_root / "artifacts"
        tmp_figures = tmp_root / "figures"
        cv_splits = 2 if (max_rows is not None and max_rows < 500) else 5

        run_training_pipeline(
            data_path=data_path,
            n_trials=n_trials,
            cv_splits=cv_splits,
            artifacts_dir=tmp_artifacts,
            figures_dir=tmp_figures,
            max_rows=max_rows,
        )

        challenger_meta_path = tmp_artifacts / "training_metadata.json"
        challenger_model_path = tmp_artifacts / "churn_model.joblib"
        with open(challenger_meta_path, "r", encoding="utf-8") as f:
            challenger_meta = json.load(f)

        gate_result = (
            evaluate_promotion_gate(champion_meta, challenger_meta)
            if champion_meta is not None
            else {"passed": True, "checks": {}}
        )

        if not gate_result["passed"]:
            return {
                "status": "REJECTED",
                "drift_status": drift_status,
                "gate": gate_result,
                "message": "Challenger failed promotion gate; champion artifacts preserved.",
            }

        if dry_run:
            return {
                "status": "DRY_RUN_PASSED",
                "drift_status": drift_status,
                "gate": gate_result,
                "message": "Dry-run passed promotion gate; artifacts untouched.",
            }

        if model_path.exists():
            _atomic_copy(model_path, backup_path)
        _atomic_copy(challenger_model_path, model_path)
        _atomic_copy(challenger_meta_path, meta_path)
        for fig_file in tmp_figures.glob("*.png"):
            _atomic_copy(fig_file, figures_dir / fig_file.name)

    return {
        "status": "PROMOTED",
        "drift_status": drift_status,
        "gate": gate_result,
        "backup_path": str(backup_path) if backup_path.exists() else None,
        "message": "Challenger passed promotion gate and replaced champion artifacts.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Drift-triggered champion/challenger retrain gate.")
    parser.add_argument("--force", action="store_true", help="Run challenger training even if drift is not ALERT.")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate gate without modifying artifacts.")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional row cap for fast testing.")
    parser.add_argument("--n-trials", type=int, default=N_OPTUNA_TRIALS, help="Optuna trial count.")
    parser.add_argument("--min-samples", type=int, default=20, help="Minimum logged rows for drift check.")
    args = parser.parse_args()

    result = run_retrain_gate(
        force=args.force,
        dry_run=args.dry_run,
        max_rows=args.max_rows,
        n_trials=args.n_trials,
        min_samples=args.min_samples,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
