"""SQLite prediction and delayed-outcome logging store."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

try:
    from backend.config import ROOT_DIR
except ImportError:  # When backend/ is directly on sys.path
    from config import ROOT_DIR

DEFAULT_DB_PATH = ROOT_DIR / "artifacts" / "predictions.db"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_json_safe(obj: Any) -> Any:
    """Convert numpy/pandas scalars into strict JSON-serializable values."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if obj is None:
        return None
    try:
        if np.isnan(obj):  # type: ignore[arg-type]
            return None
    except TypeError:
        pass
    return obj


class PredictionStore:
    """Lightweight SQLite persistence for predictions, latency, and delayed churn outcomes."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        env_path = os.getenv("PREDICTIONS_DB_PATH")
        resolved = Path(db_path) if db_path is not None else (Path(env_path) if env_path else DEFAULT_DB_PATH)
        self.db_path = resolved
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        """Create predictions table and indexes if they do not exist."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    customer_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    churn_prob REAL NOT NULL,
                    will_churn INTEGER NOT NULL,
                    risk_level TEXT NOT NULL,
                    recommended_cutoff REAL NOT NULL,
                    ltv_inr REAL NOT NULL,
                    intervention_cost_inr REAL NOT NULL,
                    expected_roi REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    actual_churn INTEGER,
                    offer_sent INTEGER,
                    offer_accepted INTEGER,
                    outcome_updated_at TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_predictions_timestamp ON predictions(timestamp DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_predictions_customer_id ON predictions(customer_id)"
            )
            conn.commit()

    def log_prediction(
        self,
        customer_id: str,
        payload: dict[str, Any],
        churn_prob: float,
        will_churn: bool,
        risk_level: str,
        recommended_cutoff: float,
        ltv_inr: float,
        intervention_cost_inr: float,
        expected_roi: float,
        latency_ms: float,
        model_version: str = "cell2cell-xgb-v1",
        timestamp: str | None = None,
    ) -> int:
        """Insert a single prediction record and return its row ID."""
        ts = timestamp or _utc_now_iso()
        payload_str = json.dumps(_to_json_safe(payload), allow_nan=False)
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO predictions (
                    timestamp, model_version, customer_id, payload_json,
                    churn_prob, will_churn, risk_level, recommended_cutoff,
                    ltv_inr, intervention_cost_inr, expected_roi, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    str(model_version),
                    str(customer_id),
                    payload_str,
                    float(churn_prob),
                    int(bool(will_churn)),
                    str(risk_level),
                    float(recommended_cutoff),
                    float(ltv_inr),
                    float(intervention_cost_inr),
                    float(expected_roi),
                    float(latency_ms),
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def log_batch_predictions(self, records: list[dict[str, Any]]) -> list[int]:
        """Insert multiple prediction records atomically and return inserted row IDs."""
        if not records:
            return []
        ids: list[int] = []
        with self._connect() as conn:
            for rec in records:
                ts = rec.get("timestamp") or _utc_now_iso()
                payload_obj = rec.get("payload", {})
                payload_str = json.dumps(_to_json_safe(payload_obj), allow_nan=False)
                cursor = conn.execute(
                    """
                    INSERT INTO predictions (
                        timestamp, model_version, customer_id, payload_json,
                        churn_prob, will_churn, risk_level, recommended_cutoff,
                        ltv_inr, intervention_cost_inr, expected_roi, latency_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ts,
                        str(rec.get("model_version", "cell2cell-xgb-v1")),
                        str(rec.get("customer_id", "BATCH_USER")),
                        payload_str,
                        float(rec["churn_prob"]),
                        int(bool(rec["will_churn"])),
                        str(rec["risk_level"]),
                        float(rec["recommended_cutoff"]),
                        float(rec["ltv_inr"]),
                        float(rec["intervention_cost_inr"]),
                        float(rec["expected_roi"]),
                        float(rec["latency_ms"]),
                    ),
                )
                ids.append(int(cursor.lastrowid))
            conn.commit()
        return ids

    def record_outcome(
        self,
        actual_churn: int | bool,
        prediction_id: int | None = None,
        customer_id: str | None = None,
        offer_sent: int | bool | None = None,
        offer_accepted: int | bool | None = None,
    ) -> int:
        """Attach delayed ground-truth churn and offer outcomes to a logged prediction."""
        if prediction_id is None and customer_id is None:
            raise ValueError("Provide either 'prediction_id' or 'customer_id' to record an outcome.")

        actual_int = int(bool(actual_churn))
        sent_int = None if offer_sent is None else int(bool(offer_sent))
        accepted_int = None if offer_accepted is None else int(bool(offer_accepted))
        updated_at = _utc_now_iso()

        with self._connect() as conn:
            if prediction_id is not None:
                cursor = conn.execute(
                    """
                    UPDATE predictions
                    SET actual_churn = ?, offer_sent = ?, offer_accepted = ?, outcome_updated_at = ?
                    WHERE id = ?
                    """,
                    (actual_int, sent_int, accepted_int, updated_at, int(prediction_id)),
                )
            else:
                cursor = conn.execute(
                    """
                    UPDATE predictions
                    SET actual_churn = ?, offer_sent = ?, offer_accepted = ?, outcome_updated_at = ?
                    WHERE id = (
                        SELECT id FROM predictions
                        WHERE customer_id = ?
                        ORDER BY id DESC
                        LIMIT 1
                    )
                    """,
                    (actual_int, sent_int, accepted_int, updated_at, str(customer_id)),
                )
            conn.commit()
            return int(cursor.rowcount)

    def get_recent_predictions(self, limit: int = 500) -> list[dict[str, Any]]:
        """Fetch most recent prediction records ordered newest first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["payload"] = json.loads(item["payload_json"])
            except Exception:
                item["payload"] = {}
            results.append(item)
        return results

    def get_metrics_summary(self) -> dict[str, Any]:
        """Compute operational, business, and delayed-outcome summary metrics from SQLite."""
        with self._connect() as conn:
            agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_predictions,
                    COALESCE(SUM(will_churn), 0) AS flagged_count,
                    AVG(churn_prob) AS avg_churn_prob,
                    AVG(latency_ms) AS avg_latency_ms,
                    COALESCE(SUM(CASE WHEN will_churn = 1 THEN ltv_inr ELSE 0 END), 0.0) AS flagged_ltv_inr,
                    COALESCE(SUM(CASE WHEN will_churn = 1 THEN intervention_cost_inr ELSE 0 END), 0.0) AS flagged_investment_inr,
                    AVG(expected_roi) AS avg_expected_roi,
                    COUNT(actual_churn) AS outcomes_recorded,
                    COALESCE(SUM(actual_churn), 0) AS realized_churn_count,
                    COALESCE(SUM(CASE WHEN offer_sent = 1 THEN 1 ELSE 0 END), 0) AS offers_sent_count,
                    COALESCE(SUM(CASE WHEN offer_accepted = 1 THEN 1 ELSE 0 END), 0) AS offers_accepted_count
                FROM predictions
                """
            ).fetchone()
            lat_rows = conn.execute("SELECT latency_ms FROM predictions").fetchall()

        total = int(agg["total_predictions"])
        flagged = int(agg["flagged_count"])
        outcomes = int(agg["outcomes_recorded"])
        offers_sent = int(agg["offers_sent_count"])
        offers_accepted = int(agg["offers_accepted_count"])
        latencies = [float(r["latency_ms"]) for r in lat_rows]
        p95_latency = float(np.percentile(latencies, 95)) if latencies else 0.0

        return {
            "total_predictions": total,
            "flagged_count": flagged,
            "flag_rate": float(flagged / total) if total > 0 else 0.0,
            "avg_churn_prob": float(agg["avg_churn_prob"]) if agg["avg_churn_prob"] is not None else 0.0,
            "avg_latency_ms": float(agg["avg_latency_ms"]) if agg["avg_latency_ms"] is not None else 0.0,
            "p95_latency_ms": p95_latency,
            "flagged_ltv_at_risk_inr": float(agg["flagged_ltv_inr"]),
            "flagged_investment_inr": float(agg["flagged_investment_inr"]),
            "avg_expected_roi": float(agg["avg_expected_roi"]) if agg["avg_expected_roi"] is not None else 0.0,
            "outcomes_recorded": outcomes,
            "realized_churn_count": int(agg["realized_churn_count"]),
            "realized_churn_rate": float(agg["realized_churn_count"] / outcomes) if outcomes > 0 else None,
            "offers_sent_count": offers_sent,
            "offers_accepted_count": offers_accepted,
            "realized_acceptance_rate": float(offers_accepted / offers_sent) if offers_sent > 0 else None,
        }
