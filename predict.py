"""
DeliveryIQ (Track A) - File 3 of 4: predict.py
==============================================
Run from inside `deliveryiq/` (after `python train.py`):
  python predict.py

Loads `artifacts/deliveryiq_v1.joblib` in a fresh process, validates every order with
Pydantic BEFORE calling `.predict_proba()`, logs rejected rows cleanly for ops
monitoring, and batch-scores `data/new_orders.csv`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pipeline import RAW_SAFE_FEATURES, SAFE_FEATURES, add_domain_features

ROOT = Path(__file__).resolve().parent
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"
KMEANS_PATH = ROOT / "artifacts" / "kmeans_orders.joblib"
NEW_ORDERS_PATH = ROOT / "data" / "new_orders.csv"

logger = logging.getLogger("deliveryiq.predict")


class OrderInput(BaseModel):
    """Strict input schema enforced BEFORE any order reaches the ML pipeline."""

    model_config = ConfigDict(extra="ignore")

    distance_km: float = Field(..., gt=0, le=50, allow_inf_nan=False)
    item_count: int = Field(..., ge=1, le=50)
    estimated_prep_mins: float = Field(..., ge=1, le=120, allow_inf_nan=False)
    is_rainy: int = Field(..., ge=0, le=1)
    is_peak_hour: int = Field(..., ge=0, le=1)


def _format_validation_error(err: ValidationError) -> str:
    """Turn a Pydantic ValidationError into a compact, readable ops message."""
    parts = []
    for item in err.errors():
        loc = ".".join(str(x) for x in item.get("loc", [])) or "row"
        msg = item.get("msg", "invalid value")
        parts.append(f"{loc}: {msg}")
    return "; ".join(parts)


def score_order(
    raw_order: dict[str, Any],
    threshold: float = 0.35,
    model=None,
) -> dict[str, Any]:
    """Validate one checkout order with Pydantic and return late probability + flag.

    Raises ``pydantic.ValidationError`` for invalid inputs before touching the model.
    """
    valid = OrderInput(**raw_order)
    pipe = model if model is not None else joblib.load(ARTIFACT_PATH)
    row_df = add_domain_features(pd.DataFrame([valid.model_dump()]))
    prob_late = float(pipe.predict_proba(row_df[SAFE_FEATURES])[0, 1])
    est_total = float(row_df["estimated_total_mins"].iloc[0])
    return {
        "estimated_total_mins": round(est_total, 1),
        "prob_late": round(prob_late, 3),
        "warn_late": bool(prob_late >= threshold),
    }


def score_dataframe(
    df: pd.DataFrame,
    threshold: float = 0.35,
    model=None,
) -> pd.DataFrame:
    """Batch-score a DataFrame row by row, rejecting invalid rows without crashing."""
    missing_cols = [c for c in RAW_SAFE_FEATURES if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {', '.join(missing_cols)}")

    pipe = model if model is not None else joblib.load(ARTIFACT_PATH)
    results: list[dict[str, Any]] = []
    rejected_count = 0

    for row_num, (_, row) in enumerate(df.iterrows(), start=1):
        row_dict = row.to_dict()
        try:
            scored = score_order(row_dict, threshold=threshold, model=pipe)
            results.append({**row_dict, **scored, "status": "OK"})
        except ValidationError as err:
            rejected_count += 1
            reason = _format_validation_error(err)
            logger.warning("Rejected row %d: %s | raw=%s", row_num, reason, row_dict)
            results.append({
                **row_dict,
                "estimated_total_mins": None,
                "prob_late": None,
                "warn_late": False,
                "status": f"REJECTED: {reason}",
            })

    if rejected_count:
        logger.info(
            "Batch scoring complete: %d scored, %d rejected out of %d rows.",
            len(results) - rejected_count,
            rejected_count,
            len(results),
        )
    return pd.DataFrame(results)


def score_csv(csv_path: Path | str, threshold: float = 0.35) -> pd.DataFrame:
    """Load a CSV from disk and batch-score it with full Pydantic validation."""
    df = pd.read_csv(csv_path)
    return score_dataframe(df, threshold=threshold)


def assign_order_cluster(raw_order: dict[str, Any], kmeans_bundle: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate one checkout order and assign its K-Means operational segment."""
    valid = OrderInput(**raw_order)
    bundle = kmeans_bundle if kmeans_bundle is not None else joblib.load(KMEANS_PATH)
    row_df = add_domain_features(pd.DataFrame([valid.model_dump()]))
    features = bundle["features"]
    cluster_id = int(bundle["pipeline"].predict(row_df[features])[0])
    cluster_label = bundle["cluster_names"].get(cluster_id, f"Cluster {cluster_id}")
    return {
        "cluster": cluster_id,
        "cluster_label": cluster_label,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s [%(name)s] %(message)s")
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError("Model artifact missing. Run `python train.py` first.")
    scored_df = score_csv(NEW_ORDERS_PATH, threshold=0.35)
    print("=== Batch Inference Results (data/new_orders.csv) ===")
    print(scored_df.to_string(index=False))
