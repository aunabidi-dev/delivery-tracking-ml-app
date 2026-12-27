"""Unit tests for the DeliveryIQ Track A ML app."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import pipeline
import predict
import train


def test_leakage_columns_excluded_and_domain_feature_added():
    """Dropped future/ID columns stay out of SAFE_FEATURES and derived feature works."""
    for bad_col in pipeline.DROPPED_COLUMNS:
        assert bad_col not in pipeline.SAFE_FEATURES
        assert bad_col not in pipeline.RAW_SAFE_FEATURES

    sample = pd.DataFrame([
        {"distance_km": 6.5, "item_count": 3, "estimated_prep_mins": 11, "is_rainy": 1, "is_peak_hour": 1}
    ])
    enriched = pipeline.add_domain_features(sample)
    assert "estimated_total_mins" in enriched.columns
    assert enriched["estimated_total_mins"].iloc[0] == pytest.approx(24.0)


def test_preprocessor_contains_imputer_scaler_and_onehot():
    """Pipeline ColumnTransformer includes SimpleImputer, StandardScaler, and OneHotEncoder."""
    pipe = pipeline.build_pipeline()
    prep = pipe.named_steps["prep"]
    assert isinstance(prep, ColumnTransformer)

    step_types = []
    for _, transformer, _ in prep.transformers:
        if hasattr(transformer, "steps"):
            step_types.extend(type(step) for _, step in transformer.steps)

    assert SimpleImputer in step_types
    assert StandardScaler in step_types
    assert OneHotEncoder in step_types


def test_train_and_fresh_predict_and_kmeans():
    """Verify training saves artifacts, report metrics exist, and fresh reload scoring works."""
    scoreboard = train.train_and_save(update_model_card=False)
    assert train.ARTIFACT_PATH.exists()
    assert train.KMEANS_PATH.exists()
    assert train.REPORT_PATH.exists()
    # Dummy + 3 defaults + 2 GridSearchCV candidates = 6 rows.
    assert len(scoreboard) == 6

    report = json.loads(train.REPORT_PATH.read_text(encoding="utf-8"))
    for key in ("tn", "fp", "fn", "tp", "precision", "recall", "f1"):
        assert key in report["winner_val_metrics"]
    assert report["kmeans_summary"]["best_k"] in (3, 4, 5)

    valid_order = {
        "distance_km": 6.8,
        "item_count": 3,
        "estimated_prep_mins": 11,
        "is_rainy": 1,
        "is_peak_hour": 1,
    }
    res = predict.score_order(valid_order, threshold=0.35)
    assert 0.0 <= res["prob_late"] <= 1.0
    assert res["estimated_total_mins"] == pytest.approx(24.6)
    assert isinstance(res["warn_late"], bool)

    seg = predict.assign_order_cluster(valid_order)
    assert isinstance(seg["cluster"], int)
    assert isinstance(seg["cluster_label"], str) and len(seg["cluster_label"]) > 0


@pytest.mark.parametrize(
    "bad_order",
    [
        {"distance_km": -5.0, "item_count": 2, "estimated_prep_mins": 10, "is_rainy": 0, "is_peak_hour": 0},
        {"distance_km": 0.0, "item_count": 2, "estimated_prep_mins": 10, "is_rainy": 0, "is_peak_hour": 0},
        {"distance_km": 4.0, "item_count": 0, "estimated_prep_mins": 10, "is_rainy": 0, "is_peak_hour": 0},
        {"distance_km": 4.0, "item_count": 2, "estimated_prep_mins": 10, "is_rainy": 2, "is_peak_hour": 0},
        {"distance_km": float("nan"), "item_count": 2, "estimated_prep_mins": 10, "is_rainy": 0, "is_peak_hour": 1},
    ],
)
def test_invalid_order_rejected(bad_order):
    """Verify Pydantic rejects invalid orders before touching the model."""
    with pytest.raises(ValidationError):
        predict.score_order(bad_order)


def test_batch_csv_rejects_invalid_rows_without_crashing():
    """Verify score_csv processes mixed valid + invalid CSV cleanly."""
    if not train.ARTIFACT_PATH.exists():
        train.train_and_save(update_model_card=False)
    mixed_path = APP_DIR / "data" / "new_orders_with_invalid.csv"
    scored = predict.score_csv(mixed_path, threshold=0.35)
    assert len(scored) == 7
    assert (scored["status"] == "OK").sum() == 4
    assert scored["status"].str.startswith("REJECTED:").sum() == 3
