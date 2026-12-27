"""
DeliveryIQ (Track A) - File 1 of 4: pipeline.py
==============================================
Defines checkout-safe features, rejected leakage/ID columns, derived domain
features, and the leak-free preprocessing + classifier scikit-learn Pipeline.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Target variable: 1 if delivery_mins > 30 (late), else 0 (on time).
TARGET_COL = "is_late"

# Columns explicitly REJECTED to prevent target/future leakage and spurious ID memorization.
DROPPED_COLUMNS = {
    "order_id": "Arbitrary database identifier; no causal signal at checkout.",
    "actual_prep_mins": "Future leakage; only known after the kitchen finishes preparing the order.",
    "delivery_mins": "Direct target leakage; `is_late` is computed from `delivery_mins > 30`.",
}

# Raw checkout-available features allowed from external inputs / Pydantic validation.
RAW_SAFE_FEATURES = [
    "distance_km",
    "item_count",
    "estimated_prep_mins",
    "is_rainy",
    "is_peak_hour",
]

# Derived checkout-safe domain features created inside add_domain_features().
DERIVED_FEATURES = [
    "estimated_total_mins",
]

# Full modeling feature set grouped by preprocessing strategy.
NUMERIC_FEATURES = [
    "distance_km",
    "item_count",
    "estimated_prep_mins",
    "estimated_total_mins",
]
CATEGORICAL_FEATURES = [
    "is_rainy",
    "is_peak_hour",
]
SAFE_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Features used for the optional K-Means order-grouping stretch goal (checkout-safe only).
CLUSTER_FEATURES = [
    "distance_km",
    "item_count",
    "estimated_prep_mins",
    "estimated_total_mins",
    "is_rainy",
    "is_peak_hour",
]


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with checkout-safe derived features added.

    Adds ``estimated_total_mins`` using a simple domain heuristic:
    ``estimated_prep_mins + 2.0 * distance_km`` (prep time plus ~2 min/km travel).
    Because both inputs are known at checkout, this introduces zero future leakage.
    """
    out = df.copy()
    prep = pd.to_numeric(out["estimated_prep_mins"], errors="coerce")
    dist = pd.to_numeric(out["distance_km"], errors="coerce")
    out["estimated_total_mins"] = prep + 2.0 * dist
    return out


def build_preprocessor() -> ColumnTransformer:
    """Build the leak-free ColumnTransformer with imputation, scaling, and encoding.

    - Numeric columns: median SimpleImputer + StandardScaler
    - Binary/categorical condition flags: most-frequent SimpleImputer + OneHotEncoder
    """
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_pipeline(classifier=None) -> Pipeline:
    """Wrap preprocessing and a classifier in one leak-free scikit-learn Pipeline."""
    if classifier is None:
        classifier = LogisticRegression(max_iter=1000, random_state=42)

    return Pipeline([
        ("prep", build_preprocessor()),
        ("model", classifier),
    ])
