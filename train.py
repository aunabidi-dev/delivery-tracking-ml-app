"""
DeliveryIQ (Track A) - File 2 of 4: train.py
============================================
Run from inside `deliveryiq/`:
  python train.py

What this script does:
1. Loads `data/delivery_orders.csv`, drops leakage/ID columns, and adds checkout-safe
   domain feature `estimated_total_mins`.
2. Performs a stratified 60 / 20 / 20 split (random_state=42) BEFORE fitting any
   imputer, scaler, encoder, or model. Test rows remain sealed until selection locks.
3. Compares a DummyClassifier baseline against multiple real classifiers
   (LogisticRegression, DecisionTree, RandomForest) on the exact same validation split.
4. (Stretch) Runs StratifiedKFold GridSearchCV tuning on the training split for
   LogisticRegression and RandomForest, then evaluates the tuned candidates on validation.
5. Selects the winning model on validation F1 (with default cutoff 0.35), performs a
   threshold sweep, computes the confusion matrix (TN, FP, FN, TP), extracts up to 1 FP
   and 1 FN error-analysis example, and computes subgroup metrics (`is_rainy`,
   `is_peak_hour`, distance bucket).
6. Evaluates the locked winner ONCE on the sealed test split.
7. (Stretch) Fits a checkout-safe K-Means order-grouping pipeline on training rows
   only (choosing k=3 or k=4 via silhouette score) and saves `artifacts/kmeans_orders.joblib`.
8. Saves:
   - `artifacts/deliveryiq_v1.joblib` (winning Pipeline)
   - `artifacts/kmeans_orders.joblib` (order-grouping Pipeline + cluster labels)
   - `artifacts/training_report.json` (all exact metrics for Streamlit & auditability)
   And refreshes the auto-generated metrics block inside `MODEL_CARD.md` when run as CLI.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from pipeline import (
    CLUSTER_FEATURES,
    DROPPED_COLUMNS,
    SAFE_FEATURES,
    TARGET_COL,
    add_domain_features,
    build_pipeline,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "delivery_orders.csv"
ARTIFACT_DIR = ROOT / "artifacts"
ARTIFACT_PATH = ARTIFACT_DIR / "deliveryiq_v1.joblib"
KMEANS_PATH = ARTIFACT_DIR / "kmeans_orders.joblib"
REPORT_PATH = ARTIFACT_DIR / "training_report.json"
MODEL_CARD_PATH = ROOT / "MODEL_CARD.md"

RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.35
AUTO_START = "<!-- AUTO-METRICS-START -->"
AUTO_END = "<!-- AUTO-METRICS-END -->"


def _compute_classification_metrics(
    y_true: pd.Series, probs: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Compute confusion matrix (TN, FP, FN, TP), Precision, Recall, F1, Accuracy, ROC-AUC."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    roc_auc = None
    if len(np.unique(y_true)) == 2 and len(np.unique(probs)) > 1:
        roc_auc = round(float(roc_auc_score(y_true, probs)), 4)

    return {
        "threshold": round(float(threshold), 2),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": roc_auc,
    }


def _positive_proba(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Return predicted probability for class 1 (late)."""
    return pipe.predict_proba(X)[:, 1]


def _pick_error_examples(
    raw_val: pd.DataFrame,
    y_val: pd.Series,
    probs: np.ndarray,
    threshold: float,
) -> dict[str, dict[str, Any] | None]:
    """Extract one concrete false positive (FP) and one false negative (FN) example."""
    preds = (probs >= threshold).astype(int)
    review = raw_val.copy()
    review["actual_is_late"] = y_val.values
    review["pred_is_late"] = preds
    review["prob_late"] = np.round(probs, 4)

    def _serialize(row: pd.Series) -> dict[str, Any]:
        return {
            "order_id": int(row["order_id"]),
            "distance_km": float(row["distance_km"]),
            "item_count": int(row["item_count"]),
            "estimated_prep_mins": int(row["estimated_prep_mins"]),
            "estimated_total_mins": round(float(row["estimated_total_mins"]), 1),
            "is_rainy": int(row["is_rainy"]),
            "is_peak_hour": int(row["is_peak_hour"]),
            "actual_prep_mins": int(row["actual_prep_mins"]),
            "delivery_mins": int(row["delivery_mins"]),
            "actual_is_late": int(row["actual_is_late"]),
            "pred_is_late": int(row["pred_is_late"]),
            "prob_late": round(float(row["prob_late"]), 3),
        }

    fps = review[(review["actual_is_late"] == 0) & (review["pred_is_late"] == 1)].sort_values(
        "prob_late", ascending=False
    )
    fns = review[(review["actual_is_late"] == 1) & (review["pred_is_late"] == 0)].sort_values(
        "prob_late", ascending=True
    )
    return {
        "false_positive": _serialize(fps.iloc[0]) if not fps.empty else None,
        "false_negative": _serialize(fns.iloc[0]) if not fns.empty else None,
    }


def _subgroup_fairness_table(
    val_df: pd.DataFrame, y_val: pd.Series, probs: np.ndarray, threshold: float
) -> list[dict[str, Any]]:
    """Compute subgroup performance slices on validation rows for fairness auditing."""
    audited = val_df.copy()
    audited["actual"] = y_val.values
    audited["pred"] = (probs >= threshold).astype(int)
    audited["distance_bucket"] = pd.cut(
        audited["distance_km"],
        bins=[0, 3.5, 6.0, 100],
        labels=["Short (<=3.5 km)", "Medium (3.5-6.0 km)", "Long (>6.0 km)"],
    ).astype(str)

    groups = [
        ("Weather", "is_rainy", {0: "Dry (is_rainy=0)", 1: "Rainy (is_rainy=1)"}),
        ("Traffic", "is_peak_hour", {0: "Off-peak (is_peak_hour=0)", 1: "Peak (is_peak_hour=1)"}),
        ("Distance", "distance_bucket", None),
    ]

    rows: list[dict[str, Any]] = []
    for dimension, col, label_map in groups:
        for raw_key, sub in audited.groupby(col, sort=True):
            label = label_map.get(raw_key, str(raw_key)) if label_map else str(raw_key)
            n = len(sub)
            late_count = int(sub["actual"].sum())
            fp = int(((sub["actual"] == 0) & (sub["pred"] == 1)).sum())
            fn = int(((sub["actual"] == 1) & (sub["pred"] == 0)).sum())
            rows.append({
                "dimension": dimension,
                "subgroup": label,
                "n_orders": n,
                "actual_late": late_count,
                "late_rate": round(late_count / n, 3) if n else 0.0,
                "flagged_rate": round(float(sub["pred"].mean()), 3) if n else 0.0,
                "fp": fp,
                "fn": fn,
                "recall": round(float(recall_score(sub["actual"], sub["pred"], zero_division=0)), 3),
                "precision": round(float(precision_score(sub["actual"], sub["pred"], zero_division=0)), 3),
            })
    return rows


def _threshold_sweep(y_val: pd.Series, probs: np.ndarray) -> list[dict[str, Any]]:
    """Evaluate precision, recall, F1, FP, and FN across candidate probability cutoffs."""
    rows = []
    for t in np.arange(0.15, 0.76, 0.05):
        m = _compute_classification_metrics(y_val, probs, float(t))
        rows.append(m)
    return rows


def _name_clusters(profile_df: pd.DataFrame) -> dict[int, str]:
    """Assign plain-English operational names to K-Means clusters based on feature means."""
    names: dict[int, str] = {}
    used: set[str] = set()
    for _, row in profile_df.iterrows():
        cid = int(row["cluster"])
        rain = row["is_rainy"]
        peak = row["is_peak_hour"]
        dist = row["distance_km"]
        items = row["item_count"]

        if rain >= 0.5 and dist >= 4.5:
            label = "Long Rainy Deliveries"
        elif rain >= 0.5:
            label = "Rainy-Weather Orders"
        elif peak >= 0.5 and items >= 3.5:
            label = "Peak-Hour Large Orders"
        elif peak >= 0.5:
            label = "Peak-Hour Quick Runs"
        elif items >= 4.0:
            label = "Large Off-Peak Baskets"
        elif dist <= 3.5:
            label = "Short Off-Peak Local"
        else:
            label = "Long Off-Peak Standard"

        if label in used:
            label = f"{label} (#{cid + 1})"
        used.add(label)
        names[cid] = label
    return names


def fit_kmeans_segments(orders_train: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit a checkout-safe K-Means pipeline on training rows and pick k via silhouette."""
    X_cluster = orders_train[CLUSTER_FEATURES]
    scaler_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    X_scaled = scaler_pipe.fit_transform(X_cluster)

    k_scores: list[dict[str, Any]] = []
    best_k = 3
    best_sil = -1.0
    best_km = None

    for k in (3, 4, 5):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        k_scores.append({
            "k": k,
            "silhouette": round(sil, 4),
            "inertia": round(float(km.inertia_), 2),
        })
        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_km = km

    assert best_km is not None
    kmeans_pipe = Pipeline([
        ("prep", scaler_pipe),
        ("cluster", best_km),
    ])

    train_with_cluster = orders_train.copy()
    train_with_cluster["cluster"] = kmeans_pipe.predict(X_cluster)
    profile = (
        train_with_cluster.groupby("cluster")
        .agg(
            order_count=("cluster", "size"),
            distance_km=("distance_km", "mean"),
            item_count=("item_count", "mean"),
            estimated_prep_mins=("estimated_prep_mins", "mean"),
            estimated_total_mins=("estimated_total_mins", "mean"),
            is_rainy=("is_rainy", "mean"),
            is_peak_hour=("is_peak_hour", "mean"),
            late_rate=(TARGET_COL, "mean"),
        )
        .reset_index()
    )
    cluster_names = _name_clusters(profile)
    profile["label"] = profile["cluster"].map(cluster_names)

    for col in [
        "distance_km",
        "item_count",
        "estimated_prep_mins",
        "estimated_total_mins",
        "is_rainy",
        "is_peak_hour",
        "late_rate",
    ]:
        profile[col] = profile[col].round(3)

    bundle = {
        "pipeline": kmeans_pipe,
        "features": CLUSTER_FEATURES,
        "cluster_names": cluster_names,
        "best_k": best_k,
    }
    summary = {
        "features": CLUSTER_FEATURES,
        "best_k": best_k,
        "best_silhouette": round(best_sil, 4),
        "k_comparison": k_scores,
        "profiles": profile.to_dict(orient="records"),
    }
    return bundle, summary


def _render_model_card_metrics_block(report: dict[str, Any]) -> str:
    """Format verified training metrics as Markdown for MODEL_CARD.md."""
    t_str = f"{report['default_threshold']:.2f}"
    lines = [
        AUTO_START,
        f"_Last generated by `python train.py` on {report['generated_at_utc']}._",
        "",
        "### Validation Scoreboard (same 60-order stratified validation split)",
        "",
        f"| Model | Val Precision (@0.50) | Val Recall (@0.50) | Val F1 (@0.50) | Val Precision (@{t_str}) | Val Recall (@{t_str}) | Val F1 (@{t_str}) | ROC-AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["scoreboard"]:
        roc = f"{row['ROC-AUC']:.3f}" if row["ROC-AUC"] is not None else "N/A"
        lines.append(
            f"| {row['Model']} | {row['Val Prec @0.50']:.3f} | {row['Val Rec @0.50']:.3f} | "
            f"{row['Val F1 @0.50']:.3f} | {row[f'Val Prec @{t_str}']:.3f} | {row[f'Val Rec @{t_str}']:.3f} | "
            f"{row[f'Val F1 @{t_str}']:.3f} | {roc} |"
        )

    vm = report["winner_val_metrics"]
    tm = report["winner_test_metrics"]
    lines.extend([
        "",
        f"**Selected Winner:** `{report['winner_name']}` (cutoff = `{vm['threshold']:.2f}`)",
        "",
        "### GridSearchCV Summary (5-fold StratifiedKFold on training rows only)",
        "",
    ])
    for gs in report["gridsearch_summary"]:
        lines.append(
            f"- **{gs['name']}:** best CV F1 = `{gs['best_cv_f1']:.3f}`, best params = `{gs['best_params']}`"
        )

    val_roc_str = f"{vm['roc_auc']:.3f}" if vm["roc_auc"] is not None else "N/A"
    test_roc_str = f"{tm['roc_auc']:.3f}" if tm["roc_auc"] is not None else "N/A"
    lines.extend([
        "",
        f"### Confusion Matrix — Winner at Cutoff `{vm['threshold']:.2f}`",
        "",
        "| Split | TN | FP (False Alarm) | FN (Missed Late) | TP | Precision | Recall | F1 | ROC-AUC |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| Validation (n={report['split_sizes']['val']}) | {vm['tn']} | {vm['fp']} | {vm['fn']} | {vm['tp']} | "
            f"{vm['precision']:.3f} | {vm['recall']:.3f} | {vm['f1']:.3f} | {val_roc_str} |"
        ),
        (
            f"| Sealed Test (n={report['split_sizes']['test']}) | {tm['tn']} | {tm['fp']} | {tm['fn']} | {tm['tp']} | "
            f"{tm['precision']:.3f} | {tm['recall']:.3f} | {tm['f1']:.3f} | {test_roc_str} |"
        ),
        "",
        "### Specific Validation Error Analysis",
        "",
    ])

    fp_ex = report["error_examples"]["false_positive"]
    fn_ex = report["error_examples"]["false_negative"]
    if fp_ex:
        lines.append(
            f"- **False Positive (FP) — Order #{fp_ex['order_id']}:** "
            f"`distance_km={fp_ex['distance_km']}`, `item_count={fp_ex['item_count']}`, "
            f"`estimated_prep_mins={fp_ex['estimated_prep_mins']}` (`estimated_total_mins={fp_ex['estimated_total_mins']}`), "
            f"`is_rainy={fp_ex['is_rainy']}`, `is_peak_hour={fp_ex['is_peak_hour']}`. "
            f"Predicted late probability = `{fp_ex['prob_late']:.1%}` (flagged), "
            f"actual delivery = `{fp_ex['delivery_mins']} min` (actual prep = `{fp_ex['actual_prep_mins']} min`, on time). "
            f"Checkout signals looked risky, so ops would issue a precautionary warning/voucher even though the rider beat the 30-min SLA."
        )
    else:
        lines.append(
            "- **False Positive (FP):** None on this validation split at the chosen cutoff."
        )

    if fn_ex:
        lines.append(
            f"- **False Negative (FN) — Order #{fn_ex['order_id']}:** "
            f"`distance_km={fn_ex['distance_km']}`, `item_count={fn_ex['item_count']}`, "
            f"`estimated_prep_mins={fn_ex['estimated_prep_mins']}` (`estimated_total_mins={fn_ex['estimated_total_mins']}`), "
            f"`is_rainy={fn_ex['is_rainy']}`, `is_peak_hour={fn_ex['is_peak_hour']}`. "
            f"Predicted late probability = `{fn_ex['prob_late']:.1%}` (not flagged), "
            f"actual delivery = `{fn_ex['delivery_mins']} min` (actual prep = `{fn_ex['actual_prep_mins']} min`, LATE). "
            f"Unobserved post-checkout delays (e.g., slower-than-estimated kitchen prep or unrecorded traffic) pushed it past 30 min."
        )
    else:
        lines.append(
            "- **False Negative (FN):** None on this validation split at the chosen cutoff."
        )

    lines.extend([
        "",
        "### Subgroup Audit (Validation Split)",
        "",
        "| Dimension | Subgroup | Orders | Actual Late | Late Rate | Flagged Rate | FP | FN | Precision | Recall |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for sg in report["subgroup_fairness"]:
        lines.append(
            f"| {sg['dimension']} | {sg['subgroup']} | {sg['n_orders']} | {sg['actual_late']} | "
            f"{sg['late_rate']:.1%} | {sg['flagged_rate']:.1%} | {sg['fp']} | {sg['fn']} | "
            f"{sg['precision']:.3f} | {sg['recall']:.3f} |"
        )

    km = report["kmeans_summary"]
    lines.extend([
        "",
        f"### K-Means Order Grouping Summary (Stretch, `k={km['best_k']}`, silhouette=`{km['best_silhouette']:.3f}`)",
        "",
        "| Cluster | Label | Orders | Avg Distance (km) | Avg Items | Avg Est. Total (min) | Rainy % | Peak % | Late Rate |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for p in km["profiles"]:
        lines.append(
            f"| {p['cluster']} | {p['label']} | {p['order_count']} | {p['distance_km']:.2f} | "
            f"{p['item_count']:.2f} | {p['estimated_total_mins']:.1f} | {p['is_rainy']:.0%} | "
            f"{p['is_peak_hour']:.0%} | {p['late_rate']:.1%} |"
        )

    lines.append(AUTO_END)
    return "\n".join(lines)


def _update_model_card(report: dict[str, Any]) -> None:
    """Replace the AUTO-METRICS block in MODEL_CARD.md with verified run results."""
    if not MODEL_CARD_PATH.exists():
        return
    text = MODEL_CARD_PATH.read_text(encoding="utf-8")
    block = _render_model_card_metrics_block(report)
    pattern = re.compile(rf"{re.escape(AUTO_START)}.*?{re.escape(AUTO_END)}", re.DOTALL)
    if pattern.search(text):
        updated = pattern.sub(block, text, count=1)
        MODEL_CARD_PATH.write_text(updated, encoding="utf-8")


def train_and_save(
    threshold: float = DEFAULT_THRESHOLD,
    update_model_card: bool = False,
) -> pd.DataFrame:
    """Run full leakage-safe training, tuning, evaluation, K-Means, and artifact saving."""
    raw_orders = add_domain_features(pd.read_csv(DATA_PATH))
    X = raw_orders[SAFE_FEATURES]
    y = raw_orders[TARGET_COL]

    # Stratified 60 / 20 / 20 split BEFORE fitting any preprocessor or model.
    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.25, random_state=RANDOM_STATE, stratify=y_pool
    )

    # Keep raw metadata aligned by index for post-hoc error analysis & subgroup auditing.
    raw_train = raw_orders.loc[X_train.index]
    raw_val = raw_orders.loc[X_val.index]

    candidates: list[tuple[str, Any]] = [
        ("DummyClassifier (most_frequent)", DummyClassifier(strategy="most_frequent")),
        ("LogisticRegression (default)", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ("DecisionTree (max_depth=3)", DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE)),
        ("RandomForest (100, default)", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)),
    ]

    # Stretch: GridSearchCV tuning on X_train ONLY (5-fold StratifiedKFold).
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid_specs = [
        (
            "LogisticRegression (GridSearchCV)",
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            {
                "model__C": [0.1, 0.5, 1.0, 2.0, 5.0],
                "model__class_weight": [None, "balanced"],
            },
        ),
        (
            "RandomForest (GridSearchCV)",
            RandomForestClassifier(random_state=RANDOM_STATE),
            {
                "model__n_estimators": [100, 200],
                "model__max_depth": [3, 5, None],
                "model__class_weight": [None, "balanced"],
            },
        ),
    ]

    gridsearch_summary: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}
    rows: list[dict[str, Any]] = []

    def _evaluate_candidate(name: str, pipe: Pipeline) -> None:
        val_probs = _positive_proba(pipe, X_val)
        m50 = _compute_classification_metrics(y_val, val_probs, 0.50)
        m35 = _compute_classification_metrics(y_val, val_probs, threshold)
        fitted_models[name] = pipe
        rows.append({
            "Model": name,
            "Val Prec @0.50": m50["precision"],
            "Val Rec @0.50": m50["recall"],
            "Val F1 @0.50": m50["f1"],
            f"Val Prec @{threshold:.2f}": m35["precision"],
            f"Val Rec @{threshold:.2f}": m35["recall"],
            f"Val F1 @{threshold:.2f}": m35["f1"],
            "ROC-AUC": m35["roc_auc"],
        })

    for name, clf in candidates:
        pipe = build_pipeline(clf).fit(X_train, y_train)
        _evaluate_candidate(name, pipe)

    for name, clf, param_grid in grid_specs:
        search = GridSearchCV(
            estimator=build_pipeline(clf),
            param_grid=param_grid,
            scoring="f1",
            cv=cv,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train)
        gridsearch_summary.append({
            "name": name,
            "best_cv_f1": round(float(search.best_score_), 4),
            "best_params": {k.replace("model__", ""): v for k, v in search.best_params_.items()},
        })
        _evaluate_candidate(name, search.best_estimator_)

    # Select winning non-dummy model by validation F1 at chosen cutoff, breaking ties by ROC-AUC.
    non_dummy_rows = [r for r in rows if not r["Model"].startswith("DummyClassifier")]
    f1_key = f"Val F1 @{threshold:.2f}"
    winner_row = max(
        non_dummy_rows,
        key=lambda r: (r[f1_key], r["ROC-AUC"] if r["ROC-AUC"] is not None else -1.0),
    )
    best_name = winner_row["Model"]
    best_pipe = fitted_models[best_name]

    # Validation diagnostics for winner.
    val_probs = _positive_proba(best_pipe, X_val)
    winner_val_metrics = _compute_classification_metrics(y_val, val_probs, threshold)
    sweep = _threshold_sweep(y_val, val_probs)
    error_examples = _pick_error_examples(raw_val, y_val, val_probs, threshold)
    subgroup_fairness = _subgroup_fairness_table(raw_val, y_val, val_probs, threshold)

    # Final ONE-TIME evaluation on sealed test split.
    test_probs = _positive_proba(best_pipe, X_test)
    winner_test_metrics = _compute_classification_metrics(y_test, test_probs, threshold)

    # Stretch: K-Means checkout-safe order grouping fitted on training split only.
    kmeans_bundle, kmeans_summary = fit_kmeans_segments(raw_train)

    # Save artifacts.
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, ARTIFACT_PATH)
    joblib.dump(kmeans_bundle, KMEANS_PATH)

    scoreboard = pd.DataFrame(rows)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "random_state": RANDOM_STATE,
        "dataset_path": str(DATA_PATH.name),
        "dataset_rows": int(len(raw_orders)),
        "late_count_total": int(y.sum()),
        "late_rate_total": round(float(y.mean()), 4),
        "dropped_columns": DROPPED_COLUMNS,
        "safe_features": SAFE_FEATURES,
        "split_sizes": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
            "train_late": int(y_train.sum()),
            "val_late": int(y_val.sum()),
            "test_late": int(y_test.sum()),
        },
        "default_threshold": round(float(threshold), 2),
        "scoreboard": rows,
        "gridsearch_summary": gridsearch_summary,
        "winner_name": best_name,
        "winner_val_metrics": winner_val_metrics,
        "winner_test_metrics": winner_test_metrics,
        "threshold_sweep": sweep,
        "error_examples": error_examples,
        "subgroup_fairness": subgroup_fairness,
        "kmeans_summary": kmeans_summary,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if update_model_card:
        _update_model_card(report)

    print("=== DeliveryIQ Validation Scoreboard ===")
    print(scoreboard.to_string(index=False))
    print("\n=== GridSearchCV Best Params (5-fold StratifiedKFold on Train) ===")
    for gs in gridsearch_summary:
        print(f"- {gs['name']}: CV F1={gs['best_cv_f1']:.3f} | params={gs['best_params']}")
    print(
        f"\nWinner: {best_name} | Val F1@{threshold:.2f}={winner_val_metrics['f1']:.3f} "
        f"(TN={winner_val_metrics['tn']}, FP={winner_val_metrics['fp']}, "
        f"FN={winner_val_metrics['fn']}, TP={winner_val_metrics['tp']})"
    )
    print(
        f"Sealed Test (one-time check): F1@{threshold:.2f}={winner_test_metrics['f1']:.3f}, "
        f"Prec={winner_test_metrics['precision']:.3f}, Rec={winner_test_metrics['recall']:.3f}, "
        f"ROC-AUC={winner_test_metrics['roc_auc']}"
    )
    print(
        f"K-Means Order Grouping: best_k={kmeans_summary['best_k']}, "
        f"silhouette={kmeans_summary['best_silhouette']:.3f}"
    )
    print(f"\nSaved model -> {ARTIFACT_PATH}")
    print(f"Saved K-Means -> {KMEANS_PATH}")
    print(f"Saved report -> {REPORT_PATH}")
    if update_model_card:
        print(f"Updated metrics block -> {MODEL_CARD_PATH}")

    return scoreboard


if __name__ == "__main__":
    train_and_save(update_model_card=True)
