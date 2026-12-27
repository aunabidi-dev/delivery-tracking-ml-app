"""
DeliveryIQ (Track A) - File 4 of 4: app.py
==========================================
Run from inside `deliveryiq/` (after `python train.py`):
  streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

from pipeline import DROPPED_COLUMNS, RAW_SAFE_FEATURES, add_domain_features
from predict import (
    ARTIFACT_PATH,
    KMEANS_PATH,
    NEW_ORDERS_PATH,
    assign_order_cluster,
    score_dataframe,
    score_order,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "delivery_orders.csv"
MIXED_SAMPLE_PATH = ROOT / "data" / "new_orders_with_invalid.csv"
REPORT_PATH = ROOT / "artifacts" / "training_report.json"
MODEL_CARD_PATH = ROOT / "MODEL_CARD.md"

st.set_page_config(page_title="DeliveryIQ — Late-Delivery Risk App", layout="wide")
st.title("DeliveryIQ: QuickBite Late-Delivery Warning App")
st.caption(
    "End-to-end leakage-safe tabular ML pipeline with Pydantic input validation, "
    "model comparison, GridSearchCV tuning, K-Means order grouping, and a Model Card."
)

if not ARTIFACT_PATH.exists():
    st.error("Model artifact not found (`artifacts/deliveryiq_v1.joblib`). Run `python train.py` first.")
    st.stop()


@st.cache_resource
def load_model():
    """Load the saved joblib classification pipeline once per Streamlit session."""
    return joblib.load(ARTIFACT_PATH)


@st.cache_resource
def load_kmeans():
    """Load the optional K-Means order-grouping bundle if present."""
    if KMEANS_PATH.exists():
        return joblib.load(KMEANS_PATH)
    return None


@st.cache_data
def load_report():
    """Load exact metrics saved by train.py."""
    if REPORT_PATH.exists():
        return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    return None


@st.cache_data
def load_training_orders():
    """Load historical orders for exploratory K-Means visualization."""
    return add_domain_features(pd.read_csv(DATA_PATH))


model = load_model()
kmeans_bundle = load_kmeans()
report = load_report()
default_cutoff = float(report["default_threshold"]) if report else 0.35

with st.sidebar:
    st.header("Decision Controls")
    threshold = st.slider(
        "Warning probability cutoff",
        min_value=0.10,
        max_value=0.90,
        value=default_cutoff,
        step=0.05,
        help="Orders with predicted late probability >= cutoff trigger a late-risk warning.",
    )
    st.caption(
        "Lower cutoff catches more late deliveries (higher recall, more false alarms). "
        "Higher cutoff avoids false alarms (higher precision, more missed late orders)."
    )
    if report:
        st.divider()
        st.markdown(f"**Winning Model:** `{report['winner_name']}`")
        vm = report["winner_val_metrics"]
        st.markdown(f"**Val F1 (@{vm['threshold']:.2f}):** `{vm['f1']:.3f}`")
        st.markdown(f"**Split:** {report['split_sizes']['train']} / {report['split_sizes']['val']} / {report['split_sizes']['test']} (stratified)")
        st.markdown(f"**Seed:** `random_state={report['random_state']}`")

tab_live, tab_batch, tab_eval, tab_clusters, tab_card = st.tabs([
    "Live Prediction",
    "Batch CSV Upload",
    "Evaluation & Error Analysis",
    "K-Means Order Grouping",
    "Model Card",
])

# ---------------------------------------------------------------------------
# Tab 1: Live single-order prediction
# ---------------------------------------------------------------------------
with tab_live:
    st.subheader("Single-Order Checkout Risk Check")
    st.write("Only checkout-available inputs are accepted; future columns (`actual_prep_mins`, `delivery_mins`) are rejected.")

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        distance_km = st.number_input("Distance (km)", min_value=0.5, max_value=50.0, value=6.8, step=0.5)
    with col2:
        item_count = st.number_input("Item count", min_value=1, max_value=50, value=3, step=1)
    with col3:
        estimated_prep_mins = st.number_input("Est. prep (mins)", min_value=1, max_value=120, value=11, step=1)
    with col4:
        is_rainy = st.selectbox("Rainy?", [0, 1], index=1, format_func=lambda v: "Yes (1)" if v == 1 else "No (0)")
    with col5:
        is_peak_hour = st.selectbox("Peak hour?", [0, 1], index=1, format_func=lambda v: "Yes (1)" if v == 1 else "No (0)")

    order_payload = {
        "distance_km": distance_km,
        "item_count": int(item_count),
        "estimated_prep_mins": float(estimated_prep_mins),
        "is_rainy": int(is_rainy),
        "is_peak_hour": int(is_peak_hour),
    }
    result = score_order(order_payload, threshold=threshold, model=model)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Est. Total Time (derived)", f"{result['estimated_total_mins']:.1f} min")
    m2.metric("Late Probability (>30 min)", f"{result['prob_late']:.1%}")
    m3.metric(
        f"Decision (cutoff = {threshold:.0%})",
        "WARN: Late Risk" if result["warn_late"] else "On Time",
    )
    if kmeans_bundle is not None:
        seg = assign_order_cluster(order_payload, kmeans_bundle=kmeans_bundle)
        m4.metric("Order Segment (K-Means)", seg["cluster_label"])
    else:
        m4.metric("Order Segment (K-Means)", "Unavailable")

    if result["warn_late"]:
        st.warning(
            "High late-delivery risk detected at checkout. Suggested action: prioritize rider dispatch "
            "or proactively show a wider ETA window to the customer."
        )
    else:
        st.success("Order is below the warning cutoff — expected to arrive within the 30-minute SLA.")

    st.caption(
        "`estimated_total_mins = estimated_prep_mins + 2 * distance_km` is computed automatically "
        "inside `pipeline.add_domain_features()` before scoring."
    )

# ---------------------------------------------------------------------------
# Tab 2: Batch CSV upload
# ---------------------------------------------------------------------------
with tab_batch:
    st.subheader("Batch CSV Scoring with Input Validation")
    st.write(
        "Upload a CSV containing: "
        + ", ".join(f"`{col}`" for col in RAW_SAFE_FEATURES)
        + ". Invalid rows (e.g., negative distance, 0 items, out-of-range flags, or missing values) "
        "are rejected cleanly instead of crashing the app."
    )

    dl1, dl2 = st.columns(2)
    if NEW_ORDERS_PATH.exists():
        dl1.download_button(
            "Download clean sample CSV (new_orders.csv)",
            data=NEW_ORDERS_PATH.read_bytes(),
            file_name="new_orders.csv",
            mime="text/csv",
        )
    if MIXED_SAMPLE_PATH.exists():
        dl2.download_button(
            "Download mixed valid+invalid test CSV",
            data=MIXED_SAMPLE_PATH.read_bytes(),
            file_name="new_orders_with_invalid.csv",
            mime="text/csv",
        )

    uploaded = st.file_uploader("Upload checkout orders CSV", type=["csv"])
    source_df = None
    source_label = ""

    if uploaded is not None:
        source_df = pd.read_csv(uploaded)
        source_label = uploaded.name
    elif st.checkbox("Preview using sample `data/new_orders.csv`", value=False):
        source_df = pd.read_csv(NEW_ORDERS_PATH)
        source_label = "data/new_orders.csv"

    if source_df is not None:
        try:
            scored_df = score_dataframe(source_df, threshold=threshold, model=model)
        except ValueError as exc:
            st.error(f"Schema error in `{source_label}`: {exc}")
        else:
            total_rows = len(scored_df)
            ok_rows = int((scored_df["status"] == "OK").sum())
            rejected_rows = total_rows - ok_rows
            flagged_rows = int(scored_df["warn_late"].sum())

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Rows", total_rows)
            c2.metric("Scored OK", ok_rows)
            c3.metric("Flagged Late", flagged_rows)
            c4.metric("Rejected Invalid", rejected_rows)

            st.dataframe(scored_df, use_container_width=True, hide_index=True)

            if rejected_rows > 0:
                st.warning(
                    f"{rejected_rows} invalid row(s) were blocked by Pydantic before reaching the model. "
                    "Review the `status` column below:"
                )
                st.dataframe(
                    scored_df[scored_df["status"] != "OK"],
                    use_container_width=True,
                    hide_index=True,
                )

            st.download_button(
                "Download scored results CSV",
                data=scored_df.to_csv(index=False).encode("utf-8"),
                file_name=f"scored_{Path(source_label).stem}.csv",
                mime="text/csv",
            )

# ---------------------------------------------------------------------------
# Tab 3: Evaluation, GridSearchCV, Confusion Matrix, Error Analysis & Fairness
# ---------------------------------------------------------------------------
with tab_eval:
    st.subheader("Validation Comparison & Error Analysis")
    if report is None:
        st.info("Run `python train.py` to generate `artifacts/training_report.json`.")
    else:
        scoreboard_df = pd.DataFrame(report["scoreboard"])
        f1_col = f"Val F1 @{report['default_threshold']:.2f}"
        st.markdown("#### 1. Baseline vs Candidate Models (same stratified validation split)")
        st.dataframe(scoreboard_df, use_container_width=True, hide_index=True)

        chart_df = scoreboard_df.melt(
            id_vars=["Model"],
            value_vars=["Val F1 @0.50", f1_col],
            var_name="Cutoff",
            value_name="F1",
        )
        bar = (
            alt.Chart(chart_df)
            .mark_bar()
            .encode(
                x=alt.X("Model:N", sort=None, title="Model"),
                y=alt.Y("F1:Q", scale=alt.Scale(domain=[0, 1]), title="Validation F1"),
                color="Cutoff:N",
                xOffset="Cutoff:N",
                tooltip=["Model", "Cutoff", alt.Tooltip("F1:Q", format=".3f")],
            )
            .properties(height=300)
        )
        st.altair_chart(bar, use_container_width=True)

        st.markdown("#### 2. GridSearchCV Tuning (Stretch — training split only)")
        st.dataframe(pd.DataFrame(report["gridsearch_summary"]), use_container_width=True, hide_index=True)

        st.markdown(f"#### 3. Confusion Matrix — `{report['winner_name']}` (cutoff = `{report['default_threshold']:.2f}`)")
        vm = report["winner_val_metrics"]
        tm = report["winner_test_metrics"]
        col_val, col_test = st.columns(2)
        with col_val:
            st.markdown(f"**Validation Split (n={report['split_sizes']['val']})**")
            cm_val = pd.DataFrame(
                [[vm["tn"], vm["fp"]], [vm["fn"], vm["tp"]]],
                index=["Actual On Time (0)", "Actual Late (1)"],
                columns=["Pred On Time (0)", "Pred Late (1)"],
            )
            st.dataframe(cm_val, use_container_width=True)
            st.caption(
                f"Precision: `{vm['precision']:.3f}` | Recall: `{vm['recall']:.3f}` | "
                f"F1: `{vm['f1']:.3f}` | ROC-AUC: `{vm['roc_auc']}`"
            )
        with col_test:
            st.markdown(f"**Sealed Test Split (n={report['split_sizes']['test']}, one-time check)**")
            cm_test = pd.DataFrame(
                [[tm["tn"], tm["fp"]], [tm["fn"], tm["tp"]]],
                index=["Actual On Time (0)", "Actual Late (1)"],
                columns=["Pred On Time (0)", "Pred Late (1)"],
            )
            st.dataframe(cm_test, use_container_width=True)
            st.caption(
                f"Precision: `{tm['precision']:.3f}` | Recall: `{tm['recall']:.3f}` | "
                f"F1: `{tm['f1']:.3f}` | ROC-AUC: `{tm['roc_auc']}`"
            )

        st.markdown("#### 4. Threshold Trade-off Curve (Validation)")
        sweep_df = pd.DataFrame(report["threshold_sweep"])
        sweep_long = sweep_df.melt(
            id_vars=["threshold"],
            value_vars=["precision", "recall", "f1"],
            var_name="Metric",
            value_name="Score",
        )
        line = (
            alt.Chart(sweep_long)
            .mark_line(point=True)
            .encode(
                x=alt.X("threshold:Q", title="Probability Cutoff"),
                y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Validation Score"),
                color="Metric:N",
                tooltip=[alt.Tooltip("threshold:Q", format=".2f"), "Metric", alt.Tooltip("Score:Q", format=".3f")],
            )
            .properties(height=280)
        )
        st.altair_chart(line, use_container_width=True)

        st.markdown("#### 5. Specific Error Analysis (Validation Mistakes)")
        fp_ex = report["error_examples"]["false_positive"]
        fn_ex = report["error_examples"]["false_negative"]
        e1, e2 = st.columns(2)
        with e1:
            st.markdown("**False Positive (FP — False Alarm)**")
            if fp_ex:
                st.json(fp_ex)
            else:
                st.info("No false positive occurred at the default cutoff.")
        with e2:
            st.markdown("**False Negative (FN — Missed Late Order)**")
            if fn_ex:
                st.json(fn_ex)
            else:
                st.info("No false negative occurred at the default cutoff.")

        st.markdown("#### 6. Subgroup Fairness Audit (Validation Split)")
        st.dataframe(pd.DataFrame(report["subgroup_fairness"]), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# Tab 4: K-Means order grouping (Stretch)
# ---------------------------------------------------------------------------
with tab_clusters:
    st.subheader("K-Means Order Grouping (Unsupervised Stretch)")
    if kmeans_bundle is None or report is None:
        st.info("Run `python train.py` to fit `artifacts/kmeans_orders.joblib`.")
    else:
        km = report["kmeans_summary"]
        st.write(
            f"Fitted on checkout-safe training orders only (`random_state=42`). "
            f"Selected **`k={km['best_k']}`** clusters by highest silhouette score (**`{km['best_silhouette']:.3f}`**)."
        )

        k1, k2 = st.columns([1, 2])
        with k1:
            st.markdown("**Silhouette Check (`k=3, 4, 5`)**")
            st.dataframe(pd.DataFrame(km["k_comparison"]), use_container_width=True, hide_index=True)
        with k2:
            st.markdown("**Cluster Profiles (Training Split)**")
            st.dataframe(pd.DataFrame(km["profiles"]), use_container_width=True, hide_index=True)

        orders_df = load_training_orders()
        orders_df["cluster"] = kmeans_bundle["pipeline"].predict(orders_df[kmeans_bundle["features"]])
        orders_df["Segment"] = orders_df["cluster"].map(kmeans_bundle["cluster_names"])
        orders_df["Outcome"] = orders_df["is_late"].map({0: "On Time", 1: "Late (>30 min)"})

        scatter = (
            alt.Chart(orders_df)
            .mark_circle(size=70, opacity=0.75)
            .encode(
                x=alt.X("distance_km:Q", title="Distance (km)"),
                y=alt.Y("estimated_total_mins:Q", title="Estimated Total Time (mins)"),
                color=alt.Color("Segment:N", title="K-Means Segment"),
                tooltip=[
                    "order_id",
                    "Segment",
                    "distance_km",
                    "item_count",
                    "estimated_prep_mins",
                    alt.Tooltip("estimated_total_mins:Q", format=".1f"),
                    "is_rainy",
                    "is_peak_hour",
                    "Outcome",
                ],
            )
            .properties(height=360)
        )
        st.altair_chart(scatter, use_container_width=True)
        st.caption(
            "How to read: Each dot is one historical order positioned by checkout distance and derived "
            "`estimated_total_mins`. Colors show unsupervised K-Means segments — useful for ops grouping "
            "(e.g., assigning dedicated rain-gear riders to rainy long-distance clusters)."
        )

# ---------------------------------------------------------------------------
# Tab 5: Model Card & leakage audit
# ---------------------------------------------------------------------------
with tab_card:
    st.subheader("Model Card & Leakage Audit")
    dropped_df = pd.DataFrame(
        [{"Column": col, "Status": "REJECTED", "Reason": reason} for col, reason in DROPPED_COLUMNS.items()]
    )
    st.markdown("#### Dropped Columns (Leakage / ID Check)")
    st.dataframe(dropped_df, use_container_width=True, hide_index=True)
    st.divider()
    if MODEL_CARD_PATH.exists():
        st.markdown(MODEL_CARD_PATH.read_text(encoding="utf-8"))
    else:
        st.warning("`MODEL_CARD.md` not found.")
