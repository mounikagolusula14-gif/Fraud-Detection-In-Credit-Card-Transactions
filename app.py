"""Interactive Streamlit dashboard for Credit Card Fraud Detection.

Supports:
1. Single transaction scoring (presets + manual feature editing) across XGBoost,
   Isolation Forest, and Local Outlier Factor
2. Batch CSV transaction screening and export
3. Model evaluation analytics: ROC curves, Precision-Recall curves, Confusion
   Matrices, and XGBoost feature importances
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parent / ".matplotlib_cache"),
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.fraud_pipeline import (
    DEFAULT_ARTIFACTS_DIR,
    load_artifacts,
    metrics_summary_df,
    plot_confusion_matrices,
    plot_roc_and_pr_curves,
    preprocess_single_or_batch,
    score_anomaly_model,
    score_classifier,
)

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_bundle() -> dict:
    return load_artifacts(DEFAULT_ARTIFACTS_DIR)


def render_header(metadata: dict) -> None:
    st.title("🛡️ Credit Card Fraud Detection Dashboard")
    st.caption(
        "Anomaly Detection (Isolation Forest & Local Outlier Factor) + "
        "SMOTE-Balanced XGBoost Classifier on the Kaggle Credit Card Dataset"
    )

    results_by_name = {r["model"]: r for r in metadata["results"]}
    xgb = results_by_name["XGBoost"]
    iso = results_by_name["Isolation Forest"]
    lof = results_by_name["Local Outlier Factor"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "Held-Out Test Set",
        f"{metadata['test_size']:,}",
        f"{metadata['test_fraud_count']} fraud cases",
        delta_color="off",
    )
    col2.metric(
        "XGBoost ROC-AUC / PR-AUC",
        f"{xgb['roc_auc']:.4f}",
        f"PR-AUC {xgb['pr_auc']:.4f}",
    )
    col3.metric(
        "XGBoost Recall / F1",
        f"{xgb['recall']*100:.2f}%",
        f"F1 = {xgb['f1']:.4f}",
    )
    col4.metric(
        "Anomaly Detectors (ROC-AUC)",
        f"IF {iso['roc_auc']:.4f}",
        f"LOF {lof['roc_auc']:.4f} (PR-AUC {lof['pr_auc']:.4f})",
    )


def render_single_transaction_tab(bundle: dict, xgb_threshold: float) -> None:
    metadata = bundle["metadata"]
    feature_cols: list[str] = metadata["feature_cols"]
    scale_cols: list[str] = metadata["scale_cols"]
    samples: pd.DataFrame = bundle["samples"]

    st.subheader("Single Transaction Risk Scoring")
    st.write(
        "Load a held-out test transaction preset or customize features below to "
        "inspect predictions from **XGBoost**, **Isolation Forest**, and **Local Outlier Factor**."
    )

    preset_options = ["Custom (Zero Baseline)"]
    for idx, row in samples.iterrows():
        cls_label = "Fraud" if int(row["Class"]) == 1 else "Legit"
        preset_options.append(f"Sample #{idx + 1} [{cls_label}] — Amount ${row['Amount']:.2f}")

    selected_preset = st.selectbox("Choose Transaction Preset", preset_options, index=1)

    if selected_preset == "Custom (Zero Baseline)":
        base_values = {col: 0.0 for col in feature_cols}
        base_values["Amount"] = 125.00
        actual_label = None
    else:
        sample_idx = int(selected_preset.split("#")[1].split(" ")[0]) - 1
        row = samples.iloc[sample_idx]
        base_values = {col: float(row[col]) for col in feature_cols}
        actual_label = int(row["Class"])

    if actual_label is not None:
        badge = "Actual Ground Truth: **FRAUD (1)**" if actual_label == 1 else "Actual Ground Truth: **LEGITIMATE (0)**"
        st.info(badge)

    key_drivers = ["Amount", "V14", "V10", "V4", "V12", "V17", "V8", "V11", "V2"]
    key_drivers = [c for c in key_drivers if c in feature_cols]
    remaining_cols = [c for c in feature_cols if c not in key_drivers]

    with st.form("single_tx_form"):
        st.markdown("**Key Transaction & Top Risk Features**")
        edited_values: dict[str, float] = {}
        cols_grid = st.columns(3)
        for i, col_name in enumerate(key_drivers):
            with cols_grid[i % 3]:
                min_val = 0.0 if col_name in ("Amount", "Time") else None
                edited_values[col_name] = st.number_input(
                    col_name,
                    value=float(base_values[col_name]),
                    min_value=min_val,
                    format="%.4f",
                    key=f"input_{selected_preset}_{col_name}",
                )

        with st.expander("All Remaining PCA Features", expanded=False):
            rem_grid = st.columns(4)
            for i, col_name in enumerate(remaining_cols):
                with rem_grid[i % 4]:
                    edited_values[col_name] = st.number_input(
                        col_name,
                        value=float(base_values[col_name]),
                        format="%.4f",
                        key=f"input_{selected_preset}_{col_name}",
                    )

        submitted = st.form_submit_button("Analyze Transaction", type="primary", width="stretch")

    # Score immediately on preset load or form submission
    _ = submitted
    input_df = pd.DataFrame([{col: edited_values[col] for col in feature_cols}])
    X_scaled = preprocess_single_or_batch(input_df, bundle["scaler"], scale_cols, feature_cols)

    xgb_pred, xgb_prob = score_classifier(bundle["xgb_model"], X_scaled, threshold=xgb_threshold)
    iso_pred, iso_score = score_anomaly_model(bundle["iso_forest"], X_scaled)
    lof_pred, lof_score = score_anomaly_model(bundle["lof_model"], X_scaled)

    prob_val = float(xgb_prob[0])
    is_fraud = int(xgb_pred[0]) == 1

    st.divider()
    if is_fraud:
        st.error(
            f"🚨 **HIGH RISK — FLAGGED AS FRAUDULENT** "
            f"(XGBoost Probability: **{prob_val*100:.2f}%**, Threshold: {xgb_threshold*100:.0f}%)"
        )
    else:
        st.success(
            f"✅ **LOW RISK — CLASSIFIED AS LEGITIMATE** "
            f"(XGBoost Probability: **{prob_val*100:.2f}%**, Threshold: {xgb_threshold*100:.0f}%)"
        )

    st.progress(min(max(prob_val, 0.0), 1.0))

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "XGBoost Classifier",
        "FRAUD" if is_fraud else "LEGITIMATE",
        f"Fraud Prob: {prob_val*100:.2f}%",
        delta_color="inverse" if is_fraud else "normal",
    )
    m2.metric(
        "Isolation Forest",
        "ANOMALY" if int(iso_pred[0]) == 1 else "NORMAL",
        f"Anomaly Score: {float(iso_score[0]):.4f}",
        delta_color="inverse" if int(iso_pred[0]) == 1 else "normal",
    )
    m3.metric(
        "Local Outlier Factor",
        "ANOMALY" if int(lof_pred[0]) == 1 else "NORMAL",
        f"Anomaly Score: {float(lof_score[0]):.4f}",
        delta_color="inverse" if int(lof_pred[0]) == 1 else "normal",
    )

    # Show top risk driver values for this transaction
    top_feats = list(metadata["feature_importances"].keys())[:8]
    feat_vals = pd.DataFrame(
        {
            "Feature": top_feats,
            "Value": [edited_values.get(f, 0.0) for f in top_feats],
            "XGB Importance": [metadata["feature_importances"][f] for f in top_feats],
        }
    )
    st.markdown("**Top Model Drivers for This Transaction**")
    st.dataframe(feat_vals, width="stretch", hide_index=True)


def render_batch_tab(bundle: dict, xgb_threshold: float) -> None:
    metadata = bundle["metadata"]
    feature_cols: list[str] = metadata["feature_cols"]
    scale_cols: list[str] = metadata["scale_cols"]

    st.subheader("Batch Transaction CSV Screening")
    st.write(
        "Upload a CSV containing transaction features (`V1`–`V28` and `Amount`) or "
        "run screening on the built-in held-out sample batch."
    )

    uploaded = st.file_uploader("Upload Transactions CSV", type=["csv"])
    use_demo = st.checkbox("Use built-in 20-transaction test sample when no file is uploaded", value=True)

    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
        source_label = f"Uploaded file ({len(raw_df):,} rows)"
    elif use_demo:
        raw_df = bundle["samples"].copy()
        source_label = f"Built-in held-out sample ({len(raw_df):,} rows)"
    else:
        st.info("Upload a CSV file or enable the sample batch above to run predictions.")
        return

    st.caption(f"Loaded: {source_label}")
    X_scaled = preprocess_single_or_batch(raw_df, bundle["scaler"], scale_cols, feature_cols)

    xgb_pred, xgb_probs = score_classifier(bundle["xgb_model"], X_scaled, threshold=xgb_threshold)
    iso_pred, iso_scores = score_anomaly_model(bundle["iso_forest"], X_scaled)
    lof_pred, lof_scores = score_anomaly_model(bundle["lof_model"], X_scaled)

    scored_df = raw_df.copy()
    scored_df["XGB_Fraud_Prob"] = np.round(xgb_probs, 5)
    scored_df["XGB_Prediction"] = xgb_pred
    scored_df["IsoForest_Anomaly"] = iso_pred
    scored_df["IsoForest_Score"] = np.round(iso_scores, 5)
    scored_df["LOF_Anomaly"] = lof_pred
    scored_df["LOF_Score"] = np.round(lof_scores, 5)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions Screened", f"{len(scored_df):,}")
    c2.metric("XGBoost Fraud Flags", f"{int(xgb_pred.sum()):,}")
    c3.metric("Isolation Forest Anomalies", f"{int(iso_pred.sum()):,}")
    c4.metric("LOF Anomalies", f"{int(lof_pred.sum()):,}")

    flagged = scored_df[scored_df["XGB_Prediction"] == 1].sort_values(
        by="XGB_Fraud_Prob", ascending=False
    )
    st.markdown(f"**Flagged High-Risk Transactions ({len(flagged):,})**")
    display_cols = [
        c
        for c in (
            "Amount",
            "Class",
            "XGB_Fraud_Prob",
            "XGB_Prediction",
            "IsoForest_Anomaly",
            "LOF_Anomaly",
            "V14",
            "V10",
            "V4",
        )
        if c in scored_df.columns
    ]
    st.dataframe(
        flagged[display_cols] if len(flagged) > 0 else scored_df[display_cols].head(20),
        width="stretch",
    )

    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.hist(xgb_probs, bins=25, color="#2563eb", edgecolor="white", alpha=0.85)
    ax.axvline(xgb_threshold, color="#dc2626", linestyle="--", lw=1.8, label=f"Threshold = {xgb_threshold:.2f}")
    ax.set_title("Distribution of Predicted Fraud Probabilities", fontweight="bold")
    ax.set_xlabel("XGBoost Fraud Probability")
    ax.set_ylabel("Transaction Count")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    csv_bytes = scored_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Scored Transactions CSV",
        data=csv_bytes,
        file_name="scored_transactions.csv",
        mime="text/csv",
    )


def render_evaluation_tab(bundle: dict) -> None:
    metadata = bundle["metadata"]
    results = []
    for r in metadata["results"]:
        r_copy = dict(r)
        r_copy["fpr"] = np.asarray(r["fpr"])
        r_copy["tpr"] = np.asarray(r["tpr"])
        r_copy["precision_curve"] = np.asarray(r["precision_curve"])
        r_copy["recall_curve"] = np.asarray(r["recall_curve"])
        results.append(r_copy)

    st.subheader("Model Performance, ROC Curves & Confusion Matrices")
    summary_df = metrics_summary_df(results)
    st.dataframe(
        summary_df.style.format(
            {
                "ROC-AUC": "{:.4f}",
                "PR-AUC": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1-Score": "{:.4f}",
                "Accuracy": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

    st.markdown("### ROC & Precision-Recall Curves")
    roc_fig = plot_roc_and_pr_curves(results)
    st.pyplot(roc_fig)
    plt.close(roc_fig)

    st.markdown("### Confusion Matrices (Held-Out Test Set)")
    cm_fig = plot_confusion_matrices(results)
    st.pyplot(cm_fig)
    plt.close(cm_fig)

    st.markdown("### Top 15 XGBoost Feature Importances")
    fi_items = list(metadata["feature_importances"].items())[:15]
    fi_df = pd.DataFrame(fi_items, columns=["Feature", "Importance"]).sort_values("Importance")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(fi_df["Feature"], fi_df["Importance"], color="#059669")
    ax.set_title("Top 15 Predictive Features (XGBoost Gain)", fontweight="bold")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def main() -> None:
    if not (DEFAULT_ARTIFACTS_DIR / "evaluation_metadata.json").exists():
        st.error(
            "Model artifacts not found in `artifacts/`. "
            "Run `.venv\\Scripts\\python.exe scripts\\build_and_run_notebook.py` first."
        )
        return

    bundle = get_bundle()
    metadata = bundle["metadata"]

    with st.sidebar:
        st.header("Inference Controls")
        xgb_threshold = st.slider(
            "XGBoost Fraud Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.05,
            help="Lower thresholds increase fraud recall at the cost of more false positives.",
        )
        st.divider()
        st.markdown("**Models Loaded**")
        st.markdown(
            "- **Isolation Forest** (`n_estimators=200`)\n"
            "- **Local Outlier Factor** (`novelty=True`, `k=20`)\n"
            "- **XGBoost Classifier** (`SMOTE` 1:1 balanced train)"
        )
        st.markdown("**Preprocessing**")
        st.markdown("- `RobustScaler` fit strictly on training split")

    render_header(metadata)

    tab1, tab2, tab3 = st.tabs(
        [
            "🔍 Single Transaction",
            "📂 Batch CSV Prediction",
            "📊 Evaluation & Confusion Matrix",
        ]
    )
    with tab1:
        render_single_transaction_tab(bundle, xgb_threshold)
    with tab2:
        render_batch_tab(bundle, xgb_threshold)
    with tab3:
        render_evaluation_tab(bundle)


if __name__ == "__main__":
    main()
