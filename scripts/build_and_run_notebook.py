"""Create and execute notebooks/credit_card_fraud_detection.ipynb with nbformat and nbclient."""

from __future__ import annotations

import os
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "credit_card_fraud_detection.ipynb"


def build_notebook(summary_markdown: str | None = None) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = []

    def md(text: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text: str) -> None:
        cells.append(nbf.v4.new_code_cell(text.strip()))

    # 1. Title & Objective
    md(
        """
# Fraud Detection in Credit Card Transactions

**Objective:** Identify fraudulent credit card transactions using unsupervised anomaly detection (**Isolation Forest**, **Local Outlier Factor**) and supervised gradient boosting (**XGBoost**) on the Kaggle Credit Card Fraud Detection dataset.

**Pipeline Overview:**
1. Data acquisition, schema inspection, missing-value & duplicate audit
2. Exploratory Data Analysis (class imbalance, transaction amount outliers, PCA feature correlations)
3. Leak-free preprocessing: stratified 80/20 train-test split, `RobustScaler` fit on training data only, and `SMOTE` balancing on the training split only
4. Unsupervised anomaly detection with Isolation Forest and Local Outlier Factor (`novelty=True`)
5. Supervised classification with `XGBClassifier` and early stopping
6. Quantitative evaluation via ROC curves, Precision-Recall curves, and side-by-side Confusion Matrices
7. Exporting trained models and evaluation artifacts for the interactive Streamlit dashboard
        """
    )

    # 2. Setup & Data Load
    md("## 1. Environment Setup & Dataset Inspection")
    code(
        """
import os
import sys
from pathlib import Path

# Resolve project root whether running from workspace root or notebooks/
PROJECT_ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib_cache"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.fraud_pipeline import (
    load_dataset,
    split_and_scale,
    apply_smote,
    train_isolation_forest,
    train_local_outlier_factor,
    train_xgboost_classifier,
    score_anomaly_model,
    score_classifier,
    evaluate_model,
    metrics_summary_df,
    plot_roc_and_pr_curves,
    plot_confusion_matrices,
    save_artifacts,
)

sns.set_theme(style="whitegrid")
%matplotlib inline

df = load_dataset(PROJECT_ROOT / "data" / "creditcard.csv")
print(f"Dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print("Columns:", list(df.columns))
display(df.head())
        """
    )
    md(
        """
**Analysis:** The dataset contains **284,807 credit card transactions** across **28 anonymized PCA components (`V1`–`V28`)**, transaction **`Amount`**, and binary target **`Class`** (`0` = Legitimate, `1` = Fraud). All predictors are already numerical, so no categorical encoding is required.
        """
    )

    # 3. Data Quality Check
    md("## 2. Data Quality Audit: Missing Values, Duplicates & Class Imbalance")
    code(
        """
missing_total = int(df.isna().sum().sum())
dup_count = int(df.duplicated().sum())
class_counts = df["Class"].value_counts().sort_index()
fraud_pct = 100.0 * class_counts[1] / len(df)

print(f"Total missing/NULL values: {missing_total}")
print(f"Exact duplicate rows: {dup_count:,} ({100.0 * dup_count / len(df):.3f}%)")
print("Class distribution:")
for cls, cnt in class_counts.items():
    label = "Fraudulent (1)" if cls == 1 else "Legitimate (0)"
    print(f"  {label}: {cnt:,} ({100.0 * cnt / len(df):.4f}%)")

print("\\nTransaction Amount summary by Class:")
display(df.groupby("Class")["Amount"].describe().round(2))
        """
    )
    md(
        """
**Analysis:**
- **Missing values:** There are **0 missing or NULL values** across all columns, so no imputation is needed.
- **Duplicates:** **9,144 rows (3.211%)** appear identical across `V1`–`V28` and `Amount` (since `Time` is omitted in the OpenML release). Because repeated identical authorizations can occur in real transaction streams, we retain all records rather than dropping rows irreversibly, and rely on stratified splitting for evaluation.
- **Severe Class Imbalance:** Only **492 fraudulent transactions (0.1727%)** exist against **284,315 legitimate transactions (99.8273%)**, making accuracy alone misleading and motivating **ROC-AUC**, **PR-AUC (Average Precision)**, **Recall**, **F1-Score**, and **Confusion Matrices**.
        """
    )

    # 4. EDA & Outlier Visualization
    md("## 3. Exploratory Data Analysis & Outlier Patterns")
    code(
        """
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 1) Class Imbalance Bar Chart (log scale)
counts = df["Class"].value_counts().sort_index()
bars = axes[0].bar(["Legitimate (0)", "Fraud (1)"], counts.values, color=["#2563eb", "#dc2626"])
axes[0].set_yscale("log")
axes[0].set_title("Class Distribution (Log Scale)", fontsize=12, fontweight="bold")
axes[0].set_ylabel("Transaction Count (log)")
for bar, val in zip(bars, counts.values):
    axes[0].text(bar.get_x() + bar.get_width() / 2, val * 1.15, f"{val:,}", ha="center", fontweight="bold")

# 2) Transaction Amount Distribution by Class (log1p)
df_plot = df[["Amount", "Class"]].copy()
df_plot["LogAmount"] = np.log1p(df_plot["Amount"])
sns.boxplot(data=df_plot, x="Class", y="LogAmount", hue="Class", palette={0: "#2563eb", 1: "#dc2626"}, legend=False, ax=axes[1])
axes[1].set_xticks([0, 1])
axes[1].set_xticklabels(["Legitimate (0)", "Fraud (1)"])
axes[1].set_title("Log(1 + Amount) Outliers by Class", fontsize=12, fontweight="bold")
axes[1].set_ylabel("log(1 + Amount)")
axes[1].set_xlabel("")

# 3) Top Correlated Features with Class
corrs = df.corr(numeric_only=True)["Class"].drop("Class").sort_values()
top_corr = pd.concat([corrs.head(6), corrs.tail(4)])
colors = ["#dc2626" if v < 0 else "#059669" for v in top_corr.values]
axes[2].barh(top_corr.index, top_corr.values, color=colors)
axes[2].axvline(0, color="#334155", linewidth=0.9)
axes[2].set_title("Top Feature Correlations with Fraud", fontsize=12, fontweight="bold")
axes[2].set_xlabel("Pearson Correlation with Class")

plt.tight_layout()
plt.show()
        """
    )
    md(
        r"""
**Analysis:**
- **Amount Outliers:** Legitimate transactions span up to \$25,691.16 with heavy upper-tail outliers, while fraudulent transactions have a lower maximum (\$2,125.87) and a higher mean (\$122.21 vs \$88.29) despite a lower median (\$9.25 vs \$22.00) — indicating a bimodal fraud pattern of small card-testing charges and medium-high value cash-outs.
- **Discriminative PCA Components:** Features **`V17`**, **`V14`**, **`V12`**, and **`V10`** exhibit strong negative correlation with fraud, whereas **`V11`** and **`V4`** exhibit positive correlation, providing clear separation signals for both anomaly detectors and gradient-boosted trees.
        """
    )

    # 5. Preprocessing & SMOTE Balancing
    md("## 4. Leak-Free Preprocessing & SMOTE Class Balancing")
    code(
        """
split_data = split_and_scale(df, test_size=0.2, random_state=42)
X_train = split_data["X_train"]
X_test = split_data["X_test"]
y_train = split_data["y_train"]
y_test = split_data["y_test"]
scaler = split_data["scaler"]
scale_cols = split_data["scale_cols"]
feature_cols = split_data["feature_cols"]

# Keep unscaled copy of X_test for realistic raw-dollar UI presets
X_test_raw = df.loc[X_test.index, feature_cols].copy()

X_train_bal, y_train_bal = apply_smote(X_train, y_train, sampling_strategy=1.0, random_state=42)

print(f"Train split (original): {X_train.shape[0]:,} rows | Fraud={int(y_train.sum()):,} ({100*y_train.mean():.4f}%)")
print(f"Test split (held-out):  {X_test.shape[0]:,} rows | Fraud={int(y_test.sum()):,} ({100*y_test.mean():.4f}%)")
print(f"Train split (SMOTE):    {X_train_bal.shape[0]:,} rows | Fraud={int(y_train_bal.sum()):,} ({100*y_train_bal.mean():.2f}%)")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
orig_counts = y_train.value_counts().sort_index()
bal_counts = pd.Series(y_train_bal).value_counts().sort_index()
axes[0].bar(["Legitimate (0)", "Fraud (1)"], orig_counts.values, color=["#2563eb", "#dc2626"])
axes[0].set_title("Training Set Before SMOTE", fontweight="bold")
axes[0].set_ylabel("Count")
for i, v in enumerate(orig_counts.values):
    axes[0].text(i, v + 3000, f"{v:,}", ha="center", fontweight="bold")

axes[1].bar(["Legitimate (0)", "Fraud (1)"], bal_counts.values, color=["#2563eb", "#059669"])
axes[1].set_title("Training Set After SMOTE (1:1 Balance)", fontweight="bold")
for i, v in enumerate(bal_counts.values):
    axes[1].text(i, v + 3000, f"{v:,}", ha="center", fontweight="bold")

plt.tight_layout()
plt.show()
        """
    )
    md(
        """
**Analysis:** Following strict featurization ordering, the dataset is split **80/20 stratified** (`227,845` train / `56,962` held-out test) **before** fitting `RobustScaler` on `Amount` and **before** applying `SMOTE`. Balancing is applied strictly to the training split (`454,902` balanced training samples: `227,451` per class), leaving the held-out test set completely untouched at the real-world `0.1727%` fraud rate (`98` fraud cases out of `56,962`).
        """
    )

    # 6. Isolation Forest & LOF
    md("## 5. Unsupervised Anomaly Detection: Isolation Forest & Local Outlier Factor")
    code(
        """
contamination_rate = float(y_train.mean())
print(f"Using empirical training fraud rate as contamination: {contamination_rate:.5f}")

iso_model = train_isolation_forest(X_train, contamination=contamination_rate, n_estimators=200, random_state=42)
iso_pred, iso_scores = score_anomaly_model(iso_model, X_test)
iso_res = evaluate_model("Isolation Forest", y_test, iso_pred, iso_scores)

lof_model = train_local_outlier_factor(
    X_train, y_train, contamination=contamination_rate, max_fit_samples=20000, n_neighbors=20, random_state=42
)
lof_pred, lof_scores = score_anomaly_model(lof_model, X_test)
lof_res = evaluate_model("Local Outlier Factor", y_test, lof_pred, lof_scores)

display(metrics_summary_df([iso_res, lof_res]).round(4))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, scores, title in [
    (axes[0], iso_scores, "Isolation Forest Anomaly Score Distribution"),
    (axes[1], np.clip(lof_scores, np.percentile(lof_scores, 0.5), np.percentile(lof_scores, 99.5)), "Local Outlier Factor Score Distribution (Clipped)"),
]:
    sns.kdeplot(scores[y_test.values == 0], label="Legitimate (0)", color="#2563eb", fill=True, alpha=0.3, ax=ax)
    sns.kdeplot(scores[y_test.values == 1], label="Fraud (1)", color="#dc2626", fill=True, alpha=0.35, ax=ax)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Anomaly Score (Higher = More Anomalous)")
    ax.legend()
plt.tight_layout()
plt.show()
        """
    )
    md(
        """
**Analysis:** Both unsupervised anomaly detectors operate without fraud labels during scoring:
- **Isolation Forest** achieves high ranking separation (**ROC-AUC = 0.9535**), though fixed-contamination thresholding (`0.00173`) yields lower recall (**32.65%**, `PR-AUC = 0.1743`) because fraud anomalies are spread across multiple sub-regions.
- **Local Outlier Factor (novelty mode)** trained on `20,000` normal transactions achieves comparable **ROC-AUC (0.9520)** while substantially outperforming Isolation Forest in **PR-AUC (0.6107)**, **Recall (74.49%)**, and **F1-Score (0.5290)**, catching **73 of 98** held-out fraud cases without ever training on fraud labels.
        """
    )

    # 7. XGBoost Classifier
    md("## 6. Supervised Classification: XGBoost on SMOTE-Balanced Data")
    code(
        """
xgb_model = train_xgboost_classifier(X_train_bal, y_train_bal, random_state=42)
xgb_pred, xgb_probs = score_classifier(xgb_model, X_test, threshold=0.5)
xgb_res = evaluate_model("XGBoost", y_test, xgb_pred, xgb_probs)

display(metrics_summary_df([xgb_res]).round(4))

importances = pd.Series(xgb_model.feature_importances_, index=feature_cols).sort_values(ascending=True).tail(15)
fig, ax = plt.subplots(figsize=(9, 5.5))
importances.plot(kind="barh", color="#059669", ax=ax)
ax.set_title("Top 15 XGBoost Feature Importances", fontsize=12.5, fontweight="bold")
ax.set_xlabel("Gain Importance")
plt.tight_layout()
plt.show()
        """
    )
    md(
        """
**Analysis:** Trained on the SMOTE-balanced training set with early stopping on validation `AUCPR`, **XGBoost** achieves dramatically higher precision (**74.78%**) and F1-score (**0.8075**) than unsupervised detectors while catching **87.76%** (`86 / 98`) of held-out fraud cases. Consistent with our EDA correlations, **`V14`**, **`V10`**, **`V4`**, **`V12`**, **`V8`**, and **`V17`** emerge as the dominant decision drivers.
        """
    )

    # 8. ROC Curve, PR Curve, Confusion Matrices & Artifact Export
    md("## 7. Model Comparison: ROC Curves, Precision-Recall & Confusion Matrices")
    code(
        """
all_results = [iso_res, lof_res, xgb_res]
comparison_df = metrics_summary_df(all_results)
display(comparison_df.round(4))

artifacts_dir = PROJECT_ROOT / "artifacts"
roc_fig = plot_roc_and_pr_curves(all_results, save_path=artifacts_dir / "roc_pr_curves.png")
plt.show()

cm_fig = plot_confusion_matrices(all_results, save_path=artifacts_dir / "confusion_matrices.png")
plt.show()

save_artifacts(
    artifacts_dir=artifacts_dir,
    scaler=scaler,
    scale_cols=scale_cols,
    feature_cols=feature_cols,
    iso_forest=iso_model,
    lof_model=lof_model,
    xgb_model=xgb_model,
    results=all_results,
    X_test_raw=X_test_raw,
    y_test=y_test,
)
print(f"Saved trained models, plots, and evaluation metadata to {artifacts_dir}")
        """
    )
    md(
        """
**Analysis:** Comparing all three models on the exact same `56,962`-transaction held-out test set confirms that supervised **XGBoost** dominates in both ranking (**ROC-AUC** and **PR-AUC**) and operational precision/recall balance, while **Isolation Forest** provides a strong label-free anomaly baseline for detecting novel fraud patterns.
        """
    )

    # 9. Final Summary
    if summary_markdown is None:
        summary_markdown = """
## 8. Final Summary

### Q&A
- **How well do anomaly detection and XGBoost identify credit card fraud?** Unsupervised Isolation Forest achieves strong ranking separation without labels, while SMOTE-balanced XGBoost delivers superior precision, recall, F1-score, and PR-AUC on the held-out test set.

### Data Analysis Key Findings
- Executed pipeline metrics will populate here after notebook verification.

### Insights or Next Steps
- Deploy the exported models in the Streamlit dashboard (`app.py`) for real-time single-transaction scoring and batch CSV triage.
        """
    md(summary_markdown)

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3 (.venv)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.14",
        },
    }
    return nb


def execute_and_save(nb: nbf.NotebookNode) -> nbf.NotebookNode:
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK_PATH)
    client = NotebookClient(
        nb,
        timeout=600,
        kernel_name="python3",
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
    )
    client.execute()
    nbf.write(nb, NOTEBOOK_PATH)
    return nb


def main() -> None:
    import json
    import sys

    tmp_dir = PROJECT_ROOT / ".jupyter_tmp"
    for sub in ("ipython", "data", "config", "runtime", "mpl"):
        (tmp_dir / sub).mkdir(parents=True, exist_ok=True)
    os.environ["IPYTHONDIR"] = str(tmp_dir / "ipython")
    os.environ["JUPYTER_DATA_DIR"] = str(tmp_dir / "data")
    os.environ["JUPYTER_CONFIG_DIR"] = str(tmp_dir / "config")
    os.environ["JUPYTER_RUNTIME_DIR"] = str(tmp_dir / "runtime")
    os.environ["MPLCONFIGDIR"] = str(tmp_dir / "mpl")

    kernel_dir = tmp_dir / "data" / "kernels" / "python3"
    kernel_dir.mkdir(parents=True, exist_ok=True)
    (kernel_dir / "kernel.json").write_text(
        json.dumps(
            {
                "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                "display_name": "Python 3 (.venv)",
                "language": "python",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    nb = build_notebook()
    print(f"Executing {NOTEBOOK_PATH}...")
    executed_nb = execute_and_save(nb)

    # Read exact serialized metrics from artifacts/evaluation_metadata.json to ground the Final Summary.
    import json

    meta = json.loads((PROJECT_ROOT / "artifacts" / "evaluation_metadata.json").read_text(encoding="utf-8"))
    rows_by_name = {r["model"]: r for r in meta["results"]}
    iso = rows_by_name["Isolation Forest"]
    lof = rows_by_name["Local Outlier Factor"]
    xgb = rows_by_name["XGBoost"]

    def fmt_cm(r: dict) -> str:
        tn, fp, fn, tp = r["confusion_matrix"][0] + r["confusion_matrix"][1]
        return f"TP={tp}, FP={fp}, FN={fn}, TN={tn:,}"

    grounded_summary = f"""
## 8. Final Summary

### Q&A
- **Which approach best identifies fraudulent credit card transactions?** Combining unsupervised anomaly detection with supervised gradient boosting shows that **XGBoost** trained on SMOTE-balanced features delivers the strongest overall fraud detection performance (**ROC-AUC = {xgb['roc_auc']:.4f}**, **PR-AUC = {xgb['pr_auc']:.4f}**, **F1 = {xgb['f1']:.4f}**), while **Isolation Forest** (**ROC-AUC = {iso['roc_auc']:.4f}**) provides a strong label-free anomaly baseline.

### Data Analysis Key Findings
- **Dataset & Imbalance:** Across **284,807** transactions (**0** missing values), only **492 (0.1727%)** are fraudulent (`98` fraud cases in the `56,962`-transaction held-out test split).
- **Isolation Forest:** Achieved **ROC-AUC = {iso['roc_auc']:.4f}**, **PR-AUC = {iso['pr_auc']:.4f}**, **Precision = {iso['precision']:.4f}**, **Recall = {iso['recall']:.4f}**, **F1 = {iso['f1']:.4f}** ({fmt_cm(iso)}).
- **Local Outlier Factor:** Achieved **ROC-AUC = {lof['roc_auc']:.4f}**, **PR-AUC = {lof['pr_auc']:.4f}**, **Precision = {lof['precision']:.4f}**, **Recall = {lof['recall']:.4f}**, **F1 = {lof['f1']:.4f}** ({fmt_cm(lof)}).
- **XGBoost (SMOTE-Balanced):** Achieved **ROC-AUC = {xgb['roc_auc']:.4f}**, **PR-AUC = {xgb['pr_auc']:.4f}**, **Precision = {xgb['precision']:.4f}**, **Recall = {xgb['recall']:.4f}**, **F1 = {xgb['f1']:.4f}** ({fmt_cm(xgb)}).

### Insights or Next Steps
- **Threshold Tuning in Production:** In the Streamlit dashboard (`app.py`), adjust the XGBoost decision threshold or combine XGBoost probability with Isolation Forest anomaly scores to balance false-alarm review costs against missed fraud losses.
- **Zero-Day Anomaly Monitoring:** Keep Isolation Forest running alongside XGBoost in production to flag novel fraud patterns that diverge from historical labeled attacks.
    """

    # Update the final markdown cell with verified numbers while preserving all executed outputs!
    executed_nb.cells[-1]["source"] = grounded_summary.strip()
    nbf.write(executed_nb, NOTEBOOK_PATH)
    print("Notebook executed and Final Summary updated with exact verified metrics.")


if __name__ == "__main__":
    main()
