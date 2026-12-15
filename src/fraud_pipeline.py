"""Shared preprocessing, anomaly detection, classification, and evaluation utilities.

Provides a leak-free ML pipeline for the Kaggle Credit Card Fraud Detection dataset:
- Strict train/test splitting prior to scaling and SMOTE balancing
- Unsupervised anomaly detection via Isolation Forest and Local Outlier Factor
- Supervised gradient boosting classification via XGBoost
- Unified metric computation, plotting, and artifact persistence
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# Ensure matplotlib writes cache inside a writable local directory.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / ".matplotlib_cache"))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


def load_dataset(csv_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the credit card transactions dataset and normalize the target column."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python scripts/download_data.py` first."
        )
    df = pd.read_csv(path)
    if "Class" not in df.columns:
        raise ValueError("Expected target column 'Class' in dataset.")
    df["Class"] = df["Class"].astype(int)
    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return ordered predictor column names excluding the target column."""
    return [col for col in df.columns if col != "Class"]


def split_and_scale(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Split data stratifying on Class, then fit RobustScaler on training data only."""
    feature_cols = get_feature_columns(df)
    X = df[feature_cols].copy()
    y = df["Class"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    scale_cols = [col for col in ("Time", "Amount") if col in feature_cols]
    scaler = RobustScaler()
    if scale_cols:
        X_train = X_train.copy()
        X_test = X_test.copy()
        X_train[scale_cols] = scaler.fit_transform(X_train[scale_cols])
        X_test[scale_cols] = scaler.transform(X_test[scale_cols])

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "scale_cols": scale_cols,
        "feature_cols": feature_cols,
    }


def apply_smote(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sampling_strategy: float = 1.0,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Balance the training set with SMOTE without touching held-out test data."""
    smote = SMOTE(sampling_strategy=sampling_strategy, random_state=random_state)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    return X_resampled, y_resampled


def train_isolation_forest(
    X_train: pd.DataFrame,
    contamination: float,
    n_estimators: int = 200,
    random_state: int = 42,
) -> IsolationForest:
    """Fit an Isolation Forest anomaly detector on training features."""
    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples=256,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train)
    return model


def train_local_outlier_factor(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    contamination: float,
    max_fit_samples: int = 20000,
    n_neighbors: int = 20,
    random_state: int = 42,
) -> LocalOutlierFactor:
    """Fit a novelty-mode Local Outlier Factor detector on a normal training subset."""
    normal_X = X_train[y_train == 0]
    if len(normal_X) > max_fit_samples:
        normal_X = normal_X.sample(n=max_fit_samples, random_state=random_state)
    model = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        contamination=contamination,
        novelty=True,
        n_jobs=-1,
    )
    model.fit(np.asarray(normal_X))
    return model


def train_xgboost_classifier(
    X_train_bal: pd.DataFrame,
    y_train_bal: pd.Series,
    random_state: int = 42,
) -> XGBClassifier:
    """Train an XGBoost classifier with an internal validation split for early stopping."""
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_bal, y_train_bal, test_size=0.15, stratify=y_train_bal, random_state=random_state
    )
    model = XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.5,
        tree_method="hist",
        eval_metric="aucpr",
        early_stopping_rounds=25,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    return model


def score_anomaly_model(model: IsolationForest | LocalOutlierFactor, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return binary fraud predictions (1=fraud) and continuous anomaly scores (higher=more anomalous)."""
    X_in = np.asarray(X) if isinstance(model, LocalOutlierFactor) else X
    raw_pred = model.predict(X_in)
    y_pred = (raw_pred == -1).astype(int)
    # Negate decision_function so larger values indicate higher anomaly/fraud likelihood.
    scores = -model.decision_function(X_in)
    return y_pred, scores


def score_classifier(model: XGBClassifier, X: pd.DataFrame, threshold: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Return binary fraud predictions and positive-class probabilities for XGBoost."""
    probs = model.predict_proba(X)[:, 1]
    y_pred = (probs >= threshold).astype(int)
    return y_pred, probs


def evaluate_model(
    name: str,
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, Any]:
    """Compute classification, ROC, PR, and confusion matrix metrics for one model."""
    y_true_arr = np.asarray(y_true)
    cm = confusion_matrix(y_true_arr, y_pred)
    fpr, tpr, _ = roc_curve(y_true_arr, y_score)
    prec_curve, rec_curve, _ = precision_recall_curve(y_true_arr, y_score)

    return {
        "model": name,
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true_arr, y_score)),
        "pr_auc": float(average_precision_score(y_true_arr, y_score)),
        "confusion_matrix": cm.tolist(),
        "fpr": fpr,
        "tpr": tpr,
        "precision_curve": prec_curve,
        "recall_curve": rec_curve,
        "report": classification_report(y_true_arr, y_pred, output_dict=True, zero_division=0),
    }


def metrics_summary_df(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Format evaluation dictionaries into a clean comparison DataFrame."""
    rows = []
    for res in results:
        tn, fp, fn, tp = np.asarray(res["confusion_matrix"]).ravel()
        rows.append(
            {
                "Model": res["model"],
                "ROC-AUC": res["roc_auc"],
                "PR-AUC": res["pr_auc"],
                "Precision": res["precision"],
                "Recall": res["recall"],
                "F1-Score": res["f1"],
                "Accuracy": res["accuracy"],
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
            }
        )
    return pd.DataFrame(rows)


def plot_roc_and_pr_curves(results: list[dict[str, Any]], save_path: str | Path | None = None) -> plt.Figure:
    """Plot side-by-side ROC and Precision-Recall curves comparing all evaluated models."""
    colors = ["#2563eb", "#d97706", "#059669", "#7c3aed"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # ROC Curve
    ax_roc = axes[0]
    for idx, res in enumerate(results):
        color = colors[idx % len(colors)]
        ax_roc.plot(
            res["fpr"],
            res["tpr"],
            color=color,
            lw=2.2,
            label=f"{res['model']} (AUC = {res['roc_auc']:.4f})",
        )
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#64748b", lw=1.2, label="Random Baseline")
    ax_roc.set_title("ROC Curve Comparison", fontsize=13, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.legend(loc="lower right", frameon=True)
    ax_roc.grid(alpha=0.25)

    # Precision-Recall Curve
    ax_pr = axes[1]
    for idx, res in enumerate(results):
        color = colors[idx % len(colors)]
        ax_pr.plot(
            res["recall_curve"],
            res["precision_curve"],
            color=color,
            lw=2.2,
            label=f"{res['model']} (AP = {res['pr_auc']:.4f})",
        )
    ax_pr.set_title("Precision-Recall Curve Comparison", fontsize=13, fontweight="bold")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="lower left", frameon=True)
    ax_pr.grid(alpha=0.25)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_confusion_matrices(results: list[dict[str, Any]], save_path: str | Path | None = None) -> plt.Figure:
    """Plot confusion matrix heatmaps side by side for all evaluated models."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4.6))
    if n == 1:
        axes = [axes]

    cmaps = ["Blues", "Oranges", "Greens"]
    for idx, (ax, res) in enumerate(zip(axes, results)):
        cm = np.asarray(res["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap=cmaps[idx % len(cmaps)],
            cbar=False,
            xticklabels=["Legitimate (0)", "Fraud (1)"],
            yticklabels=["Legitimate (0)", "Fraud (1)"],
            ax=ax,
            annot_kws={"size": 11, "weight": "bold"},
        )
        ax.set_title(
            f"{res['model']}\nF1={res['f1']:.3f} | Recall={res['recall']:.3f}",
            fontsize=11.5,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def save_artifacts(
    artifacts_dir: str | Path,
    scaler: RobustScaler,
    scale_cols: list[str],
    feature_cols: list[str],
    iso_forest: IsolationForest,
    lof_model: LocalOutlierFactor,
    xgb_model: XGBClassifier,
    results: list[dict[str, Any]],
    X_test_raw: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Persist trained models, scaler, evaluation summary, and sample test cases for the UI."""
    out_dir = Path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(scaler, out_dir / "scaler.joblib")
    joblib.dump(iso_forest, out_dir / "isolation_forest.joblib")
    joblib.dump(lof_model, out_dir / "local_outlier_factor.joblib")
    joblib.dump(xgb_model, out_dir / "xgboost_model.joblib")

    # Save compact JSON-serializable evaluation curves and metrics for the dashboard.
    serializable_results = []
    for res in results:
        # Downsample curve arrays for lightweight UI plotting while preserving endpoints.
        fpr = np.asarray(res["fpr"])
        tpr = np.asarray(res["tpr"])
        prec = np.asarray(res["precision_curve"])
        rec = np.asarray(res["recall_curve"])

        roc_idx = np.unique(np.linspace(0, len(fpr) - 1, min(300, len(fpr)), dtype=int))
        pr_idx = np.unique(np.linspace(0, len(rec) - 1, min(300, len(rec)), dtype=int))

        serializable_results.append(
            {
                "model": res["model"],
                "accuracy": res["accuracy"],
                "precision": res["precision"],
                "recall": res["recall"],
                "f1": res["f1"],
                "roc_auc": res["roc_auc"],
                "pr_auc": res["pr_auc"],
                "confusion_matrix": res["confusion_matrix"],
                "fpr": fpr[roc_idx].tolist(),
                "tpr": tpr[roc_idx].tolist(),
                "precision_curve": prec[pr_idx].tolist(),
                "recall_curve": rec[pr_idx].tolist(),
            }
        )

    feature_importances = dict(
        sorted(
            zip(feature_cols, [float(v) for v in xgb_model.feature_importances_]),
            key=lambda item: item[1],
            reverse=True,
        )
    )

    metadata = {
        "feature_cols": feature_cols,
        "scale_cols": scale_cols,
        "results": serializable_results,
        "feature_importances": feature_importances,
        "test_size": int(len(y_test)),
        "test_fraud_count": int(y_test.sum()),
    }
    (out_dir / "evaluation_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Save 10 legitimate + 10 fraudulent raw test rows as instant presets in the UI.
    sample_df = X_test_raw.copy()
    sample_df["Class"] = y_test.values
    legit_samples = sample_df[sample_df["Class"] == 0].head(10)
    fraud_samples = sample_df[sample_df["Class"] == 1].head(10)
    pd.concat([fraud_samples, legit_samples], ignore_index=True).to_csv(
        out_dir / "sample_transactions.csv", index=False
    )


def load_artifacts(artifacts_dir: str | Path = DEFAULT_ARTIFACTS_DIR) -> dict[str, Any]:
    """Load persisted models, scaler, evaluation metadata, and sample transactions."""
    in_dir = Path(artifacts_dir)
    metadata = json.loads((in_dir / "evaluation_metadata.json").read_text(encoding="utf-8"))
    samples = pd.read_csv(in_dir / "sample_transactions.csv")
    return {
        "scaler": joblib.load(in_dir / "scaler.joblib"),
        "iso_forest": joblib.load(in_dir / "isolation_forest.joblib"),
        "lof_model": joblib.load(in_dir / "local_outlier_factor.joblib"),
        "xgb_model": joblib.load(in_dir / "xgboost_model.joblib"),
        "metadata": metadata,
        "samples": samples,
    }


def preprocess_single_or_batch(
    df_input: pd.DataFrame,
    scaler: RobustScaler,
    scale_cols: list[str],
    feature_cols: list[str],
) -> pd.DataFrame:
    """Align input DataFrame columns and apply the fitted RobustScaler."""
    df_aligned = df_input.copy()
    for col in feature_cols:
        if col not in df_aligned.columns:
            df_aligned[col] = 0.0
    df_aligned = df_aligned[feature_cols].astype(float)
    if scale_cols:
        df_aligned[scale_cols] = scaler.transform(df_aligned[scale_cols])
    return df_aligned
