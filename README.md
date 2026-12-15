# Credit Card Fraud Detection

End-to-end anomaly detection and supervised classification pipeline for identifying fraudulent credit card transactions using **Scikit-Learn**, **XGBoost**, **Imbalanced-Learn (SMOTE)**, **Pandas**, **Jupyter Notebook**, and **Streamlit**.

## Project Structure

- `data/creditcard.csv` — Kaggle / ULB Credit Card Fraud dataset (284,807 transactions, 492 frauds)
- `src/fraud_pipeline.py` — Leak-free preprocessing (`RobustScaler`, `SMOTE` on training split only), Isolation Forest, Local Outlier Factor, XGBoost, ROC/PR & confusion matrix plotting, and model artifact persistence
- `notebooks/credit_card_fraud_detection.ipynb` — Full exploratory analysis, model training, ROC/PR comparison, and confusion matrices with narrative analysis
- `app.py` — Interactive Streamlit dashboard for single-transaction scoring, batch CSV screening, and model evaluation charts
- `artifacts/` — Saved trained models (`*.joblib`), `evaluation_metadata.json`, `sample_transactions.csv`, `roc_pr_curves.png`, and `confusion_matrices.png`
- `scripts/download_data.py` — Fetches and caches `data/creditcard.csv`
- `scripts/build_and_run_notebook.py` — Programmatically builds and executes the Jupyter notebook

## Setup & Usage

```powershell
# 1. Activate or use the local virtual environment
.\.venv\Scripts\python.exe scripts\download_data.py

# 2. Execute the Jupyter notebook and export model artifacts
.\.venv\Scripts\python.exe scripts\build_and_run_notebook.py

# 3. Launch the Streamlit web dashboard
.\.venv\Scripts\streamlit.exe run app.py
```
