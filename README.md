# Loan payback prediction

This repository (or the contained notebook) provides an end-to-end workflow for predicting loan payback / loan default. It covers data ingestion, exploratory data analysis (EDA), feature engineering, model training, validation, and exporting predictions for new applicants.

Files of interest
- `loan-payback-prediction.ipynb` — main notebook with EDA, preprocessing, model training, evaluation, and prediction export.
- `data/` — recommended local folder to store `train.csv`, `test.csv`, etc.
- `models/` — optional folder to save trained models (joblib/pickle).

Getting started (PowerShell)
1. Create and activate a virtual environment:
```powershell
cd C:\Users\palla\python_lib
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
```

2. Install required packages:
```powershell
pip install pandas numpy scikit-learn xgboost lightgbm matplotlib seaborn joblib jupyterlab
```

3. Run the notebook:
```powershell
jupyter lab
# or
jupyter notebook
```
Open `loan-payback-prediction.ipynb` and run the cells. The notebook expects CSVs under `data/` by default—update paths inside the notebook if you prefer another layout.

Data format & expected columns
- Typical columns the notebook expects (adjust to your dataset):
  - borrower_id (unique id)
  - loan_amount
  - term (months)
  - interest_rate
  - installment
  - annual_income
  - employment_length (years or category)
  - home_ownership
  - purpose
  - addr_state
  - dti (debt-to-income ratio)
  - earliest_credit_line / credit_history_length
  - total_accounts, open_accounts, delinquencies
  - loan_status (target: 0 = paid / 1 = default) or similar
- Place your CSVs in `data/train.csv` and `data/test.csv` (or adjust notebook paths).

Recommended preprocessing steps (in the notebook)
- Handle missing values:
  - Numerical: median or model-based imputation
  - Categorical: mode or "Unknown" category
- Encode categorical variables:
  - One-hot for low-cardinality features
  - Target / ordinal encoding for high-cardinality (use carefully to avoid leakage)
- Feature engineering:
  - Debt-to-income ratio (if not present)
  - Income bins, loan amount bins
  - Credit-age (current year - earliest_credit_line year)
  - Aggregates: open accounts / total accounts ratios
- Scaling:
  - Use StandardScaler or RobustScaler for skewed financial features
- Time-aware handling:
  - If data is temporal, use time-based splits for validation (train before test by date)

Modeling & evaluation
- Baseline models: Logistic Regression (calibrated), DecisionTree
- Strong models: RandomForest, XGBoost, LightGBM, CatBoost
- Use cross-validation and a hold-out validation set.
- Useful metrics:
  - ROC AUC, Precision-Recall AUC
  - Precision, Recall, F1-score at business thresholds
  - Confusion matrix and cost-sensitive expected loss
- Imbalanced target handling:
  - Use class weights, threshold tuning, or resampling (SMOTE/undersampling) as appropriate

Production & interpretability
- For explainability, use SHAP or permutation feature importance.
- Calibrate probability outputs if you need well-calibrated risk estimates (e.g., CalibratedClassifierCV or isotonic regression).
- Save models with joblib:
```python
import joblib
joblib.dump(best_model, "models/loan_model_v1.joblib")
```

Exporting predictions
- Notebook writes predictions to `predictions.csv` with columns:
  - `borrower_id`, `predicted_probability`, `predicted_label`
- Example CSV export:
```python
submission = pd.DataFrame({
    "borrower_id": test_df["borrower_id"],
    "predicted_probability": preds_proba[:, 1],
    "predicted_label": (preds_proba[:, 1] >= 0.5).astype(int)
})
submission.to_csv("predictions.csv", index=False)
```

Reproducibility & tips
- Fix random seeds for model training and CV.
- Pin package versions and include a `requirements.txt`:
```powershell
pip freeze > requirements.txt
```
- For time-series-like loan data use forward-chaining validation.

Common pitfalls
- Data leakage: do not use features that are only known after loan outcome.
- Label definitions: ensure `loan_status` or `default` mapping is correct and consistent.
- Temporal drift: model trained on older loans may not generalize to newer applicants.
