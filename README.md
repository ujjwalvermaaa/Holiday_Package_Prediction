# Holiday Package Prediction

## Overview
- Predicts whether a customer will purchase a holiday package using tabular features.
- Primary artifact: XgboostBoost Classification Implementation.ipynb
- Dataset: Travel.csv (included).

## What’s Inside
- Data exploration and preprocessing.
- XGBoost classifier training and evaluation (ROC AUC, confusion matrix, etc.).
- Model interpretation via feature importance.

## Setup
```bash
cd Holiday_Package_Prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter
```

## Run the Notebook
```bash
jupyter notebook "XgboostBoost Classification Implementation.ipynb"
```
- Ensure the notebook’s data loading cell points to `Travel.csv` in this folder.

## Typical Workflow
1. Load Travel.csv and review target distribution.
2. Split train/test and handle categorical encoding.
3. Train XGBoost with reasonable defaults.
4. Evaluate with ROC AUC, precision/recall, and confusion matrix.
5. Tune hyperparameters (e.g., max_depth, learning_rate, n_estimators) as needed.

## Outputs
- auc.png — saved ROC curve from the notebook.
- Printed metrics and plots embedded directly in the notebook.

## Tips
- For reproducibility, set random_state and use stratified splits.
- Watch for class imbalance; consider scale_pos_weight or sampling if needed.

