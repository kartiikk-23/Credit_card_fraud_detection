# Catch the Fraud - Part A (Machine Learning)

Credit-card fraud detection with a cost-based alert threshold (ULB dataset).

## Data
Download creditcard.csv from Kaggle (Credit Card Fraud Detection, ULB) and place it in data/.

## Run
python -m src.run_all
# or: python build_notebook.py && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 fraud_ml.ipynb

## Score new data
python predict.py new.csv scored.csv

## Results (test slice, 74 frauds)
XGBoost (scale_pos_weight) + Platt calibration. PR-AUC 0.798 (95% CI 0.709-0.877). At the cost-optimal threshold 0.707: precision 0.981, recall 0.703, money saved 3,521 (45.6%).
