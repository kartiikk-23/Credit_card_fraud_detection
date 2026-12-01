"""Builds fraud_ml.ipynb (thin cells calling src/steps.py, with markdown for every decision).
python build_notebook.py && jupyter nbconvert --to notebook --execute --inplace fraud_ml.ipynb"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md = lambda t: nb.cells.append(nbf.v4.new_markdown_cell(t))
code = lambda t: nb.cells.append(nbf.v4.new_code_cell(t))

md("""# Catch the Fraud - Part A (Machine Learning)
Card-issuer fraud team scenario: every alert costs analyst time, every missed fraud costs its **Amount**. The alert threshold is chosen from **cost**, not accuracy.

**Rules followed:** seed 42 everywhere; primary metric PR-AUC (no accuracy anywhere); scaling/resampling only inside pipelines/CV folds; validation slice used only for ensemble/calibration/threshold decisions; test slice used only for final reporting.

Place `creditcard.csv` in `data/` (or set env var `CC_CSV`). All code lives in `src/steps.py`; this notebook runs the same steps with commentary.""")
code("""import sys, os
sys.path.insert(0, os.path.abspath('.'))
from src import steps as st, config as C
print('seed', C.SEED, '| review cost per alert (change in src/config.py):', C.REVIEW_COST)
S = {}""")

md("""## Step 1 - EDA
Imbalance, Amount (fraud vs non-fraud), fraud rate by hour index `FLOOR(Time/3600)`, duplicates, correlations.

**Duplicate decision:** exact duplicate rows are **dropped before splitting**. A duplicate that lands in train *and* test lets the model memorise a row it is then scored on, which inflates PR-AUC; it also double-counts a transaction in the fraud/cost figures. We keep the first occurrence and its original row number so exports still join to the original CSV. The count removed, and how many were fraud, is printed below.""")
code("S = st.step1_eda(S)")

md("""## Step 2 - Chronological split
Sorted by `Time`: first 60% train, next 20% validation, last 20% test. Fraud trains on the past and predicts the future, so a time-aware split is the realistic estimate (random splits mix future patterns into training).
Features: V1..V28, `log1p(Amount)` (RobustScaler inside the pipeline) and **hour-of-day as sin/cos**. Raw `Time` is *not* used: it is monotone over only 2 days and cannot generalise.
Asserts check no index overlap and train < validation < test in time.""")
code("S = st.step2_split(S)\nS['split_table']")

md("""## Steps 3-4 - Baselines and stronger models (5-fold StratifiedKFold on TRAIN only)
| Model | Imbalance strategy |
|---|---|
| Logistic Regression (scaled, baseline) | `class_weight='balanced'` |
| Isolation Forest (baseline, unsupervised) | none; score = -`score_samples` (higher = more anomalous) |
| Random Forest | `class_weight='balanced_subsample'` |
| XGBoost | `scale_pos_weight` = neg/pos |
| LightGBM | SMOTE (inside imblearn Pipeline, so only training folds are oversampled) |
| Random Forest | RandomUnderSampler (inside the Pipeline) |

Light tuning: `RandomizedSearchCV(scoring='average_precision', 5-fold stratified)` on train only. **For speed the tuning search uses all frauds but only 25% of non-frauds** (documented subsampling); the CV comparison table and final fits use the full training set.
Final model is selected by **CV PR-AUC only**.""")
code("S = st.step3_4_models(S)\nS['cv'].round(4)")

md("""## Step 4b - Ensemble and calibration (validation slice)
Take the best two models by CV PR-AUC, soft-vote (average probabilities) and keep the ensemble only if it beats the best single model on **validation** PR-AUC. Then compare raw / Platt / isotonic probabilities by **out-of-fold validation log-loss** (so the calibrator is not graded on data it was fitted on) and keep the best. Calibrated probabilities matter because the cost-based threshold treats the score as a probability. Models are fitted on train only (validation stays untouched by fitting).""")
code("S = st.step4b_select(S)\nS['val_choice']")

md("""## Step 6a - Cost-based threshold (validation only)
Assumptions: review cost per alert = `REVIEW_COST` (default 10 currency units); a missed fraud costs its own Amount; a caught fraud saves its Amount.
`total cost = alerts x review_cost + sum(Amount of missed frauds)`. We sweep thresholds on the validation slice and take the minimiser. It is then fixed.""")
code("S = st.step6_threshold(S)")

md("""## Step 5 - Test evaluation (test slice scored here for the first time)
PR-AUC, ROC-AUC, recall at 90% precision (max recall on the PR curve with precision >= 0.9, with its threshold; reported as not achievable if it is not), stratified bootstrap 95% CI (2000 resamples), all models side by side (report only), plus the random-split robustness check.""")
code("S = st.step5_test(S)")

md("""## Step 6b - Apply the fixed threshold once to the test set, sensitivity, naive baseline
Reports alerts, TP/FP/FN/TN, precision, recall, fraud amount caught/missed, cost with and without the model, money saved (absolute and %). Sensitivity over review cost 1/5/10/25/50 re-optimises the threshold on validation each time. The naive rule flags every transaction with Amount >= X (X also tuned on validation).""")
code("S = st.step6b_test_cost(S)")

md("## Step 7 - Plots (PR curves, confusion matrix, ROC, importance, SHAP, score distribution)")
code("S = st.step7_plots(S)")
md("Interpretation of the top features is generated from the SHAP values and printed above; it is also stored in `outputs/final_metrics.json`.")

md("## Step 8 - Exports\n`outputs/cc_pred.csv` (row_number is the **1-based** row position in the original `creditcard.csv`, so it joins to table `cc` after de-duplication), `threshold_sweep.csv`, `model_comparison.csv`, `final_metrics.json`, and `models/final_model.joblib` (use `predict.py`).")
code("S = st.step8_exports(S)\nst.checklist()")

nbf.write(nb, "fraud_ml.ipynb")
print("wrote fraud_ml.ipynb")
