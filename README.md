# Catch the Fraud: Credit Card Fraud Detection with a Cost-Based Alert Threshold

**Code Indrome (Avishkar / Rasayans, MNNIT Allahabad), Problem Statement 4, Medium level**
Data Science & Analytics Challenge: Machine Learning · SQL · Power BI

> One in ~600 transactions is fraud. Every alert costs analyst time and every missed fraud costs its Amount.
> This project builds a fraud detector and chooses its alert threshold from **costs, not accuracy**.

**Team:** `Code-Mistri` · `Kartik Joshi`, `Yash vardhan`, `Jiyendra Kumar`, `Vanshika Rani`

---

## 1. Headline results

Held-out **chronological test slice**: 56,746 transactions, 74 frauds. Review cost assumption: **10 currency units per alert**. A missed fraud costs its own Amount.

| Metric | Value |
|---|---|
| Final model | XGBoost (`scale_pos_weight`), single model, Platt-calibrated |
| **PR-AUC** (primary metric) | **0.798** (95% bootstrap CI 0.709 to 0.877) |
| ROC-AUC | 0.966 (95% CI 0.934 to 0.989) |
| Recall at 90% precision | 0.757 (95% CI 0.635 to 0.838), read off the test PR curve at score 0.346 (see note below) |
| Cost-optimal threshold (chosen on validation) | **0.707** |
| Alerts / TP / FP / FN / TN at 0.707 | 53 / 52 / 1 / 22 / 56,671 |
| Precision / recall at 0.707 | 0.981 / 0.703 |
| Fraud amount caught / missed | 4,051 / 3,676 |
| Cost without model → with model | 7,728 → 4,206 |
| **Money saved vs no model** | **3,521 (45.6%)** |
| Naive baseline (flag every Amount ≥ X, X tuned on validation) | −1,140 (−14.8%), i.e. it loses money |

Bootstrap: 2,000 stratified resamples (frauds and non-frauds resampled separately). All numbers come from `outputs/final_metrics.json`.

**Note on recall at 90% precision.** The problem statement asks for this metric, so it is reported. It is the maximum recall on the *test* precision-recall curve with precision ≥ 0.9, so 0.346 is an oracle operating point found on the test slice itself. It is not a deployable threshold. The deployable threshold is **0.707**, chosen on the validation slice and applied once to test.

### How to read this

- **Precision 0.98 / recall 0.70.** When the model raises an alert it is almost always right (1 false alarm in 53), but it stays quiet on about 30% of frauds. That is a deliberate trade-off: an alert costs 10, so the cost-optimal threshold only alerts when the model is very confident.
- **Why savings (45.6%) are lower than recall (70%).** Recall counts frauds, savings count money. The 22 missed frauds include three large ones (1,097, 996 and 634) that make up 74% of the missed amount. Most of those scored near zero, so they look legitimate in the anonymised feature space.
- **The caught frauds are small.** The median caught fraud is 1.8 and the median missed fraud is 10.2, so a single probability threshold ignores transaction value (see Limitations).

---

## 2. Approach

### Problem framing
The alert threshold is a business decision. We minimise
`total cost = (number of alerts × review cost) + (sum of Amount of missed frauds)`
on a validation slice, freeze it, and apply it **once** to the test slice.

### Pipeline (all steps in `src/steps.py`)

| Step | What is done | Why |
|---|---|---|
| 1. EDA | Class balance, Amount (fraud vs non-fraud), fraud by hour index `FLOOR(Time/3600)`, duplicates, feature correlations | Justifies every later choice |
| Duplicates | 1,081 exact duplicate rows dropped (19 were fraud) → 283,726 rows, 473 frauds. Dropped **before** splitting; first occurrence kept with its original `row_number` | A duplicate landing in both train and test lets the model memorise a scored row and inflates PR-AUC |
| 2. Split | Chronological, sorted by `Time`: 60% train / 20% validation / 20% test. Asserts check no overlap and train < validation < test in time | Fraud systems predict the future; a random split leaks future patterns into training |
| Features | V1..V28 as-is, `log1p(Amount)` (RobustScaler inside the pipeline), hour of day as `sin`/`cos` (computed from `Time`, so it is relative to the first transaction, not clock time). Raw `Time` dropped | Raw Time spans only 2 days and cannot generalise; cyclical hour keeps 23:00 close to 00:00 |
| Outliers | **Kept**, not removed or clipped | 96.8% of frauds have at least one extreme V value, so outliers carry the signal. Large amounts are real purchases. Tree models are insensitive to them |
| 3. Baselines | Logistic Regression (`class_weight='balanced'`), Isolation Forest (unsupervised, scored against `Class`) | Show that supervised models earn their place |
| 4. Stronger models | Random Forest (class weights), XGBoost (`scale_pos_weight`), LightGBM (SMOTE), Random Forest (random undersampling). 5-fold `StratifiedKFold` on train only | Compares imbalance strategies. Every resampler sits **inside** an imblearn `Pipeline`, so only training folds are resampled |
| Tuning | `RandomizedSearchCV` (scoring = average precision, 5-fold stratified, 6 candidates per model, for the four tree-based models; Logistic Regression and Isolation Forest are not tuned) on train only. For speed the search uses all frauds but only 25% of non-frauds; CV comparison and final fits use the full training set | Cheaper than grid search at similar quality |
| Model selection | By **cross-validated PR-AUC on train only** | The test slice is never used to choose |
| 4b. Ensemble and calibration | Soft-vote of the two best models was tried and **rejected** (validation PR-AUC 0.7785 vs 0.7801 for the best single model). Platt scaling chosen over raw / isotonic by out-of-fold validation log-loss | Calibrated probabilities matter because the cost threshold treats the score as a probability |
| 6a. Threshold | Sweep thresholds on the validation slice, take the cost minimiser (0.707), then freeze it | Answers the business question directly |
| 5. Test evaluation | PR-AUC, ROC-AUC, recall at 90% precision, stratified bootstrap 95% CIs, all models side by side (report only), random-split robustness check | Accuracy is meaningless at 0.17% prevalence; PR-AUC is honest for rare classes |
| 6b. Cost on test | Threshold applied once; TP/FP/FN/TN, amounts caught/missed, money saved; sensitivity over review cost 1/5/10/25/50 (threshold re-optimised on validation each time); naive Amount rule and "flag everything" baselines | Shows the model adds value and how robust that is to the cost assumption |
| 7. Plots | PR curves, ROC, confusion matrix, score distribution, feature importance, SHAP | Interpretation |
| 8. Exports | Test predictions, threshold sweep, model comparison, metrics JSON, serialised model | Feed SQL and Power BI, and `predict.py` |

### Model explanation
SHAP on the final model shows V4, V14 and V12 dominate (together 28% of total attribution). V1..V28 are anonymised PCA components, so their business meaning is hidden. `log1p_Amount` ranks 7th of 31 and the hour-of-day features rank 30th and 31st, so time of day adds almost nothing. Details: `outputs/14_shap_summary.png`, `outputs/shap_mean_abs.csv`.

---

## 3. Repository layout

```
.
├── data/
│   └── creditcard.csv          # NOT in the repo (150 MB). Download it, see Section 4
├── src/
│   ├── __init__.py
│   ├── config.py               # seed, review cost, paths, hyperparameter-search settings
│   ├── data.py                 # loading, de-duplication, features, chronological split
│   ├── models.py               # model zoo, imbalance strategies, tuning
│   ├── scorer.py               # serialisable final scorer (soft vote + calibration)
│   ├── evaluate.py             # metrics, stratified bootstrap, cost model, threshold search
│   ├── steps.py                # pipeline steps 1 to 8
│   └── run_all.py              # runs the whole pipeline
├── outputs/                    # figures, CSVs, final_metrics.json (generated)
├── models/
│   └── final_model.joblib      # trained scorer + threshold (generated)
├── build_notebook.py           # builds fraud_ml.ipynb
├── fraud_ml.ipynb              # executed notebook with commentary
├── make_synthetic.py           # synthetic data for smoke-testing the code only
├── predict.py                  # score a new CSV
├── requirements.txt
└── README.md
```

---

## 4. How to run

### Setup
```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```
Developed and run on Python 3.14 (Windows). Older Python versions should work but are untested.

### Data
Download `creditcard.csv` (ULB Credit Card Fraud Detection, 284,807 rows) from Kaggle or the Zenodo copy and place it at `data/creditcard.csv`. To use another location, set the environment variable `CC_CSV`.

### Run the pipeline
Run from the project root (not from inside `src/`):

```bash
# Option A: plain script, steps 1 to 8 in order
python -m src.run_all

# Option B: notebook with commentary
python build_notebook.py
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 fraud_ml.ipynb
```
Use one of the two. Do not run `python src/run_all.py` (the package uses relative imports). The tuning and bootstrap steps are slow, so expect a long run.

### Smoke test on synthetic data (optional)
```bash
python make_synthetic.py data/synthetic.csv 60000
CC_CSV=data/synthetic.csv TUNE_N_ITER=2 N_BOOT=200 python -m src.run_all
```
On Windows PowerShell: `$env:CC_CSV="data/synthetic.csv"; $env:TUNE_N_ITER="2"; $env:N_BOOT="200"; python -m src.run_all`. The synthetic file is random data for checking that the code runs. Its numbers mean nothing.

### Score new transactions
```bash
python predict.py new.csv scored.csv
```
The input needs `Time`, `Amount` and `V1..V28`. The output adds `score` and `alert` (1 if score ≥ the saved threshold).

### Settings (environment variables, defaults in `src/config.py`)

| Variable | Default | Meaning |
|---|---|---|
| `CC_CSV` | `data/creditcard.csv` | Input data path |
| `REVIEW_COST` | 10 | Cost per alert (currency units) |
| `TUNE_N_ITER` | 6 | Random-search candidates per model |
| `N_BOOT` | 2000 | Bootstrap resamples |
| `OUT_DIR` / `MODEL_DIR` | `outputs/` / `models/` | Output folders |

The seed is **42** everywhere. The reported results come from the default settings (`TUNE_N_ITER=6`, `N_BOOT=2000`).

---

## 5. Outputs

| File | Content |
|---|---|
| `outputs/final_metrics.json` | All headline metrics, CIs, threshold, cost report, duplicate report |
| `outputs/cc_pred.csv` | Test predictions: `row_number, Time, Amount, Class, score` |
| `outputs/threshold_sweep.csv` | Alerts, TP, FP, FN, precision, recall and net savings for thresholds 0.01 to 0.99 |
| `outputs/model_comparison.csv`, `cv_comparison.csv` | Test and cross-validation scores for every model |
| `outputs/sensitivity_review_cost.csv` | Optimal threshold and savings for review cost 1/5/10/25/50, plus the naive rule |
| `outputs/strategy_comparison_test.csv` | Model vs naive Amount rule vs flag-everything |
| `outputs/duplicates_report.json` | Duplicate counts before and after |
| `outputs/split_robustness.csv` | Best single model on the chronological test slice vs a stratified random 80/20 split |
| `outputs/calibration_comparison_val.csv` | Raw vs Platt vs isotonic, out-of-fold validation log-loss and PR-AUC |
| `outputs/cost_vs_threshold_val.csv` | Validation cost curve used to choose the threshold |
| `outputs/tuning_results.json` | Best hyperparameters found per tuned model |
| `outputs/amount_summary_by_class.csv`, `fraud_by_hour_index.csv`, `feature_class_correlation.csv`, `split_summary.csv` | EDA and split tables |
| `outputs/feature_importance.csv`, `shap_mean_abs.csv` | Model explanation |
| `outputs/*.png` (01–05, 07–14) | 01 class balance, 02 Amount distribution, 03 fraud by hour, 04 correlations, 05 top-feature distributions, 07 cost vs threshold (validation), 08 review-cost sensitivity, 09 PR curves, 10 ROC, 11 confusion matrix, 12 score distribution, 13 feature importance, 14 SHAP |

**`row_number` in `cc_pred.csv` is the 1-based row position in the original `creditcard.csv`**, so it joins to table `cc` in SQL (loaded with the same row order).

---

## 6. Part B: SQL

Status: `<to be added>`

Planned location: `sql/` (tables `cc` and `cc_pred`, hour index `FLOOR(Time / 3600)`). The eight required queries:

1. Transaction count, fraud count, fraud rate, total fraud amount
2. Fraud per hour index with a 3-hour moving average
3. Amount bands (0–10, 10–50, 50–200, 200–1000, >1000)
4. `NTILE(10)` deciles of Amount with fraud rate
5. Five V columns with the largest absolute difference in mean between fraud and non-fraud
6. Duplicate check with `GROUP BY Time, Amount, V1 HAVING COUNT(*) > 1`
7. Threshold sweep 0.1 to 0.9 on `cc_pred` (alerts, TP, FP, missed, precision, recall)
8. Query 7 extended with net savings

## 7. Part C: Power BI dashboard

Status: `<to be added>`

Planned location: `powerbi/`. Required pages: fraud overview (KPIs, fraud by hour index, fraud rate by amount band) and alert operations (threshold and review-cost what-if parameters, alerts / TP / FP / missed / precision / recall / net-savings measures, confusion-matrix visual, net-savings line chart across thresholds).

---

## 8. Assumptions and limitations

- **Review cost of 10 is an assumption.** The sensitivity table (`sensitivity_review_cost.csv`) shows how the threshold and savings change from 1 to 50.
- **Caught frauds are treated as fully recovered.** Chargeback fees, customer friction from false alerts and follow-up fraud are ignored.
- **Only 74 frauds in the test slice**, so confidence intervals are wide. Money saved is noisier still, because three large missed frauds hold 74% of the missed value. Differences between the stronger models (a few PR-AUC points) are within these intervals, which is why the model was chosen on cross-validated PR-AUC and not on test results.
- **A single probability threshold ignores transaction value.** The median caught fraud is only 1.8, below the review cost, while large frauds with near-zero scores are missed. An amount-aware rule (alert when `probability × Amount ≥ review cost`), tuned on the validation slice, is the natural next improvement. It is **not** implemented here.
- **Single chronological split over two days of data** (September 2013, European cardholders). Treat results as indicative of, not equal to, future performance.
- **V1..V28 are anonymised PCA components**, so feature explanations stay at the level of "which component", not business meaning.

---

## 9. Data

ULB Credit Card Fraud Detection: 284,807 transactions by European cardholders over two days in September 2013, 492 frauds (0.172%). Columns: `Time`, `V1`..`V28` (PCA components), `Amount`, `Class` (1 = fraud). The dataset is not included in this repository because of its size.
