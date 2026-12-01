"""Model zoo. Every resampler lives INSIDE an imblearn Pipeline so it only ever sees training folds."""
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import RobustScaler, StandardScaler
from xgboost import XGBClassifier
from .config import SEED, CV_FOLDS, TUNE_N_ITER, TUNE_NEG_FRAC


def prep():
    """RobustScaler on log1p(Amount); V1..V28 (already PCA-scaled) and hour sin/cos pass through. Fitted inside the pipeline."""
    ct = ColumnTransformer([("amt", RobustScaler(), ["log1p_Amount"])], remainder="passthrough", verbose_feature_names_out=False)
    return ct.set_output(transform="pandas")


def build_models(spw):
    """spw = n_negative / n_positive in the training set (for scale_pos_weight)."""
    M = {}
    M["LogReg (class_weight)"] = Pipeline([("prep", prep()), ("sc", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", C=0.1, max_iter=2000, random_state=SEED))])
    M["RandomForest (class_weight)"] = Pipeline([("prep", prep()),
        ("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", min_samples_leaf=2,
                                       n_jobs=-1, random_state=SEED))])
    M["XGBoost (scale_pos_weight)"] = Pipeline([("prep", prep()),
        ("clf", XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                              scale_pos_weight=spw, eval_metric="aucpr", tree_method="hist", n_jobs=-1, random_state=SEED))])
    M["LightGBM (SMOTE)"] = Pipeline([("prep", prep()), ("smote", SMOTE(sampling_strategy=0.1, random_state=SEED)),
        ("clf", LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, n_jobs=-1, random_state=SEED, verbose=-1))])
    M["RandomForest (undersample)"] = Pipeline([("prep", prep()), ("rus", RandomUnderSampler(sampling_strategy=0.1, random_state=SEED)),
        ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=SEED))])
    return M


SEARCH_SPACES = {
    "RandomForest (class_weight)": {"clf__max_depth": [8, 12, 16, None], "clf__min_samples_leaf": randint(1, 6),
                                    "clf__max_features": ["sqrt", 0.3]},
    "XGBoost (scale_pos_weight)": {"clf__max_depth": randint(3, 8), "clf__learning_rate": loguniform(0.02, 0.2),
                                   "clf__n_estimators": randint(150, 450), "clf__subsample": uniform(0.6, 0.4),
                                   "clf__colsample_bytree": uniform(0.5, 0.5), "clf__min_child_weight": randint(1, 8)},
    "LightGBM (SMOTE)": {"clf__num_leaves": randint(15, 64), "clf__learning_rate": loguniform(0.02, 0.2),
                         "clf__n_estimators": randint(150, 450), "clf__min_child_samples": randint(10, 60),
                         "clf__colsample_bytree": uniform(0.5, 0.5)},
    "RandomForest (undersample)": {"clf__max_depth": [6, 10, 14, None], "clf__min_samples_leaf": randint(1, 6),
                                   "rus__sampling_strategy": [0.05, 0.1, 0.2]},
}


def tune(name, pipe, X, y):
    """RandomizedSearchCV (scoring=average_precision, 5-fold stratified) on TRAIN only.
    For speed the search sees all frauds but only TUNE_NEG_FRAC of the non-frauds (documented subsampling)."""
    if name not in SEARCH_SPACES:
        return pipe, None
    rng = np.random.default_rng(SEED)
    keep = (y.values == 1) | (rng.random(len(y)) < TUNE_NEG_FRAC)
    cv = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=SEED)
    rs = RandomizedSearchCV(pipe, SEARCH_SPACES[name], n_iter=TUNE_N_ITER, scoring="average_precision", cv=cv,
                            random_state=SEED, n_jobs=1, refit=False, error_score="raise")
    rs.fit(X[keep], y[keep])
    bp = {k: (v.item() if hasattr(v, "item") else v) for k, v in rs.best_params_.items()}
    return pipe.set_params(**bp), {"best_params": bp, "tune_cv_pr_auc": float(rs.best_score_)}


def iforest():
    return Pipeline([("prep", prep()),
                     ("clf", IsolationForest(n_estimators=300, contamination="auto", random_state=SEED, n_jobs=-1))])


def iforest_score(pipe, X):
    """Higher = more anomalous (sign of sklearn's score_samples flipped)."""
    return -pipe.named_steps["clf"].score_samples(pipe.named_steps["prep"].transform(X))
