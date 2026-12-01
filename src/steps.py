"""Pipeline steps 1-8. Each step takes/returns a shared state dict `S`, so the notebook and run_all.py use identical code."""
import json
import warnings

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import log_loss, precision_recall_curve, roc_curve, average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from . import config as C
from .data import chrono_split, drop_duplicates, load_raw, make_features
from .evaluate import (best_amount_rule, best_threshold, confusion_at, cost_curve, cost_report, metrics,
                       recall_at_precision, stratified_bootstrap)
from .models import build_models, iforest, iforest_score, tune
from .scorer import FinalScorer, apply_calibrator, fit_calibrator

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
OUT = C.OUT


def savefig(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=130)
    plt.close()
    try:  # show inline when running inside Jupyter
        from IPython import get_ipython
        if get_ipython() is not None and get_ipython().__class__.__name__ == "ZMQInteractiveShell":
            from IPython.display import Image, display
            display(Image(filename=str(OUT / name)))
    except Exception:
        pass


def jdump(obj, name):
    with open(OUT / name, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


# ============================== STEP 1: EDA ==============================
def step1_eda(S):
    raw = load_raw()
    S["raw"] = raw
    n, nf = len(raw), int(raw["Class"].sum())
    S["eda"] = {"rows": n, "frauds": nf, "fraud_pct": 100 * nf / n}
    print(f"rows={n:,} frauds={nf} ({100*nf/n:.3f}%)  -> about 1 in {n//nf}")

    # class balance
    vc = raw["Class"].value_counts().sort_index()
    ax = sns.barplot(x=["Non-fraud (0)", "Fraud (1)"], y=vc.values)
    ax.set_yscale("log"); ax.set_ylabel("count (log scale)"); ax.set_title("Class imbalance")
    for i, v in enumerate(vc.values):
        ax.text(i, v, f"{v:,}\n({100*v/n:.3f}%)", ha="center", va="bottom")
    savefig("01_class_balance.png")

    # amount distribution
    summ = raw.groupby("Class")["Amount"].describe(percentiles=[.5, .9, .99])
    summ.to_csv(OUT / "amount_summary_by_class.csv"); print(summ.round(2))
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    for c, col in [(0, "tab:blue"), (1, "tab:red")]:
        sns.histplot(np.log10(raw.loc[raw.Class == c, "Amount"] + 1), bins=50, stat="density", common_norm=False,
                     color=col, alpha=.45, label=f"Class {c}", ax=ax[0])
        sns.kdeplot(np.log10(raw.loc[raw.Class == c, "Amount"] + 1), color=col, ax=ax[1], label=f"Class {c}")
    ax[0].set_xlabel("log10(Amount+1)"); ax[0].set_title("Amount histogram (log scale)"); ax[0].legend()
    ax[1].set_xlabel("log10(Amount+1)"); ax[1].set_title("Amount KDE (log scale)"); ax[1].legend()
    sns.boxplot(data=raw, x="Class", y="Amount", ax=ax[2]); ax[2].set_yscale("log"); ax[2].set_title("Amount boxplot (log y)")
    savefig("02_amount_distribution.png")

    # time analysis
    h = raw.assign(hour_idx=np.floor(raw["Time"] / 3600).astype(int)).groupby("hour_idx")["Class"].agg(["count", "sum", "mean"])
    h.columns = ["transactions", "frauds", "fraud_rate"]; h.to_csv(OUT / "fraud_by_hour_index.csv")
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.bar(h.index, h["frauds"], color="tab:red", alpha=.6, label="fraud count")
    ax2 = ax.twinx(); ax2.plot(h.index, 100 * h["fraud_rate"], "k-o", ms=3, label="fraud rate %")
    ax.set_xlabel("hour index = FLOOR(Time/3600)"); ax.set_ylabel("frauds"); ax2.set_ylabel("fraud rate (%)")
    ax.set_title("Fraud by hour index (0-47)"); ax2.grid(False)
    savefig("03_fraud_by_hour.png")

    # duplicates
    dd, info = drop_duplicates(raw)
    S["dedup"] = info; S["df"] = dd
    print("Duplicates:", info)
    jdump(info, "duplicates_report.json")

    # V correlation + distributions (on de-duplicated data)
    corr = dd[C.V_COLS + ["Amount"]].corrwith(dd["Class"]).sort_values()
    corr.to_csv(OUT / "feature_class_correlation.csv", header=["corr_with_class"])
    plt.figure(figsize=(7, 8)); corr.plot.barh(color=np.where(corr > 0, "tab:red", "tab:blue"))
    plt.title("Correlation of features with Class"); savefig("04_v_correlation.png")
    top = corr.abs().sort_values(ascending=False).index[:6]
    fig, axs = plt.subplots(2, 3, figsize=(15, 7))
    for a, col in zip(axs.ravel(), top):
        for c, colr in [(0, "tab:blue"), (1, "tab:red")]:
            sns.kdeplot(dd.loc[dd.Class == c, col], ax=a, color=colr, label=f"Class {c}", common_norm=False, warn_singular=False)
        a.set_title(col); a.legend()
    savefig("05_v_distributions.png")
    return S


# ============================== STEP 2: SPLIT ==============================
def step2_split(S):
    tr, va, te = chrono_split(S["df"])
    # --- quality checks ---
    assert not (set(tr.row_number) & set(va.row_number)) and not (set(tr.row_number) & set(te.row_number)) \
        and not (set(va.row_number) & set(te.row_number)), "index overlap between splits"
    assert tr.Time.max() <= va.Time.min() and va.Time.max() <= te.Time.min(), "splits are not chronological"
    rows = [{"slice": n, "rows": len(d), "frauds": int(d.Class.sum()), "fraud_pct": 100 * d.Class.mean(),
             "time_min": d.Time.min(), "time_max": d.Time.max()} for n, d in [("train", tr), ("validation", va), ("test", te)]]
    tab = pd.DataFrame(rows); tab.to_csv(OUT / "split_summary.csv", index=False); print(tab.round(3).to_string(index=False))
    S.update(tr=tr, va=va, te=te, split_table=tab)
    for k, d in [("tr", tr), ("va", va), ("te", te)]:
        S["X" + k], S["y" + k] = make_features(d), d["Class"].reset_index(drop=True)
        S["X" + k] = S["X" + k].reset_index(drop=True)
    print("OK: no overlap; train times <= val times <= test times")
    return S


# ============================== STEPS 3-4: MODELS (CV on train only) ==============================
def _cv_scores(pipe, X, y, scorer=None):
    skf = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.SEED)
    ap, roc = [], []
    from sklearn.metrics import roc_auc_score
    for a, b in skf.split(X, y):
        m = clone(pipe).fit(X.iloc[a], y.iloc[a])
        s = scorer(m, X.iloc[b]) if scorer else m.predict_proba(X.iloc[b])[:, 1]
        ap.append(average_precision_score(y.iloc[b], s)); roc.append(roc_auc_score(y.iloc[b], s))
    return np.array(ap), np.array(roc)


def step3_4_models(S):
    X, y = S["Xtr"], S["ytr"]
    spw = (y == 0).sum() / (y == 1).sum()
    models = build_models(spw)
    S["tuning"], rows, fitted = {}, [], {}
    for name, pipe in models.items():
        print(f"== {name}")
        pipe, tinfo = tune(name, pipe, X, y)
        if tinfo:
            S["tuning"][name] = tinfo; print("   tuned:", tinfo["best_params"], f"(tune PR-AUC {tinfo['tune_cv_pr_auc']:.3f})")
        ap, roc = _cv_scores(pipe, X, y)
        rows.append({"model": name, "type": "supervised", "cv_pr_auc_mean": ap.mean(), "cv_pr_auc_std": ap.std(),
                     "cv_roc_auc_mean": roc.mean(), "cv_roc_auc_std": roc.std()})
        print(f"   CV PR-AUC {ap.mean():.4f} +/- {ap.std():.4f} | ROC-AUC {roc.mean():.4f}")
        fitted[name] = clone(pipe).fit(X, y)
    # Isolation Forest (unsupervised; labels only used for scoring)
    name = "IsolationForest (unsupervised)"
    ap, roc = _cv_scores(iforest(), X, y, scorer=iforest_score)
    rows.append({"model": name, "type": "unsupervised", "cv_pr_auc_mean": ap.mean(), "cv_pr_auc_std": ap.std(),
                 "cv_roc_auc_mean": roc.mean(), "cv_roc_auc_std": roc.std()})
    print(f"== {name}\n   CV PR-AUC {ap.mean():.4f} +/- {ap.std():.4f} | ROC-AUC {roc.mean():.4f}")
    fitted[name] = iforest().fit(X)
    cv = pd.DataFrame(rows).sort_values("cv_pr_auc_mean", ascending=False).reset_index(drop=True)
    cv.to_csv(OUT / "cv_comparison.csv", index=False)
    S["cv"], S["fitted"] = cv, fitted
    jdump(S["tuning"], "tuning_results.json")
    return S


def _score(name, m, X):
    return iforest_score(m, X) if name.startswith("IsolationForest") else m.predict_proba(X)[:, 1]


# ============================== STEP 4b: SELECTION / ENSEMBLE / CALIBRATION (validation) ==============================
def step4b_select(S):
    cv, fitted, Xva, yva = S["cv"], S["fitted"], S["Xva"], S["yva"]
    sup = cv[cv.type == "supervised"]
    best, second = sup.model.iloc[0], sup.model.iloc[1]          # selection by CV PR-AUC ONLY
    S["best_single"], S["second"] = best, second
    print(f"Best single model by CV PR-AUC: {best} | second: {second}")
    val_raw = {m: fitted[m].predict_proba(Xva)[:, 1] for m in sup.model}
    ens_raw = (val_raw[best] + val_raw[second]) / 2               # soft voting
    ap_single, ap_ens = average_precision_score(yva, val_raw[best]), average_precision_score(yva, ens_raw)
    use_ens = ap_ens > ap_single
    raw = ens_raw if use_ens else val_raw[best]
    base_names = [best, second] if use_ens else [best]
    print(f"Validation PR-AUC: single={ap_single:.4f} ensemble={ap_ens:.4f} -> keep {'ENSEMBLE' if use_ens else 'SINGLE'}")

    # calibration compared out-of-fold on the validation slice (no in-sample flattery), final calibrator fitted on all of it
    skf = StratifiedKFold(5, shuffle=True, random_state=C.SEED)
    calib_rows, oof = [], {"raw": raw}
    for kind in ["platt", "isotonic"]:
        o = np.zeros(len(raw))
        for a, b in skf.split(raw.reshape(-1, 1), yva):
            o[b] = apply_calibrator(fit_calibrator(raw[a], yva.iloc[a], kind), kind, raw[b])
        oof[kind] = o
    for kind, o in oof.items():
        calib_rows.append({"variant": kind, "val_log_loss": log_loss(yva, np.clip(o, 1e-6, 1 - 1e-6)),
                           "val_pr_auc": average_precision_score(yva, o)})
    ct = pd.DataFrame(calib_rows); ct.to_csv(OUT / "calibration_comparison_val.csv", index=False); print(ct.round(5))
    kind = ct.sort_values("val_log_loss").variant.iloc[0]
    print("Calibration kept (lowest validation log-loss, out-of-fold):", kind)
    cal = fit_calibrator(raw, yva, kind)
    S["scorer"] = FinalScorer([fitted[m] for m in base_names], cal, kind)
    S["val_scores"] = oof[kind]                                   # out-of-fold calibrated validation scores
    S["val_choice"] = {"use_ensemble": bool(use_ens), "base_models": base_names, "calibration": kind,
                       "val_pr_auc_single": ap_single, "val_pr_auc_ensemble": ap_ens}
    return S


# ============================== STEP 6: COST THRESHOLD (validation only) ==============================
def step6_threshold(S):
    yva, amva, sva = S["yva"].values, S["va"]["Amount"].values, S["val_scores"]
    rc = C.REVIEW_COST
    thr, vcost, grid, cost = best_threshold(yva, sva, amva, rc)
    S["thr"], S["thr_chosen_on"] = thr, "validation"
    nomodel = amva[yva == 1].sum()
    print(f"Review cost={rc}: optimal threshold (VALIDATION) = {thr:.3f}; val cost {vcost:,.0f} vs no-model {nomodel:,.0f}")
    plt.figure(figsize=(8, 4.5)); plt.plot(grid, cost, label="total cost (validation)")
    plt.axhline(nomodel, ls="--", c="gray", label="no model (all fraud missed)")
    plt.scatter([thr], [vcost], c="red", zorder=5, s=70, label=f"optimum thr={thr:.3f}")
    plt.xlabel("threshold"); plt.ylabel("alerts x review cost + missed fraud Amount"); plt.title("Cost vs threshold (validation)")
    plt.legend(); savefig("07_cost_vs_threshold_val.png")
    pd.DataFrame({"threshold": grid, "val_cost": cost}).to_csv(OUT / "cost_vs_threshold_val.csv", index=False)
    S["val_cost_at_thr"] = vcost
    return S


# ============================== STEP 5: TEST EVALUATION (touched once) ==============================
def step5_test(S):
    yte, amte = S["yte"].values, S["te"]["Amount"].values
    Xte, fitted, cv = S["Xte"], S["fitted"], S["cv"]
    # `thr` was fixed on validation before any test score was computed
    assert S["thr_chosen_on"] == "validation" and "thr" in S
    test_scores = {n: _score(n, m, Xte) for n, m in fitted.items()}
    sc = S["scorer"]
    final = sc.score(Xte)
    test_scores["FINAL (" + ("ensemble" if len(sc.models) > 1 else "single") + f" + {sc.kind})"] = final
    S["final_name"] = list(test_scores)[-1]
    S["test_scores"], S["final_test"] = test_scores, final

    rows = []
    for n, s in test_scores.items():
        m = metrics(yte, s); r = {"model": n, **m}
        c = cv[cv.model == n]
        if len(c):
            r.update(c.iloc[0][["cv_pr_auc_mean", "cv_pr_auc_std", "cv_roc_auc_mean", "cv_roc_auc_std"]].to_dict())
        rows.append(r)
    mc = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)
    mc = mc.rename(columns={"pr_auc": "test_pr_auc", "roc_auc": "test_roc_auc", "recall_at_90_precision": "test_recall_at_90_precision",
                            "threshold_at_90_precision": "test_threshold_at_90_precision"})
    mc.to_csv(OUT / "model_comparison.csv", index=False)
    S["model_comparison"] = mc
    print("Test comparison (report only, NOT used for selection):\n", mc.round(4).to_string(index=False))

    fm = metrics(yte, final)
    ci = stratified_bootstrap(yte, final, C.N_BOOT)
    S["final_metrics"] = {"test_pr_auc": fm["pr_auc"], "test_pr_auc_ci95": ci["pr_auc"],
                          "test_roc_auc": fm["roc_auc"], "test_roc_auc_ci95": ci["roc_auc"],
                          "recall_at_90_precision": fm["recall_at_90_precision"], "recall_at_90_precision_ci95": ci["recall_at_90_precision"],
                          "threshold_at_90_precision": fm["threshold_at_90_precision"],
                          "precision_90_achievable": bool(not np.isnan(fm["recall_at_90_precision"])),
                          "n_bootstrap": C.N_BOOT, "test_rows": len(yte), "test_frauds": int(yte.sum())}
    if not S["final_metrics"]["precision_90_achievable"]:
        print("NOTE: 90% precision is not achievable on the test slice.")
    print(json.dumps(S["final_metrics"], indent=2))

    # --- robustness: stratified random 80/20 split for the best single model ---
    best = S["best_single"]
    d = S["df"].reset_index(drop=True); Xd, yd = make_features(d), d["Class"]
    Xa, Xb, ya, yb = train_test_split(Xd, yd, test_size=0.2, stratify=yd, random_state=C.SEED)
    pipe = clone(S["fitted"][best]).fit(Xa, ya)
    mr = metrics(yb, pipe.predict_proba(Xb)[:, 1])
    mt = metrics(yte, test_scores[best])
    rb = pd.DataFrame([{"split": "chronological 60/20/20 (test slice)", "model": best, **mt, "test_frauds": int(yte.sum())},
                       {"split": f"stratified random 80/20 (seed {C.SEED})", "model": best, **mr, "test_frauds": int(yb.sum())}])
    rb.to_csv(OUT / "split_robustness.csv", index=False); S["robust"] = rb
    print(rb.round(4).to_string(index=False))
    return S


# ============================== STEP 6b: APPLY THRESHOLD TO TEST + SENSITIVITY ==============================
def step6b_test_cost(S):
    yte, amte, s = S["yte"].values, S["te"]["Amount"].values, S["final_test"]
    yva, amva, sva = S["yva"].values, S["va"]["Amount"].values, S["val_scores"]
    rep = cost_report(yte, s, amte, S["thr"], C.REVIEW_COST)
    S["cost_report"] = rep
    print(json.dumps(rep, indent=2))
    # naive rule: flag Amount >= X, X picked on validation
    x = best_amount_rule(yva, amva, C.REVIEW_COST)
    nv = cost_report(yte, amte, amte, x, C.REVIEW_COST); nv["amount_cutoff"] = x
    S["naive"] = nv
    # sensitivity
    rows = []
    for rc in C.REVIEW_COST_GRID:
        t, _, _, _ = best_threshold(yva, sva, amva, rc)
        r = cost_report(yte, s, amte, t, rc)
        xr = best_amount_rule(yva, amva, rc); nr = cost_report(yte, amte, amte, xr, rc)
        rows.append({"review_cost": rc, "opt_threshold_val": t, "alerts": r["alerts"], "TP": r["TP"], "FP": r["FP"], "FN": r["FN"],
                     "precision": r["precision"], "recall": r["recall"], "cost_with_model": r["cost_with_model"],
                     "cost_no_model": r["cost_no_model"], "money_saved": r["money_saved"], "money_saved_pct": r["money_saved_pct"],
                     "naive_amount_cutoff": xr, "naive_money_saved": nr["money_saved"], "naive_money_saved_pct": nr["money_saved_pct"]})
    sens = pd.DataFrame(rows); sens.to_csv(OUT / "sensitivity_review_cost.csv", index=False); S["sens"] = sens
    print(sens.round(3).to_string(index=False))
    pd.DataFrame([{"strategy": "model @ val-chosen threshold", **rep}, {"strategy": f"naive: flag Amount >= {x:,.0f}", **nv},
                  {"strategy": "flag everything", **cost_report(yte, np.ones(len(yte)), amte, 0.5, C.REVIEW_COST)}]
                 ).to_csv(OUT / "strategy_comparison_test.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].plot(sens.review_cost, sens.opt_threshold_val, "o-"); ax[0].set_xlabel("review cost per alert"); ax[0].set_ylabel("optimal threshold (validation)")
    ax[0].set_title("Optimal threshold vs review cost")
    ax[1].plot(sens.review_cost, sens.money_saved, "o-", label="model"); ax[1].plot(sens.review_cost, sens.naive_money_saved, "s--", label="naive Amount rule")
    ax[1].set_xlabel("review cost per alert"); ax[1].set_ylabel("money saved on test"); ax[1].set_title("Savings vs review cost"); ax[1].legend()
    savefig("08_sensitivity_review_cost.png")
    return S


# ============================== STEP 7: PLOTS ==============================
def step7_plots(S):
    yte, s_final, thr = S["yte"].values, S["final_test"], S["thr"]
    fname = S["final_name"]
    # PR curves
    plt.figure(figsize=(9, 6.5))
    for n, s in S["test_scores"].items():
        if n == fname:
            continue
        p, r, _ = precision_recall_curve(yte, s); plt.plot(r, p, lw=1.2, alpha=.7, label=f"{n} (AP={average_precision_score(yte, s):.3f})")
    p, r, _ = precision_recall_curve(yte, s_final)
    plt.plot(r, p, "k", lw=3, label=f"{fname} (AP={average_precision_score(yte, s_final):.3f})")
    cr = S["cost_report"]
    plt.scatter([cr["recall"]], [cr["precision"]], c="red", s=120, zorder=6, edgecolor="k", label=f"chosen threshold {thr:.3f}")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-recall curves (test slice)"); plt.legend(fontsize=8); savefig("09_pr_curves.png")
    # ROC
    plt.figure(figsize=(6.5, 6))
    for n, s in S["test_scores"].items():
        f, t, _ = roc_curve(yte, s); plt.plot(f, t, lw=3 if n == fname else 1, color="k" if n == fname else None, label=n)
    plt.plot([0, 1], [0, 1], "--", c="gray"); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC curves (test slice)"); plt.legend(fontsize=7)
    savefig("10_roc_curves.png")
    # confusion matrix
    tp, fp, fn, tn = cr["TP"], cr["FP"], cr["FN"], cr["TN"]
    cm = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for a, data, fmt, t in [(ax[0], cm, "d", "Counts"), (ax[1], cm / cm.sum(1, keepdims=True), ".3f", "Row-normalised")]:
        sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues", cbar=False, ax=a, xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"])
        a.set_title(f"{t} @ threshold {thr:.3f}")
    savefig("11_confusion_matrix.png")
    # score distribution
    plt.figure(figsize=(8, 4.5))
    plt.hist(s_final[yte == 0], bins=50, alpha=.6, density=True, label="non-fraud", log=True)
    plt.hist(s_final[yte == 1], bins=50, alpha=.6, density=True, label="fraud", log=True)
    plt.axvline(thr, c="r", ls="--", label="threshold"); plt.xlabel("score"); plt.ylabel("density (log)"); plt.title("Score distribution on test")
    plt.legend(); savefig("12_score_distribution.png")
    # feature importance + SHAP (on the first base model of the final scorer)
    base = S["scorer"].models[0]
    steps = [st for _, st in base.steps[:-1] if hasattr(st, "transform") and not hasattr(st, "fit_resample")]
    Xs = S["Xte"].sample(min(3000, len(S["Xte"])), random_state=C.SEED)
    Z = Xs
    for st in steps:
        Z = st.transform(Z)
    Z = pd.DataFrame(Z, columns=getattr(steps[0], "get_feature_names_out", lambda: Xs.columns)() if hasattr(steps[0], "get_feature_names_out") else Xs.columns)
    clf = base.steps[-1][1]
    imp = getattr(clf, "feature_importances_", None)
    if imp is None:
        imp = np.abs(clf.coef_.ravel())
    imp = pd.Series(imp, index=Z.columns).sort_values()
    imp.to_csv(OUT / "feature_importance.csv", header=["importance"])
    plt.figure(figsize=(7, 8)); imp.tail(20).plot.barh(); plt.title(f"Top-20 feature importance ({S['scorer'].models[0].steps[-1][1].__class__.__name__})")
    savefig("13_feature_importance.png")
    import shap
    try:
        ex = shap.TreeExplainer(clf); sv = ex.shap_values(Z)
    except Exception:
        ex = shap.Explainer(lambda a: clf.predict_proba(a)[:, 1], Z.sample(200, random_state=C.SEED)); sv = ex(Z).values
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    shap.summary_plot(sv, Z, show=False, max_display=15); savefig("14_shap_summary.png")
    top = pd.Series(np.abs(sv).mean(0), index=Z.columns).sort_values(ascending=False)
    top.to_csv(OUT / "shap_mean_abs.csv", header=["mean_abs_shap"])
    t3 = list(top.index[:3])
    rank = {f: int(list(top.index).index(f)) + 1 for f in ["log1p_Amount", "hour_sin", "hour_cos"]}
    share = float(top.iloc[:3].sum() / top.sum())
    S["interpretation"] = (f"The model relies most on {t3[0]}, {t3[1]} and {t3[2]} (largest mean |SHAP|; together {100*share:.0f}% of total attribution). "
                           "Because V1-V28 are anonymised PCA components their business meaning is hidden; read the SHAP summary plot for direction "
                           "(red = high feature value). "
                           f"log1p_Amount ranks #{rank['log1p_Amount']} and the hour-of-day features #{rank['hour_sin']}/#{rank['hour_cos']} out of {len(top)}, "
                           "so size and time of day matter relative to the PCA pattern features by those ranks.")
    print(S["interpretation"])
    return S


# ============================== STEP 8: EXPORTS ==============================
def step8_exports(S):
    te, s, yte, amte = S["te"], S["final_test"], S["yte"].values, S["te"]["Amount"].values
    pred = pd.DataFrame({"row_number": te["row_number"].values, "Time": te["Time"].values, "Amount": amte,
                         "Class": yte, "score": np.clip(s, 0, 1)})
    pred.to_csv(OUT / "cc_pred.csv", index=False)       # row_number = 1-based position in ORIGINAL creditcard.csv
    rows = []
    for t in np.round(np.arange(0.01, 1.0, 0.01), 2):
        tp, fp, fn, tn = confusion_at(yte, s, t); flag = s >= t
        caught = amte[flag & (yte == 1)].sum()
        rows.append({"threshold": t, "alerts": tp + fp, "TP": tp, "FP": fp, "FN": fn, "precision": tp / max(tp + fp, 1),
                     "recall": tp / max(tp + fn, 1), "net_savings": caught - (tp + fp) * C.REVIEW_COST})
    pd.DataFrame(rows).to_csv(OUT / "threshold_sweep.csv", index=False)
    fm = dict(S["final_metrics"])
    fm.update({"final_model": S["final_name"], "val_choice": S["val_choice"], "best_single_by_cv": S["best_single"],
               "review_cost_assumption": C.REVIEW_COST, "chosen_threshold": S["thr"], "threshold_chosen_on": "validation",
               "cost_report_test": S["cost_report"], "naive_amount_rule_test": S["naive"], "duplicates": S["dedup"],
               "row_number_base": "1-based position in original creditcard.csv (ROW_NUMBER() OVER () semantic)",
               "interpretation": S.get("interpretation", ""), "seed": C.SEED})
    jdump(fm, "final_metrics.json")
    joblib.dump({"scorer": S["scorer"], "threshold": S["thr"], "review_cost": C.REVIEW_COST, "features": C.FEATURES}, C.MODEL_DIR / "final_model.joblib")
    print("exports written to", OUT)
    return S


# ============================== CHECKLIST ==============================
def checklist():
    items = [
        ("1. EDA: imbalance, Amount fraud vs non-fraud, duplicates", "outputs/01-05_*.png, duplicates_report.json | notebook Step 1"),
        ("2. Baselines: class-weighted LogReg + Isolation Forest", "outputs/cv_comparison.csv, model_comparison.csv | Step 3"),
        ("3. >=2 further models w/ imbalance strategy, stratified CV on train", "RF(class_weight), XGB(spw), LGBM(SMOTE), RF(undersample) | src/models.py, outputs/cv_comparison.csv"),
        ("4. PR-AUC (+bootstrap CI), recall@90% precision, ROC-AUC on test", "outputs/final_metrics.json, model_comparison.csv | Step 5"),
        ("5. Cost-based threshold chosen on validation, applied once to test, money saved", "outputs/final_metrics.json, sensitivity_review_cost.csv, 07/08 plots | Step 6"),
        ("6. PR curve and confusion matrix at chosen threshold", "outputs/09_pr_curves.png, 11_confusion_matrix.png | Step 7"),
        ("7. Export test predictions (row_number, Time, Amount, Class, score)", "outputs/cc_pred.csv (+ threshold_sweep.csv) | Step 8"),
    ]
    print("\nPART A CHECKLIST")
    for a, b in items:
        print(f"[x] {a}\n      -> {b}")
