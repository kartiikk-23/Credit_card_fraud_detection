"""Metrics, stratified bootstrap and cost-based threshold utilities."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from .config import SEED, PRECISION_TARGET


def recall_at_precision(y, s, target=PRECISION_TARGET):
    """Max recall over PR-curve points with precision >= target. Returns (recall, threshold) or (nan, nan)."""
    p, r, t = precision_recall_curve(y, s)
    p, r = p[:-1], r[:-1]
    ok = p >= target
    if not ok.any():
        return np.nan, np.nan
    i = np.argmax(np.where(ok, r, -1))
    return float(r[i]), float(t[i])


def metrics(y, s):
    r90, t90 = recall_at_precision(y, s)
    return {"pr_auc": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s)),
            "recall_at_90_precision": r90, "threshold_at_90_precision": t90}


def stratified_bootstrap(y, s, n_boot=2000, seed=SEED):
    """Resample frauds and non-frauds separately (fraud count stays fixed). 95% percentile CIs."""
    y, s = np.asarray(y), np.asarray(s)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    out = {"pr_auc": [], "roc_auc": [], "recall_at_90_precision": []}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        yb, sb = y[idx], s[idx]
        out["pr_auc"].append(average_precision_score(yb, sb))
        out["roc_auc"].append(roc_auc_score(yb, sb))
        out["recall_at_90_precision"].append(recall_at_precision(yb, sb)[0])
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in out.items()}


# ---------------- cost model ----------------
def confusion_at(y, s, thr):
    pred = np.asarray(s) >= thr
    y = np.asarray(y).astype(bool)
    return int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum()), int((~pred & ~y).sum())


def cost_report(y, s, amount, thr, review_cost):
    """Cost = alerts*review_cost + Amount of missed frauds. No-model cost = total fraud Amount."""
    y, amount = np.asarray(y).astype(bool), np.asarray(amount, float)
    pred = np.asarray(s) >= thr
    tp, fp, fn, tn = confusion_at(y, s, thr)
    caught, missed = float(amount[pred & y].sum()), float(amount[~pred & y].sum())
    cost_model = pred.sum() * review_cost + missed
    cost_none = float(amount[y].sum())
    saved = cost_none - cost_model
    return {"threshold": float(thr), "review_cost": review_cost, "alerts": int(pred.sum()), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "fraud_amount_caught": caught, "fraud_amount_missed": missed,
            "cost_with_model": float(cost_model), "cost_no_model": cost_none,
            "money_saved": float(saved), "money_saved_pct": float(100 * saved / cost_none) if cost_none else float("nan")}


def cost_curve(y, s, amount, thresholds, review_cost):
    """Vectorised total cost for each threshold (alert if score >= thr)."""
    y, s, amount = np.asarray(y).astype(bool), np.asarray(s, float), np.asarray(amount, float)
    order = np.argsort(s, kind="mergesort")
    ss, fa = s[order], np.where(y, amount, 0.0)[order]
    cum_missed = np.concatenate([[0.0], np.cumsum(fa)])
    idx = np.searchsorted(ss, thresholds, side="left")     # rows with score < thr (not flagged)
    alerts = len(s) - idx
    return alerts * review_cost + cum_missed[idx], alerts


def best_threshold(y, s, amount, review_cost, grid=None):
    grid = np.round(np.arange(0.001, 1.0, 0.001), 3) if grid is None else grid
    cost, _ = cost_curve(y, s, amount, grid, review_cost)
    best = np.flatnonzero(cost == cost.min())
    return float(grid[best[len(best) // 2]]), float(cost.min()), grid, cost   # middle of any tie plateau


def best_amount_rule(y, amount, review_cost):
    """Naive baseline: flag every transaction with Amount >= X; X chosen on the given (validation) data."""
    amount = np.asarray(amount, float)
    grid = np.concatenate([np.unique(np.quantile(amount, np.linspace(0, 1, 2001))), [amount.max() + 1]])
    cost, _ = cost_curve(y, amount, amount, grid, review_cost)
    return float(grid[int(np.argmin(cost))])
