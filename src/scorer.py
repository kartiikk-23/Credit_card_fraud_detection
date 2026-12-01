"""Serializable final scorer: average of base models (soft voting) + optional probability calibration."""
import numpy as np
from scipy.special import logit


def _platt_x(raw):
    return logit(np.clip(raw, 1e-6, 1 - 1e-6)).reshape(-1, 1)


def fit_calibrator(raw, y, kind):
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    if kind == "isotonic":
        return IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(raw, y)
    if kind == "platt":
        return LogisticRegression(C=1e6, max_iter=1000).fit(_platt_x(raw), y)
    return None


def apply_calibrator(cal, kind, raw):
    if kind == "isotonic":
        return cal.predict(raw)
    if kind == "platt":
        return cal.predict_proba(_platt_x(raw))[:, 1]
    return raw


class FinalScorer:
    """models: fitted pipelines (probabilities are averaged); calibrator fitted on the validation slice."""
    def __init__(self, models, calibrator=None, kind="raw"):
        self.models, self.calibrator, self.kind = models, calibrator, kind

    def raw(self, X):
        return np.mean([m.predict_proba(X)[:, 1] for m in self.models], axis=0)

    def score(self, X):
        return apply_calibrator(self.calibrator, self.kind, self.raw(X))
