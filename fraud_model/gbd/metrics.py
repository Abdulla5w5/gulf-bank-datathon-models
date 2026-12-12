"""Metrics. Replace or extend with the official formulas from the Appendix."""
import math

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             log_loss, roc_auc_score)


def prob_metrics(y, p):
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    out = {"n": int(len(y)), "positives": int(y.sum()),
           "base_rate": float(y.mean()) if len(y) else float("nan"),
           "mean_pred": float(p.mean()) if len(y) else float("nan")}
    if len(y) and 0 < y.sum() < len(y):
        out.update(auc=float(roc_auc_score(y, p)), brier=float(brier_score_loss(y, p)),
                   logloss=float(log_loss(y, p)), ap=float(average_precision_score(y, p)))
    return out


def queue_metrics(y, amount, priority, budget):
    """Review the top `budget` share by `priority`; how much fraud is caught?"""
    y = np.asarray(y, float)
    amount = np.asarray(amount, float)
    k = max(1, math.ceil(budget * len(y)))
    top = np.argsort(-np.asarray(priority, float), kind="stable")[:k]
    fraud_value = (y * amount).sum()
    return {"reviews": k,
            "value_recall": float((y[top] * amount[top]).sum() / fraud_value) if fraud_value else float("nan"),
            "count_recall": float(y[top].sum() / y.sum()) if y.sum() else float("nan"),
            "precision": float(y[top].mean()),
            "value_caught": float((y[top] * amount[top]).sum())}


# ---------------------------------------------------------------- uncertainty (P4)
# A gain smaller than about 2 standard errors (SE) can be luck. These paired
# bootstraps (the teammate's method) give the SE of "model minus baseline" on the
# validation rows, so every change log entry can say whether a gain is real.

def _weighted_queue_value(y, amount, priority, budget, w):
    k = math.ceil(budget * w.sum())
    order = np.argsort(-np.asarray(priority, float), kind="stable")
    wo = w[order]
    take = np.clip(k - (np.cumsum(wo) - wo), 0, wo)
    total = (w * y * amount).sum()
    return (take * y[order] * amount[order]).sum() / total if total else np.nan


def credit_bootstrap_se(y, p_model, p_base, groups, draws=None, seed=7):
    """SE of (model - baseline) Brier and AUC, resampling whole customers."""
    from . import config
    draws = draws or config.BOOTSTRAP_DRAWS
    y, pm, pb = (np.asarray(a, float) for a in (y, p_model, p_base))
    codes, uniq = pd.factorize(np.asarray(groups))
    rng = np.random.default_rng(seed)
    d_brier, d_auc = [], []
    for _ in range(draws):
        w = np.bincount(rng.integers(len(uniq), size=len(uniq)), minlength=len(uniq))[codes].astype(float)
        pos = (w * y).sum()
        if pos == 0 or pos == w.sum():
            continue
        d_brier.append(np.average((pm - y) ** 2, weights=w) - np.average((pb - y) ** 2, weights=w))
        d_auc.append(roc_auc_score(y, pm, sample_weight=w) - roc_auc_score(y, pb, sample_weight=w))
    if len(d_brier) < 2:
        return {}
    return {"brier_gain_se": float(np.std(d_brier, ddof=1)), "auc_gain_se": float(np.std(d_auc, ddof=1)),
            "draws": len(d_brier)}


def fraud_bootstrap_se(y, amount, p, timestamps, budget, draws=None, seed=11):
    """SE of value caught (model p x amount minus amount-only baseline) and of AP,
    resampling whole calendar blocks so clustered fraud days stay together."""
    from . import config
    draws = draws or config.BOOTSTRAP_DRAWS
    y, amount, p = (np.asarray(a, float) for a in (y, amount, p))
    ts = pd.to_datetime(pd.Series(timestamps))
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert(None)
    day = (ts - ts.min()).dt.days.to_numpy()
    n_days = int(day.max()) + 1
    block = config.BOOTSTRAP_BLOCK_DAYS
    if n_days <= block:
        return {}
    rng = np.random.default_rng(seed)
    d_value, ap = [], []
    for _ in range(draws):
        starts = rng.integers(n_days, size=math.ceil(n_days / block))
        sampled = ((starts[:, None] + np.arange(block)) % n_days).ravel()[:n_days]
        w = np.bincount(sampled, minlength=n_days)[day].astype(float)
        if (w * y).sum() == 0:
            continue
        d_value.append(_weighted_queue_value(y, amount, p * amount, budget, w)
                       - _weighted_queue_value(y, amount, amount, budget, w))
        ap.append(average_precision_score(y, p, sample_weight=w))
    if len(d_value) < 2:
        return {}
    return {"value_gain_se": float(np.std(d_value, ddof=1)), "ap_se": float(np.std(ap, ddof=1)),
            "draws": len(d_value)}
