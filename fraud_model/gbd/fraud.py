"""Task 2: fraud triage.

Unit: one card payment at its timestamp.
Every feature uses only payments with a strictly earlier timestamp, and only
fraud labels that were already available at that time (Trap 2).
Payments at the exact same timestamp on a card share the same history.
"""
import math

import numpy as np
import pandas as pd

from . import config
from .metrics import fraud_bootstrap_se, prob_metrics, queue_metrics
from .models import (CategoryEncoder, assert_no_id_features, backend_name,
                     is_holdout_customer, make_classifier)

CAT_FEATURES = ["channel", "category"]
NUM_FEATURES = [
    "amount", "log_amount", "hour", "dow", "is_night",
    "card_prior_cnt", "card_is_new", "card_prior_mean", "card_prior_max",
    "amt_to_mean", "amt_to_max", "amt_z", "secs_since_prev",
    "cnt_1h", "sum_1h", "cnt_24h", "sum_24h", "cnt_7d", "sum_7d",
    "card_merchant_prior_cnt", "new_merchant", "card_channel_share", "new_channel",
    "merchant_prior_cnt", "merchant_fraud_rate", "card_prior_fraud",
]
FEATURES = NUM_FEATURES + CAT_FEATURES
KNOWN_CHANNELS = {"online", "pos"}
_BIG = 1e10   # separates groups in composite sort keys (> any time span in seconds)


# ---------------------------------------------------------------- helpers
def _codes(*cols):
    return pd.MultiIndex.from_arrays(cols).factorize()[0] if len(cols) > 1 else pd.factorize(cols[0])[0]


def _prior_window(key, secs, amount, window=None):
    """Count and sum of rows with the same key and time in [t-window, t).

    Rows must already be sorted by (key, secs). window=None means all history.
    """
    comp = key * _BIG + secs
    right = np.searchsorted(comp, comp, side="left")              # strictly earlier
    lo = key * _BIG + (secs - window if window else -1)
    left = np.searchsorted(comp, np.maximum(lo, key * _BIG), side="left")
    cs = np.concatenate([[0.0], np.cumsum(amount)])
    return right - left, cs[right] - cs[left]


def _sorted_by(df, key, secs):
    order = np.lexsort((secs, key))
    return order


def _windowed(df, keycols, secs, amount, window=None):
    key = _codes(*[df[c].values for c in keycols])
    order = _sorted_by(df, key, secs)
    cnt, tot = _prior_window(key[order], secs[order], amount[order], window)
    c = np.empty(len(df)); s = np.empty(len(df))
    c[order] = cnt; s[order] = tot
    return c, s


def _label_available_counts(df, keycol, secs, ev_mask, ev_secs, ev_y):
    """For each row: number of labeled events, and frauds among them, with the
    same key whose label became available strictly before the row's time."""
    if keycol is None:
        key = np.zeros(len(df), int)
    else:
        key = _codes(df[keycol].values)
    ek, es, ey = key[ev_mask], ev_secs[ev_mask], ev_y[ev_mask]
    order = np.lexsort((es, ek))
    ek, es, ey = ek[order], es[order], ey[order]
    comp = ek * _BIG + es
    q = key * _BIG + secs
    hi = np.searchsorted(comp, q, side="left")
    lo = np.searchsorted(comp, key * _BIG - 1, side="right")
    cs = np.concatenate([[0.0], np.cumsum(ey)])
    return hi - lo, cs[hi] - cs[lo]


# ---------------------------------------------------------------- build
def prepare(tx, merchants=None, labels=None):
    """Attach category, labels and the time each label became known."""
    t = tx.copy()
    if labels is not None:
        t = t.drop(columns=[c for c in ["is_fraud", "label_available_at"] if c in t.columns])
        t = t.merge(labels, on="transaction_id", how="left")
    if "is_fraud" not in t.columns:
        t["is_fraud"] = np.nan
    if "label_available_at" not in t.columns:
        t["label_available_at"] = t["timestamp"] + pd.Timedelta(days=config.LABEL_DELAY_DAYS)
    t.loc[t["is_fraud"].isna(), "label_available_at"] = pd.NaT
    if merchants is not None and "category" in merchants.columns:
        t = t.merge(merchants[["merchant_id", "category"]], on="merchant_id", how="left")
    if "category" not in t.columns:
        t["category"] = "unknown"
    t["category"] = t["category"].fillna("unknown")
    t["channel"] = t["channel"].where(t["channel"].isin(KNOWN_CHANNELS), "unknown")
    return t.sort_values(["timestamp", "transaction_id"]).reset_index(drop=True)


def add_features(t, origin=None):
    t = t.copy()
    origin = origin if origin is not None else t["timestamp"].min()
    secs = (t["timestamp"] - origin).dt.total_seconds().values
    amt = t["amount"].astype(float).fillna(0).values
    ones = np.ones(len(t))

    t["log_amount"] = np.log1p(amt)
    t["hour"] = t["timestamp"].dt.hour
    t["dow"] = t["timestamp"].dt.day_of_week
    t["is_night"] = t["hour"].isin([0, 1, 2, 3, 4, 5]).astype(int)

    cnt, tot = _windowed(t, ["card_id"], secs, amt)
    _, sq = _windowed(t, ["card_id"], secs, amt ** 2)
    t["card_prior_cnt"] = cnt
    t["card_is_new"] = (cnt == 0).astype(int)
    mean = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    var = np.where(cnt > 1, sq / np.maximum(cnt, 1) - mean ** 2, np.nan)
    t["card_prior_mean"] = mean
    t["amt_to_mean"] = amt / mean
    t["amt_z"] = (amt - mean) / np.sqrt(np.clip(var, 1, None))

    # prior max and previous time: strictly earlier timestamps
    key = _codes(t["card_id"].values)
    order = np.lexsort((secs, key))
    k_o, s_o, a_o = key[order], secs[order], amt[order]
    first_of_tie = np.r_[True, (k_o[1:] != k_o[:-1]) | (s_o[1:] != s_o[:-1])]
    first_of_card = np.r_[True, k_o[1:] != k_o[:-1]]
    tie_start = np.maximum.accumulate(np.where(first_of_tie, np.arange(len(k_o)), 0))
    run_max = pd.Series(a_o).groupby(k_o).cummax().values
    prev_idx = tie_start - 1
    valid = (prev_idx >= 0) & ~first_of_card[tie_start]
    pmax = np.where(valid, run_max[np.maximum(prev_idx, 0)], np.nan)
    pprev = np.where(valid, s_o[np.maximum(prev_idx, 0)], np.nan)
    t["card_prior_max"] = np.empty(len(t)); t.loc[order, "card_prior_max"] = pmax
    t["secs_since_prev"] = np.empty(len(t)); t.loc[order, "secs_since_prev"] = s_o - pprev
    t["amt_to_max"] = amt / t["card_prior_max"]

    for name, w in [("1h", 3600), ("24h", 86400), ("7d", 7 * 86400)]:
        c, s = _windowed(t, ["card_id"], secs, amt, window=w)
        t[f"cnt_{name}"], t[f"sum_{name}"] = c, s

    cm, _ = _windowed(t, ["card_id", "merchant_id"], secs, ones)
    t["card_merchant_prior_cnt"] = cm
    t["new_merchant"] = ((cm == 0) & (cnt > 0)).astype(int)
    cc, _ = _windowed(t, ["card_id", "channel"], secs, ones)
    t["card_channel_share"] = np.where(cnt > 0, cc / np.maximum(cnt, 1), np.nan)
    t["new_channel"] = ((cc == 0) & (cnt > 0)).astype(int)
    mc, _ = _windowed(t, ["merchant_id"], secs, ones)
    t["merchant_prior_cnt"] = mc

    # label-based features: only labels available strictly before this payment
    y = t["is_fraud"].fillna(0).values.astype(float)
    ev_mask = t["label_available_at"].notna().values
    ev_secs = np.where(ev_mask, (t["label_available_at"] - origin).dt.total_seconds().fillna(0).values, 0)
    n_all, f_all = _label_available_counts(t, None, secs, ev_mask, ev_secs, y)
    prior = np.where(n_all > 0, (f_all + 1) / (n_all + 100), 0.01)
    n_m, f_m = _label_available_counts(t, "merchant_id", secs, ev_mask, ev_secs, y)
    a = 20
    t["merchant_fraud_rate"] = (f_m + a * prior) / (n_m + a)
    _, f_c = _label_available_counts(t, "card_id", secs, ev_mask, ev_secs, y)
    t["card_prior_fraud"] = (f_c > 0).astype(int)
    return t


def build(tx, merchants=None, labels=None):
    return add_features(prepare(tx, merchants, labels))


# ---------------------------------------------------------------- models
class FraudModel:
    def __init__(self, backend="auto"):
        self.backend = backend
        self.enc = CategoryEncoder(CAT_FEATURES)
        assert_no_id_features(FEATURES)

    def fit(self, rows):
        X = self.enc.fit(rows).transform(rows)[FEATURES]
        self.model = make_classifier("fraud", self.backend).fit(X, rows["is_fraud"].astype(int))
        # cap for the "capped_expected_value" ranking, learned from training amounts only
        self.amount_cap = float(rows["amount"].quantile(config.AMOUNT_CAP_QUANTILE))
        return self

    def predict(self, rows):
        return self.model.predict_proba(self.enc.transform(rows)[FEATURES])[:, 1]


def priority(rows, p, how=None, cap=None):
    """Review-queue order. The submitted probability is never replaced by this."""
    how = how or config.QUEUE_RANKING
    amount = rows["amount"].to_numpy(float)
    if how == "expected_value":
        return p * amount
    if how == "capped_expected_value":
        if cap is None:
            raise ValueError("capped_expected_value needs the training amount cap")
        return p * np.minimum(amount, cap)
    if how == "probability":
        return p
    raise ValueError(f"unknown QUEUE_RANKING {how!r}")


def card_holdout(t, accounts):
    """Cards whose owner is a held-out customer (never trained on)."""
    if accounts is None or "customer_id" not in accounts.columns:
        ids = pd.Series(t["card_id"].unique())
        hold = set(ids[is_holdout_customer(ids).values])
        return t["card_id"].isin(hold)
    owner = accounts.set_index("account_id")["customer_id"]
    cust = pd.Series(owner.unique())
    hold_c = set(cust[is_holdout_customer(cust).values])
    return t["card_id"].map(owner).isin(hold_c)


def validate(t, accounts=None, cutoff=None, val_days=60, backend="auto"):
    labeled = t["is_fraud"].notna()
    end = t.loc[labeled, "timestamp"].max()
    cutoff = pd.Timestamp(cutoff) if cutoff else end - pd.Timedelta(days=val_days)
    hold = card_holdout(t, accounts)
    train = t[labeled & (t["label_available_at"] <= cutoff) & ~hold]
    test = t[labeled & (t["timestamp"] >= cutoff)].copy()
    test["holdout"] = hold[test.index].values

    model = FraudModel(backend).fit(train)
    test["p_model"] = model.predict(test)

    res = {"cutoff": str(cutoff.date()), "train_rows": len(train),
           "backend": backend_name(model.model), "budget": config.REVIEW_BUDGET}
    for name, part in [("all", test), ("seen_customers", test[~test["holdout"]]),
                       ("new_customers", test[test["holdout"]])]:
        res[name] = {"model": prob_metrics(part["is_fraud"], part["p_model"]),
                     "queues": queues(part, cap=model.amount_cap)}
    res["amount_cap"] = model.amount_cap
    res["budgets"] = {str(b): queues(test, b, cap=model.amount_cap) for b in (0.005, 0.01, 0.02)}
    res["se"] = fraud_bootstrap_se(test["is_fraud"].to_numpy(float), test["amount"].to_numpy(float),
                                   test["p_model"].to_numpy(float), test["timestamp"], config.REVIEW_BUDGET)
    res["slices"] = slice_report(test)
    res["importance"] = importance(model, test)
    test.attrs["model"] = model      # kept for explanations in the dashboard export
    return res, test


def queues(part, budget=None, cap=None):
    budget = budget or config.REVIEW_BUDGET
    y, amt, p = part["is_fraud"].values, part["amount"].values, part["p_model"].values
    out = {"model_p_x_amount": queue_metrics(y, amt, p * amt, budget),
           "model_probability": queue_metrics(y, amt, p, budget),
           "baseline_amount": queue_metrics(y, amt, amt, budget)}
    if cap is not None:
        out["model_p_x_capped"] = queue_metrics(y, amt, p * np.minimum(amt, cap), budget)
    return out


def slice_report(test):
    big = test["amount"] >= test["amount"].quantile(0.95)
    out = {}
    for name, mask in {"new_card": test["card_is_new"] == 1, "online": test["channel"] == "online",
                       "pos": test["channel"] == "pos", "new_merchant": test["new_merchant"] == 1,
                       "top5%_amount": big}.items():
        part = test[mask]
        if len(part):
            out[name] = prob_metrics(part["is_fraud"], part["p_model"])
    return out


def importance(model, rows, n_repeats=3):
    from sklearn.inspection import permutation_importance
    X = model.enc.transform(rows)[FEATURES]
    r = permutation_importance(model.model, X, rows["is_fraud"].astype(int),
                               scoring="average_precision", n_repeats=n_repeats,
                               random_state=config.RANDOM_SEED)
    s = pd.Series(r.importances_mean, index=FEATURES).sort_values(ascending=False)
    return {k: round(float(v), 4) for k, v in s.head(12).items()}


def fit_final(t, backend="auto"):
    return FraudModel(backend).fit(t[t["is_fraud"].notna()])


def predict_requests(model, t, requests):
    rows = requests[["transaction_id"]].merge(t, on="transaction_id", how="left")
    missing = int(rows["timestamp"].isna().sum())
    p = model.predict(rows)
    out = requests[["transaction_id"]].copy()
    out["probability"] = p
    out["priority"] = priority(rows, p, cap=getattr(model, "amount_cap", None))
    return out, missing
