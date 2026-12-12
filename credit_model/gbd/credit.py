"""Task 1: credit early warning.

Unit: one account at one month-end snapshot.
Target: does the account reach 90+ DPD in any of the next 6 months?
Every feature uses only months <= the snapshot month (Trap 1).
"""
import numpy as np
import pandas as pd

from . import config
from .metrics import credit_bootstrap_se, prob_metrics
from .models import (CategoryEncoder, assert_no_id_features, backend_name,
                     is_holdout_customer, make_classifier)

CAT_FEATURES = ["product", "income_band"]
NUM_FEATURES = [
    "dpd", "dpd_max_3", "dpd_max_6", "dpd_max_12", "late_cnt_6", "late_cnt_12",
    "dpd_delta_1", "dpd_delta_3", "ever_90", "months_since_late",
    "util", "util_delta_3", "util_mean_6", "pay_ratio", "pay_ratio_mean_3",
    "pay_ratio_min_6", "short_pay_cnt_6", "months_on_book", "log_balance", "limit",
    "cust_n_accounts", "cust_max_dpd", "cust_late_other", "cust_util_mean",
    "age", "tenure_months",
]
FEATURES = NUM_FEATURES + CAT_FEATURES


# ---------------------------------------------------------------- panel
def make_panel(history, accounts=None, customers=None):
    """One row per account per month on a gap-free monthly grid.

    Missing months become rows with NaN values, so "last 6 rows" always means
    "last 6 calendar months".
    """
    h = history.sort_values(["account_id", "month"]).drop_duplicates(["account_id", "month"], keep="last")
    h = h.assign(observed=True)
    span = h.groupby("account_id")["month"].agg(["min", "max"])
    first = span["min"].apply(lambda p: p.ordinal)
    last = span["max"].apply(lambda p: p.ordinal)
    lens = (last - first + 1).values
    grid = pd.DataFrame({
        "account_id": np.repeat(span.index.values, lens),
        "mo": np.concatenate([np.arange(a, b + 1) for a, b in zip(first.values, last.values)]),
    })
    grid["month"] = pd.PeriodIndex.from_ordinals(grid["mo"].values, freq="M")
    p = grid.merge(h, on=["account_id", "month"], how="left")
    p["observed"] = p["observed"].fillna(False).astype(bool)
    if accounts is not None:
        keep = [c for c in ["account_id", "customer_id", "product"] if c in accounts.columns]
        p = p.merge(accounts[keep], on="account_id", how="left", suffixes=("_h", ""))
        if "product_h" in p.columns:
            p["product"] = p["product"].fillna(p.pop("product_h"))
    if "customer_id" not in p.columns:
        p["customer_id"] = p["account_id"]        # no customer file: each account alone
    if "product" not in p.columns:
        p["product"] = "unknown"
    if customers is not None:
        keep = [c for c in ["customer_id", "age", "tenure_months", "income_band"] if c in customers.columns]
        p = p.merge(customers[keep], on="customer_id", how="left")
    for c in ["age", "tenure_months"]:
        if c not in p.columns:
            p[c] = np.nan
    if "income_band" not in p.columns:
        p["income_band"] = "unknown"
    return p.sort_values(["account_id", "mo"]).reset_index(drop=True)


# ---------------------------------------------------------------- labels
def add_labels(p, horizon=None, threshold=None):
    """label = 1 if DPD >= threshold in months t+1..t+horizon.

    A positive needs only one observed bad month. A negative needs every
    future month observed. Anything else is NaN (unknown, not used).
    """
    horizon = horizon or config.HORIZON_MONTHS
    threshold = threshold or config.DEFAULT_DPD
    g = p.groupby("account_id")["dpd"]
    fut = np.column_stack([g.shift(-h).values for h in range(1, horizon + 1)])
    # rows past the end of an account's grid are also unknown
    known = ~np.isnan(fut)
    pos = (np.nan_to_num(fut, nan=-1) >= threshold).any(axis=1)
    all_known = known.all(axis=1)
    p = p.copy()
    p["label"] = np.where(pos, 1.0, np.where(all_known, 0.0, np.nan))
    return p


def eligible(p):
    ok = p["observed"] & p["dpd"].notna()
    if config.EXCLUDE_ALREADY_DEFAULTED:
        ok &= p["dpd"] < config.DEFAULT_DPD
    return ok


# ---------------------------------------------------------------- features
def add_features(p):
    p = p.copy()
    g = p.groupby("account_id", sort=False)

    def roll(col, w, fn):
        # grouped rolling in compiled code (fast on millions of rows);
        # p is sorted by account then month, so values line up row for row
        r = getattr(g[col].rolling(w, min_periods=1), fn)()
        return r.reset_index(level=0, drop=True).sort_index().values

    p["late"] = (p["dpd"] > 0).astype(float).where(p["dpd"].notna())
    p["dpd_max_3"] = roll("dpd", 3, "max")
    p["dpd_max_6"] = roll("dpd", 6, "max")
    p["dpd_max_12"] = roll("dpd", 12, "max")
    p["late_cnt_6"] = roll("late", 6, "sum")
    p["late_cnt_12"] = roll("late", 12, "sum")
    p["dpd_delta_1"] = p["dpd"] - g["dpd"].shift(1)
    p["dpd_delta_3"] = p["dpd"] - g["dpd"].shift(3)
    p["ever_90"] = (p["dpd"] >= 90).astype(float).groupby(p["account_id"]).cummax()

    late_idx = p["mo"].where(p["late"] == 1)
    last_late = late_idx.groupby(p["account_id"]).ffill()
    p["months_since_late"] = (p["mo"] - last_late).fillna(99)

    lim = p["limit"].where(p["limit"] > 0)
    p["util"] = p["balance"] / lim
    g = p.groupby("account_id", sort=False)       # refresh after new columns
    p["util_delta_3"] = p["util"] - g["util"].shift(3)
    p["util_mean_6"] = roll("util", 6, "mean")

    due = p["due"].where(p["due"] > 0)
    p["pay_ratio"] = (p["paid"] / due).clip(upper=5)
    g = p.groupby("account_id", sort=False)
    p["pay_ratio_mean_3"] = roll("pay_ratio", 3, "mean")
    p["pay_ratio_min_6"] = roll("pay_ratio", 6, "min")
    p["short"] = (p["pay_ratio"] < 0.99).astype(float).where(p["pay_ratio"].notna())
    g = p.groupby("account_id", sort=False)
    p["short_pay_cnt_6"] = roll("short", 6, "sum")
    p["months_on_book"] = g["observed"].cumsum()
    p["log_balance"] = np.log1p(p["balance"].clip(lower=0))

    # same-customer signals, same month only (no future)
    obs = p[p["observed"]]
    cm = obs.groupby(["customer_id", "mo"]).agg(
        cust_n_accounts=("account_id", "size"), cust_max_dpd=("dpd", "max"),
        cust_late_all=("late", "sum"), cust_util_mean=("util", "mean")).reset_index()
    p = p.merge(cm, on=["customer_id", "mo"], how="left")
    p["cust_late_other"] = p["cust_late_all"] - p["late"].fillna(0)
    return p.drop(columns=["late", "short", "cust_late_all"])


def build(history, accounts=None, customers=None):
    p = make_panel(history, accounts, customers)
    p = add_labels(p)
    p = add_features(p)
    p["eligible"] = eligible(p)
    return p


# ---------------------------------------------------------------- models
class CreditModel:
    def __init__(self, backend="auto"):
        self.backend = backend
        self.enc = CategoryEncoder(CAT_FEATURES)
        assert_no_id_features(FEATURES)

    def fit(self, rows):
        X = self.enc.fit(rows).transform(rows)[FEATURES]
        self.model = make_classifier("credit", self.backend).fit(X, rows["label"].astype(int))
        return self

    def predict(self, rows):
        X = self.enc.transform(rows)[FEATURES]
        return self.model.predict_proba(X)[:, 1]


class DpdBaseline:
    """Smoothed historical default rate for each current-DPD bucket."""

    def fit(self, rows):
        b = rows["dpd"].clip(upper=60)
        prior, a = rows["label"].mean(), 20
        grp = rows.groupby(b)["label"].agg(["sum", "count"])
        self.rates = ((grp["sum"] + a * prior) / (grp["count"] + a)).to_dict()
        self.prior = prior
        return self

    def predict(self, rows):
        return rows["dpd"].clip(upper=60).map(self.rates).fillna(self.prior).values


def validate(p, val_month=None, backend="auto"):
    """Train on snapshots whose labels were known by val_month, test on val_month.

    Returns (metrics dict, scored validation rows).
    """
    last = p.loc[p["observed"], "month"].max()
    val = val_month or (last - config.HORIZON_MONTHS)
    val = pd.Period(val, freq="M")
    usable = p["eligible"] & p["label"].notna()
    cust = pd.Series(p["customer_id"].unique())
    hold_ids = set(cust[is_holdout_customer(cust).values])
    p = p.assign(holdout=p["customer_id"].isin(hold_ids))

    train = p[usable & (p["month"] <= val - config.HORIZON_MONTHS) & ~p["holdout"]]
    test = p[usable & (p["month"] == val)].copy()

    model = CreditModel(backend).fit(train)
    base = DpdBaseline().fit(train)
    test["p_model"] = model.predict(test)
    test["p_baseline"] = base.predict(test)

    res = {"val_month": str(val), "train_rows": len(train),
           "backend": backend_name(model.model)}
    for name, part in [("all", test), ("seen_customers", test[~test["holdout"]]),
                       ("new_customers", test[test["holdout"]])]:
        res[name] = {"model": prob_metrics(part["label"], part["p_model"]),
                     "baseline": prob_metrics(part["label"], part["p_baseline"])}
    res["se"] = credit_bootstrap_se(test["label"], test["p_model"], test["p_baseline"], test["customer_id"])
    res["slices"] = slice_report(test)
    res["importance"] = importance(model, test)
    test.attrs["model"] = model      # kept for explanations in the dashboard export
    return res, test


def slice_report(test):
    out = {}
    for name, mask in {
        "product=card": test["product"] == "card",
        "product=loan": test["product"] == "loan",
        "dpd=0": test["dpd"] == 0,
        "dpd>0": test["dpd"] > 0,
        "short_history(<6m)": test["months_on_book"] < 6,
    }.items():
        part = test[mask]
        if len(part):
            out[name] = prob_metrics(part["label"], part["p_model"])
    return out


def importance(model, rows, n_repeats=3):
    """Permutation importance on validation rows (model-agnostic)."""
    from sklearn.inspection import permutation_importance
    X = model.enc.transform(rows)[FEATURES]
    r = permutation_importance(model.model, X, rows["label"].astype(int), scoring="roc_auc",
                               n_repeats=n_repeats, random_state=config.RANDOM_SEED)
    s = pd.Series(r.importances_mean, index=FEATURES).sort_values(ascending=False)
    return {k: round(float(v), 4) for k, v in s.head(12).items()}


def training_rows(p):
    """Snapshots the final model may learn from: eligible, labeled AND matured.

    A snapshot from the last HORIZON_MONTHS can only be labeled "yes" (one bad
    month is enough); a "no" needs that many clean future months, which do not
    exist yet. Training on those rows teaches "recent means default": on practice
    data it pushed the average predicted risk to 0.75 against a real 0.07
    (benchmarks/final_fit_bias.py). validate() already applied this rule.
    """
    last = p.loc[p["observed"], "month"].max()
    return p[p["eligible"] & p["label"].notna() & (p["month"] <= last - config.HORIZON_MONTHS)]


def fit_final(p, backend="auto"):
    return CreditModel(backend).fit(training_rows(p))


def predict_requests(model, p, requests):
    req = requests.copy()
    req["_order"] = np.arange(len(req))
    rows = req.merge(p, on=["account_id", "month"], how="left")
    rows = rows.sort_values("_order")
    missing = rows["dpd"].isna() & ~rows["observed"].fillna(False).astype(bool)
    proba = model.predict(rows)
    out = req[["account_id", "month"]].copy()
    out["probability"] = proba
    return out, int(missing.sum())
