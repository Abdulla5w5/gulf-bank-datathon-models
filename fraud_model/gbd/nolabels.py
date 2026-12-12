"""Fraud triage WITHOUT any fraud labels: a standalone scorer.

Use it when the organizers give payments but no fraud answers, or as an
independent second opinion beside the supervised model. It never reads
`is_fraud` or any label column; they are dropped on entry.

Method (from the research, see docs/TECHNICAL_NOTES.md section "No-labels fraud"):
  1. Break-point rules: how sharply this payment breaks from the card's OWN
     past habits (amount, new merchant or channel, spending bursts, speed).
     After Bolton & Hand's break point analysis.
  2. Peer comparison: how unusual the amount is for this merchant category and
     this merchant, using only payments made earlier. After peer group analysis.
  3. Isolation Forest: a general-purpose anomaly detector over the same
     behaviour features. The most robust detector in tabular benchmarks.
The three are combined by averaging percentile ranks, so no detector's scale
dominates. Every feature uses only strictly earlier payments (Trap 2).

The output is a relative risk in [0, 1] (rank ** SHARPNESS), not a calibrated
probability: its ranking is meaningful, its average level is not.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import config, fraud

LABEL_COLUMNS = ["is_fraud", "label_available_at"]
# Queue priority = score ** SHARPNESS x amount. The combined score is a rank spread
# evenly over [0, 1], so plain score x amount is dominated by amount (it then does
# no better than "review the biggest payments"). Raising it to the 10th power keeps
# weight only on clearly suspicious payments (rank 0.99 -> 0.90, 0.90 -> 0.35,
# 0.50 -> 0.001). Chosen on tm_dev, tm_new and practice together (10 was best on
# all three); confirmed on Sparkov, which was not used to choose it.
SHARPNESS = 10
IFOREST_FEATURES = [
    "log_amount", "amt_z", "amt_to_max", "amt_to_mean", "cnt_1h", "cnt_24h", "burst_24h",
    "spend_24h_ratio", "log_gap", "new_merchant", "new_channel", "card_channel_share",
    "log_merchant_cnt", "cat_amt_z", "merch_amt_z", "is_night", "log_card_cnt",
]
FAMILIES = ["amount_break", "novelty", "velocity", "peer", "night"]
FAMILY_WEIGHTS = {"amount_break": 1.0, "novelty": 1.0, "velocity": 1.0, "peer": 1.0, "night": 0.5}
REASONS = {"amount_break": "amount far above this card's usual", "novelty": "new merchant or channel for this card",
           "velocity": "burst of spending on this card", "peer": "amount unusual for this merchant or category",
           "night": "night-time payment"}


def _rank(x):
    """Percentile rank in [0, 1]; missing values sit in the middle (no evidence either way)."""
    s = pd.Series(np.asarray(x, dtype=float))
    return s.rank(pct=True, method="average").fillna(0.5).to_numpy()


def _peer_z(t, keycol, secs, amt):
    cnt, tot = fraud._windowed(t, [keycol], secs, amt)
    _, sq = fraud._windowed(t, [keycol], secs, amt ** 2)
    mean = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    var = np.where(cnt > 4, sq / np.maximum(cnt, 1) - mean ** 2, np.nan)   # need a few peers
    return (amt - mean) / np.sqrt(np.clip(var, 1, None))


def features(tx, merchants=None):
    """Point-in-time behaviour features with every label column removed first."""
    clean = tx.drop(columns=[c for c in LABEL_COLUMNS if c in tx.columns])
    t = fraud.add_features(fraud.prepare(clean, merchants, None))
    t = t.drop(columns=["merchant_fraud_rate", "card_prior_fraud", "is_fraud", "label_available_at"],
               errors="ignore")
    origin = t["timestamp"].min()
    secs = (t["timestamp"] - origin).dt.total_seconds().to_numpy()
    amt = t["amount"].astype(float).fillna(0).to_numpy()

    # how fast does this card normally spend? (first payment is always in the past)
    first = t.groupby("card_id")["timestamp"].transform("min")
    days_active = ((t["timestamp"] - first).dt.total_seconds() / 86400).clip(lower=1)
    expected_24h = t["card_prior_cnt"] / days_active
    t["burst_24h"] = np.where(t["card_prior_cnt"] >= 3, t["cnt_24h"] / expected_24h.clip(lower=0.05), np.nan)
    t["spend_24h_ratio"] = t["sum_24h"] / t["card_prior_mean"]
    t["log_gap"] = np.log1p(t["secs_since_prev"])
    t["log_merchant_cnt"] = np.log1p(t["merchant_prior_cnt"])
    t["log_card_cnt"] = np.log1p(t["card_prior_cnt"])
    t["cat_amt_z"] = _peer_z(t, "category", secs, amt)
    t["merch_amt_z"] = _peer_z(t, "merchant_id", secs, amt)
    return t


def detector_scores(t, seed=None):
    """Family scores, rules score, Isolation Forest score and the combined score."""
    seed = config.RANDOM_SEED if seed is None else seed
    fam = pd.DataFrame(index=t.index)
    fam["amount_break"] = np.maximum(_rank(t["amt_z"]), _rank(t["amt_to_max"]))
    fam["novelty"] = (t["new_merchant"] + t["new_channel"] + _rank(-t["log_merchant_cnt"])) / 3
    fam["velocity"] = np.maximum.reduce([_rank(t["cnt_1h"]), _rank(t["burst_24h"]),
                                         _rank(t["spend_24h_ratio"]), _rank(-t["log_gap"])])
    fam["peer"] = np.maximum(_rank(t["cat_amt_z"]), _rank(t["merch_amt_z"]))
    fam["night"] = t["is_night"].astype(float)
    w = np.array([FAMILY_WEIGHTS[f] for f in FAMILIES])
    rules = fam[FAMILIES].to_numpy() @ w / w.sum()

    X = t[IFOREST_FEATURES].astype(float)
    X = X.fillna({"amt_z": 0, "amt_to_max": 1, "amt_to_mean": 1, "burst_24h": 1, "spend_24h_ratio": 1,
                  "card_channel_share": 1, "cat_amt_z": 0, "merch_amt_z": 0})
    X = X.fillna(X.median()).fillna(0)
    forest = IsolationForest(n_estimators=300, max_samples=256, random_state=seed, n_jobs=-1).fit(X)
    iforest = -forest.score_samples(X)              # higher = more isolated = more unusual

    out = fam.copy()
    out["rules"] = rules
    out["iforest"] = iforest
    out["score"] = (_rank(rules) + _rank(iforest)) / 2
    out["reason"] = fam[FAMILIES].mul(w).idxmax(axis=1).map(REASONS)
    return out


def score(tx, merchants=None, seed=None):
    """Score every payment in `tx` (history included). Returns one row per payment."""
    t = features(tx, merchants)
    s = detector_scores(t, seed)
    out = pd.concat([t[["transaction_id", "card_id", "timestamp", "amount"]], s], axis=1)
    out["risk"] = out["score"] ** SHARPNESS        # relative risk: high only near the top
    out["priority"] = out["risk"] * out["amount"].astype(float)
    return out


def score_requests(tx, requests, merchants=None, seed=None):
    """Score the requested payments, in request order, ready for submission.Validate."""
    s = score(tx, merchants, seed)
    rows = requests[["transaction_id"]].merge(s, on="transaction_id", how="left")
    missing = int(rows["score"].isna().sum())
    out = requests[["transaction_id"]].copy()
    out["probability"] = rows["risk"].fillna(0.5 ** SHARPNESS).to_numpy()   # same ranking as score
    out["priority"] = rows["priority"].fillna(0).to_numpy()
    out["reason"] = rows["reason"].to_numpy()
    return out, missing
