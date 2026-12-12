"""Train the fraud model on the labelled payments and save it as text (loads with any LightGBM version).

  python handover/train_fraud.py DATA_DIR              # final model, all labels -> handover/models/fraud_model.json
  python handover/train_fraud.py DATA_DIR --validate   # train before 2026-03-01, check Mar-May 2026, official scorer
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from features import _codes, _prior  # noqa: E402
from fraud_features import build, rule_score  # noqa: E402

META = ["txn_id", "ts", "is_fraud", "_card"]
CATS = ["channel", "category"]
# counts that only grow with the length of the file, so they mean something else in a later month; and day of week
DRIFT = ["card_prior_cnt", "card_channel_prior_cnt", "card_country_prior_cnt", "device_prior_cnt", "device_other_cards_prior",
         "device_cards_prior", "card_present_log_n", "card_cat_log_n", "dow"]
KEEP = 0.25        # share of genuine payments used per model (weighted back by 1/KEEP, so probabilities stay right)
SEEDS = 5
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, reg_lambda=2.0, verbose=-1)
ROUNDS = 400
UNUSUAL = ["log_amount", "card_log_z", "card_present_log_z", "card_cat_log_z", "shop_log_z", "cat_log_z", "cnt_1h", "cnt_24h",
           "sum_24h", "new_present_cnt_1h", "new_present_cnt_24h", "new_online_cnt_1h", "new_online_cnt_24h", "tap_cnt_1h",
           "pace_24h", "pace_7d", "new_rate_lift", "near_hour_share", "country_share_30d", "device_other_24h", "device_cnt_24h",
           "shop_burst_1h", "shop_burst_24h", "new_device_24h", "foreign_present_cnt_24h"]
UNUSUAL_SHARE, UNUSUAL_CHANCE = 0.005, 0.0075     # chosen on three past periods and on fraud types hidden from training


def matrix(d, cols, levels):
    X = d[cols].copy()
    for c in levels:
        code = pd.Categorical(X[c].astype(str), categories=levels[c]).codes.astype(float)
        X[c] = np.where(code < 0, np.nan, code)
    return X.astype(float)


def boost(X, y, seed):
    """One model on all frauds and a sample of genuine payments."""
    use = (y == 1) | (np.random.default_rng(seed).random(len(y)) < KEEP)
    ds = lgb.Dataset(X[use], y[use], weight=np.where(y[use] == 1, 1.0, 1 / KEEP), categorical_feature=CATS)
    return lgb.train({**PARAMS, "seed": seed}, ds, ROUNDS)


def average(models, X):
    return np.mean([(m if isinstance(m, lgb.Booster) else lgb.Booster(model_str=m)).predict(X) for m in models], axis=0)


def card_suspicion(d, p):
    """How suspicious this card's EARLIER payments looked to the first model (strictly earlier timestamps only).
    `_card` only groups a card's own past; it is never a model input."""
    card = _codes(d["_card"].to_numpy())
    secs = (d.ts - pd.Timestamp("2025-01-01")).dt.total_seconds().to_numpy().astype(np.int64)
    out = {}
    for days in (3, 7, 14, 30):
        n, s = _prior(card, secs, p, days * 86400)
        out[f"past_risk_sum_{days}d"] = s
        out[f"past_risk_mean_{days}d"] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
        out[f"past_risk_high_{days}d"] = _prior(card, secs, (p > 0.02).astype(float), days * 86400)[1]
    return pd.DataFrame(out, index=d.index).astype("float32")


def fit(tr):
    """Two steps. Step 1 scores single payments. Step 2 also sees how suspicious the card's earlier payments looked.
    In training, every card's step-1 scores come from a model that never saw that card, so step 2 cannot learn from memory."""
    cols = [c for c in tr.columns if c not in META + DRIFT]
    levels = {c: sorted(tr[c].astype(str).unique()) for c in CATS}
    y = tr.is_fraud.astype(int).to_numpy()
    X = matrix(tr, cols, levels)
    card = _codes(tr["_card"].to_numpy())
    part = np.random.default_rng(11).integers(0, SEEDS, card.max() + 1)[card]
    p, first = np.zeros(len(tr)), []
    for k in range(SEEDS):
        m = boost(X[part != k], y[part != k], k)
        p[part == k] = m.predict(X[part == k])
        first.append(m.model_to_string())
    X2 = pd.concat([X, card_suspicion(tr, p)], axis=1)
    second = [boost(X2, y, s).model_to_string() for s in range(SEEDS)]
    return {"cols": cols, "levels": levels, "first": first, "second": second}


def fit_unusual(tr):
    """Outlier model of genuine payments only (no fraud label is learned). Payments odder than 99.5% of genuine ones get a small
    floor on their chance of fraud, so a kind of fraud the labels never showed can still reach the review list if it is large."""
    t = tr[(tr.ts >= tr.ts.min() + pd.Timedelta(days=60)) & (tr.is_fraud == 0)]       # cards need some history first
    t = t.sample(min(60000, len(t)), random_state=0)[UNUSUAL].fillna(0).astype("float32")
    m = IsolationForest(n_estimators=200, max_samples=2048, random_state=0, n_jobs=4).fit(t)
    return {"model": m, "cut": float(np.quantile(-m.score_samples(t), 1 - UNUSUAL_SHARE))}


def unusual_floor(u, d):
    odd = -u["model"].score_samples(d[UNUSUAL].fillna(0).astype("float32"))
    return np.where(odd > u["cut"], UNUSUAL_CHANCE, 0.0)


def model_chance(bundle, d):
    """`d` must hold every payment in the file, so each card's history is complete."""
    X = matrix(d, bundle["cols"], bundle["levels"])
    p = average(bundle["first"], X)
    return average(bundle["second"], pd.concat([X, card_suspicion(d, p)], axis=1))


def review_value(bundle, unusual, d):
    """KWD we expect to save by reviewing each payment: chance of fraud x amount. One row at a time."""
    p = np.maximum(np.maximum(model_chance(bundle, d), rule_score(d)), unusual_floor(unusual, d))
    return p * d.amount.to_numpy(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()
    f = build(a.data, with_labels=True)
    lab = f[f.is_fraud.notna()]
    if not a.validate:
        bundle = fit(lab)
        (HERE / "models").mkdir(exist_ok=True)
        (HERE / "models" / "fraud_model.json").write_text(json.dumps(bundle), encoding="utf-8")
        joblib.dump(fit_unusual(lab), HERE / "models" / "fraud_unusual.joblib", compress=3)
        print(f"saved fraud model: {len(lab):,} payments, {int(lab.is_fraud.sum())} frauds, {len(bundle['cols'])} inputs")
        return
    tr, va = lab[lab.ts < "2026-03-01"], lab[lab.ts >= "2026-03-01"]
    v = review_value(fit(tr), fit_unusual(tr), lab)[(lab.ts >= "2026-03-01").to_numpy()]
    out = HERE.parent / "work" / "val_fraud_new.csv"
    pd.DataFrame({"txn_id": va.txn_id, "p_fraud": np.round(v / (v + 50), 10)}).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
