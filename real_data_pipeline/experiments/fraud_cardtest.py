import sys, warnings; warnings.filterwarnings("ignore"); from pathlib import Path; import numpy as np, pandas as pd
sys.path.insert(0, "handover"); import features as F
N = Path.home() / "Downloads/newp_unzip/gulfbank_ds_new_portfolio"
def load(d):
    tx = pd.read_csv(d / "transactions.csv", dtype={"txn_id": str, "account_id": str, "merchant_id": str, "device_id": str})
    tx["ts"] = pd.to_datetime(tx.ts); tx = tx.sort_values(["ts", "txn_id"]).reset_index(drop=True)
    secs = ((tx.ts - pd.Timestamp("2025-01-01")).dt.total_seconds()).to_numpy().astype(np.int64)
    card = F._codes(tx.account_id.to_numpy()); tiny = (tx.amount_kwd < 1).to_numpy(float)
    for w, n in ((3600, "1h"), (86400, "24h"), (7 * 86400, "7d")):
        tx[f"tiny_{n}"] = F._prior(card, secs, tiny, w)[1]
    return tx
for name, d in (("MAIN", Path("data")), ("NEW", N)):
    tx = load(d); test = tx[tx.ts >= "2026-06-01"]; tn = test[test.amount_kwd < 1]
    print(f"\n== {name} test period: tiny payments {len(tn):,} on {tn.account_id.nunique():,} cards | channel {tn.channel.value_counts(normalize=True).round(2).to_dict()}")
    print(f"   tiny per card (cards with any): median {tn.groupby('account_id').size().median()}, 90% {tn.groupby('account_id').size().quantile(.9)}")
    after = test[(test.amount_kwd >= 2) & (test.tiny_24h > 0)]
    print(f"   payments >= 2 KWD with a tiny payment on the card in the previous 24h: {len(after):,} ({len(after)/len(test):.4%}), median amount {after.amount_kwd.median():.1f} vs all {test.amount_kwd.median():.1f}")
    if name == "MAIN":
        lab = tx.merge(pd.read_csv("data/fraud_train_labels.csv", dtype={"txn_id": str}), on="txn_id")
        for c in ("tiny_1h", "tiny_24h", "tiny_7d"):
            g = lab[lab.amount_kwd >= 2].groupby(lab[c] > 0).is_fraud.agg(["mean", "size"])
            print(f"   TRAINING labels, fraud rate of payments >=2 KWD by '{c}>0':", {bool(k): (round(v["mean"], 4), int(v["size"])) for k, v in g.iterrows()})
        print(f"   TRAINING: fraud rate of tiny payments themselves: {lab[lab.amount_kwd < 1].is_fraud.mean():.4f} (n={int((lab.amount_kwd < 1).sum())})")
