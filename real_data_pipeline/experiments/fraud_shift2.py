import sys, warnings; warnings.filterwarnings("ignore"); from pathlib import Path; import numpy as np, pandas as pd
sys.path.insert(0, "handover"); import features as F
N = Path.home() / "Downloads/newp_unzip/gulfbank_ds_new_portfolio"
for name, d in (("MAIN", Path("data")), ("NEW", N)):
    tx = pd.read_csv(d / "transactions.csv", dtype={"txn_id": str, "account_id": str, "merchant_id": str, "device_id": str})
    tx["ts"] = pd.to_datetime(tx.ts); tx = tx.sort_values(["ts", "txn_id"]).reset_index(drop=True)
    secs = ((tx.ts - pd.Timestamp("2025-01-01")).dt.total_seconds()).to_numpy().astype(np.int64); ones = np.ones(len(tx))
    mkey = F._codes(tx.merchant_id.to_numpy())
    m1h, _ = F._prior(mkey, secs, ones, 3600); m30d, _ = F._prior(mkey, secs, ones, 30 * 86400)
    mall, _ = F._prior(mkey, secs, ones)
    test = tx.ts >= "2026-06-01"
    t = tx[test].assign(m1h=m1h[test], m30d=m30d[test], mall=mall[test])
    t["m_burst"] = t.m1h / (t.m30d / 720 + 0.05)          # last-hour volume vs its usual hourly rate
    print(f"\n== {name}: merchant never seen before: {(t.mall == 0).mean():.4f} | merchant burst ratio >10: {(t.m_burst > 10).mean():.4f} | >30: {(t.m_burst > 30).mean():.4f}")
    hot = t[t.m_burst > 30]
    if len(hot):
        print("   burst payments: channel", hot.channel.value_counts(normalize=True).round(2).to_dict(), "| median amount", hot.amount_kwd.median(),
              "| merchants", hot.merchant_id.nunique(), "| cards", hot.account_id.nunique())
    # small 'test' payments followed by a large one on the same card within 24h
    g = t.groupby("account_id")
    print(f"   payments under 1 KWD: {(t.amount_kwd < 1).mean():.4f} | ATM share {(t.channel == 'atm').mean():.4f} | ATM foreign {((t.channel=='atm') & (t.country!='KW')).mean():.4f}")
