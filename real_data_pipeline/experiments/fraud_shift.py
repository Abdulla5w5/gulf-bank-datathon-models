import sys, warnings; warnings.filterwarnings("ignore"); from pathlib import Path; import numpy as np, pandas as pd
sys.path.insert(0, "handover"); from features import fraud_table
N = Path.home() / "Downloads/newp_unzip/gulfbank_ds_new_portfolio"
out = {}
for name, d in (("MAIN", Path("data")), ("NEW", N)):
    ft = fraud_table(d); ids = pd.read_csv(d / "fraud_test_ids.csv", dtype=str).txn_id
    t = ft[ft.txn_id.isin(ids)]
    tx = pd.read_csv(d / "transactions.csv", dtype={"device_id": str, "account_id": str}).set_index("txn_id").loc[t.txn_id]
    out[name] = t
    print(f"\n== {name}: {len(t):,} test payments, {tx.account_id.nunique():,} cards, {tx.device_id.nunique():,} devices")
    print(" channel:", t.channel.value_counts(normalize=True).round(3).to_dict())
    print(" foreign:", round(t.foreign.mean(), 3), "| top countries:", tx.country.value_counts(normalize=True).head(5).round(3).to_dict())
    print(" has device:", round(t.has_device.mean(), 3), "| device used by other cards before (share of device rows):", round((t.device_other_cards_prior > 0).mean(), 3),
          "| median other-card uses:", t.device_other_cards_prior.median())
    print(" amount quantiles 50/90/99:", t.amount.quantile([.5, .9, .99]).round(1).tolist(), "| night:", round(t.is_night.mean(), 3))
    print(" new merchant:", round(t.new_merchant.mean(), 3), "| new country:", round(t.new_country.mean(), 3), "| new device:", round(np.nanmean(t.new_device), 3))
    print(" cnt_1h>=3:", round((t.cnt_1h >= 3).mean(), 4), "| new_merch_1h>=2:", round((t.new_merch_1h >= 2).mean(), 4), "| foreign_24h>=3:", round((t.foreign_24h >= 3).mean(), 4))
    print(" category top:", t.category.value_counts(normalize=True).head(6).round(3).to_dict())
    print(" cards with first payment in test period:", round(t.card_is_new.mean(), 4))
