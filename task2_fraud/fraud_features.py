"""Extra point-in-time fraud features, on top of features.fraud_table.

Every value for a payment uses that payment and payments with a strictly earlier timestamp (any card). No fraud label is
used as an input, because the new portfolio has none. IDs are only used to group a card's / shop's / device's own past.
"""
import numpy as np
import pandas as pd

from features import _codes, _prior, fraud_table, read

LABEL_FEATURES = ["merchant_fraud_rate", "card_prior_fraud", "device_prior_fraud"]   # not available on a new portfolio
H, D = 3600, 86400


def _last_before(key, secs, val):
    """Value and time of the most recent earlier row (strictly earlier timestamp) with the same key."""
    o = np.lexsort((secs, key))
    k, s, v = key[o], secs[o], val[o]
    new = np.r_[True, (k[1:] != k[:-1]) | (s[1:] != s[:-1])]
    start = np.maximum.accumulate(np.where(new, np.arange(len(k)), 0))
    p = start - 1
    ok = (p >= 0) & (k[np.maximum(p, 0)] == k)
    val_out, t_out = np.full(len(k), np.nan), np.full(len(k), np.nan)
    val_out[o] = np.where(ok, v[np.maximum(p, 0)], np.nan)
    t_out[o] = np.where(ok, s[np.maximum(p, 0)], np.nan)
    return val_out, t_out


def build(data, with_labels=False):
    f = fraud_table(data, with_labels=with_labels)
    f = f.drop(columns=LABEL_FEATURES)
    raw = read(data, "transactions")[["txn_id", "account_id", "merchant_id", "country", "device_id"]]
    t = f[["txn_id"]].merge(raw, on="txn_id", how="left")
    secs = (f.ts - pd.Timestamp("2025-01-01")).dt.total_seconds().to_numpy().astype(np.int64)
    amt = f.amount.to_numpy(float)
    la = np.log1p(amt)
    one = np.ones(len(f))
    acc, mer = t.account_id.to_numpy(), t.merchant_id.to_numpy()
    ch, cat = f.channel.to_numpy(), f.category.to_numpy()
    country = t.country.astype(str).to_numpy()
    card, shop = _codes(acc), _codes(mer)
    present = ch != "online"                       # card physically used
    newm = f.new_merchant.to_numpy(float)
    foreign = f.foreign.to_numpy(float)
    g = {}

    # the card's behaviour by kind of payment
    kinds = {"present": present, "online": ch == "online", "tap": ch == "contactless", "atm": ch == "atm",
             "small_online": (ch == "online") & (amt < 3), "new_present": present & (newm > 0),
             "new_online": (ch == "online") & (newm > 0), "new_tap": (ch == "contactless") & (newm > 0),
             "foreign_present": present & (foreign > 0)}
    for name, m in kinds.items():
        m = m.astype(float)
        for wn, w in (("1h", H), ("24h", D), ("7d", 7 * D), ("30d", 30 * D)):
            if wn in ("1h", "24h") or name in ("new_present", "new_online", "present"):
                c, s = _prior(card, secs, m, w)[1], _prior(card, secs, m * amt, w)[1]
                g[f"{name}_cnt_{wn}"] = c
                if name in ("new_present", "new_online", "present", "small_online"):
                    g[f"{name}_sum_{wn}"] = s
    g["is_present"] = present.astype(float)

    # how unusual is a new shop for this card, and is the rate of new shops rising?
    n_all, new_all = _prior(card, secs, newm)
    n7, new7 = _prior(card, secs, newm, 7 * D)
    n30, new30 = _prior(card, secs, newm, 30 * D)
    old_n, old_new = n_all - n30, new_all - new30
    g["new_rate_old"] = (old_new + 1) / (old_n + 4)
    g["new_rate_7d"] = np.where(n7 > 0, new7 / np.maximum(n7, 1), np.nan)
    g["new_rate_30d"] = np.where(n30 > 0, new30 / np.maximum(n30, 1), np.nan)
    g["new_rate_lift"] = g["new_rate_7d"] - g["new_rate_old"]
    g["cnt_30d"] = n30
    g["pace_7d"] = n7 / np.maximum(n30 / 30 * 7, 0.5)
    g["pace_24h"] = f.cnt_24h.to_numpy(float) / np.maximum(n30 / 30, 0.1)

    # amount against the card's own history in log space, for the same channel group and category
    def dev(key, name):
        n, s = _prior(key, secs, la)
        _, q = _prior(key, secs, la ** 2)
        m = np.where(n > 0, s / np.maximum(n, 1), np.nan)
        sd = np.sqrt(np.clip(np.where(n > 2, q / np.maximum(n, 1) - m ** 2, np.nan), 0.05, None))
        g[f"{name}_n"], g[f"{name}_diff"], g[f"{name}_z"] = n, la - m, (la - m) / sd
    dev(card, "card_log")
    dev(_codes(acc, present.astype(str)), "card_present_log")
    dev(_codes(acc, cat), "card_cat_log")
    dev(shop, "shop_log")
    dev(_codes(cat, ch), "cat_log")
    del g["cat_log_n"], g["card_log_n"], g["shop_log_n"]
    g["new_category"] = (g["card_cat_log_n"] == 0).astype(float)

    # usual hours: share of the card's earlier payments within about 2 hours of this clock time
    hour = f.hour.to_numpy()
    near = np.zeros(len(f))
    for h in range(24):
        c = _prior(card, secs, (hour == h).astype(float))[1]
        d = np.minimum((hour - h) % 24, (h - hour) % 24)
        near += np.where(d <= 2, c, 0)
    g["near_hour_share"] = (near + 5 / 24 * 4) / (n_all + 4)

    # country: share in the last 30 days for all cards, last card-present country and time since it
    cc = _codes(country)
    tot30 = _prior(np.zeros(len(f), np.int64), secs, one, 30 * D)[0]
    g["country_share_30d"] = np.log10((_prior(cc, secs, one, 30 * D)[0] + 1) / (tot30 + 1000))
    pk = np.where(present, card, card + card.max() + 1)        # card-present history, separate from online
    lc, lt = _last_before(pk, secs, cc.astype(float))
    g["present_country_change"] = np.where(present & ~np.isnan(lc), (lc != cc).astype(float), np.nan)
    g["present_gap_h"] = np.where(present, (secs - lt) / H, np.nan)
    cardc = _prior(_codes(acc, country), secs, one, 7 * D)[0]
    g["card_country_cnt_7d"] = cardc

    # shop: busy compared with its own normal, and how many earlier customers were new to it
    m1, _ = _prior(shop, secs, one, H)
    m24, _ = _prior(shop, secs, one, D)
    m30, mnew30 = _prior(shop, secs, newm, 30 * D)
    g["shop_cnt_30d"] = m30
    g["shop_burst_1h"] = m1 / np.maximum(m30 / 720, 0.05)
    g["shop_burst_24h"] = m24 / np.maximum(m30 / 30, 0.2)
    g["shop_new_share_30d"] = (mnew30 + 1) / (m30 + 4)
    samt = _codes(mer, np.round(amt, 2).astype(str))
    g["shop_same_amt_24h"] = _prior(samt, secs, one, D)[0]
    g["card_same_amt_30d"] = _prior(_codes(acc, np.round(amt, 2).astype(str)), secs, one, 30 * D)[0]
    del f["merchant_prior_cnt"]                                # grows with the length of the file

    # device: age, recent activity, other cards recently
    has = t.device_id.notna().to_numpy()
    dv = t.device_id.fillna("").to_numpy()
    dk, dck = _codes(dv), _codes(dv, acc)
    for wn, w in (("24h", D), ("30d", 30 * D)):
        a, b = _prior(dk, secs, one, w)[0], _prior(dck, secs, one, w)[0]
        g[f"device_cnt_{wn}"] = np.where(has, a, np.nan)
        g[f"device_other_{wn}"] = np.where(has, a - b, np.nan)
    ncards_first = (_prior(dck, secs, one)[0] == 0).astype(float)
    g["device_cards_prior"] = np.where(has, _prior(dk, secs, ncards_first)[1], np.nan)
    card_dev = _prior(card, secs, has.astype(float))[1]
    g["card_device_share"] = card_dev / np.maximum(n_all, 1)
    nd = (np.nan_to_num(f.new_device.to_numpy(float)) > 0).astype(float)
    g["new_device_24h"] = _prior(card, secs, nd, D)[1]

    # previous payment
    la_prev, _ = _last_before(card, secs, la)
    g["log_amt_step"] = la - la_prev
    g["max_24h_ratio"] = amt / np.maximum(f.sum_24h.to_numpy(float), 1)

    f["_card"] = acc                                           # groups a card's own past; never a model input
    return pd.concat([f, pd.DataFrame(g, index=f.index).astype("float32")], axis=1)


def rule_score(d):
    """Fraud chance from behaviour that genuine cards almost never show, for kinds of fraud the labels do not contain.
    Fixed limits, one payment at a time; every input is a past-only feature. The final chance is max(model, rule)."""
    r = np.zeros(len(d))

    def put(mask, p):
        np.maximum(r, np.where(np.asarray(mask, bool), p, 0.0), out=r)
    new = d.new_merchant == 1
    # run of taps / card-present payments at shops this card never used, within an hour (lost or stolen card)
    tap = (d.channel.astype(str) == "contactless") & new
    put(tap & (d.new_tap_cnt_1h >= 2), 0.25)
    put(tap & (d.new_tap_cnt_1h >= 3), 0.80)
    put((d.is_present == 1) & new & (d.new_present_cnt_1h >= 4), 0.40)
    put((d.channel.astype(str) == "contactless") & (d.new_tap_cnt_1h >= 4), 0.80)      # still the same run, at a shop the card knew
    # one device paying with several cards within a day
    put(d.device_other_24h >= 2, 0.60)
    put(d.device_other_24h >= 4, 0.90)
    # a shop suddenly much busier than its own normal, with customers it never had
    shop24 = d.shop_burst_24h * np.maximum(d.shop_cnt_30d / 30, 0.2)
    put(new & (shop24 >= 5) & (d.shop_burst_24h >= 5), 0.40)
    put(new & (shop24 >= 8) & (d.shop_burst_24h >= 5), 0.80)
    # many payments on one card in an hour; the same amount again and again
    put(d.cnt_1h >= 6, 0.40)
    put((d.card_same_amt_30d >= 3) & (d.cnt_24h >= 3), 0.30)
    # the same exact amount charged again and again at a card machine within a day
    same = (d.channel.astype(str) == "pos") & (d.amount > 30)
    put(same & (d.card_same_amt_30d >= 1) & (d.cnt_24h >= 1), 0.15)
    put(same & (d.card_same_amt_30d >= 2) & (d.cnt_24h >= 2), 0.80)
    return r
