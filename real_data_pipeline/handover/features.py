"""Feature builders for both tasks. Reads only the CSV files (never parquet), uses numpy/pandas only.

Credit: one row per account alive at a month-end snapshot; every feature uses month-ends <= the snapshot.
Fraud:  one row per card payment; every feature uses only payments strictly earlier in time (payments at the same
        second share the same history) and only fraud labels already reported (LABEL_DELAY_DAYS after the payment).
No ID and no row order is ever a model input.
"""
from pathlib import Path

import warnings

import numpy as np
import pandas as pd

WINDOW = 6                    # credit outcome window (month-ends)
LABEL_DELAY_DAYS = 30         # a fraud label is assumed known this long after the payment
warnings.filterwarnings("ignore", category=RuntimeWarning)
IDS = {"account_id": str, "customer_id": str, "txn_id": str, "merchant_id": str, "device_id": str}


def read(data, name, **kw):
    return pd.read_csv(Path(data) / f"{name}.csv", dtype={k: v for k, v in IDS.items()}, **kw)


# ===================================================================================================== credit
CREDIT_CATS = ["product", "employer_type", "segment"]


class CreditData:
    """Wide month-by-account arrays, built once; features(t) / labels(t) slice them at a snapshot index."""

    def __init__(self, data):
        am = read(data, "account_months")
        acc = read(data, "accounts")
        cust = read(data, "customers")
        cm = read(data, "customer_months")
        self.months = sorted(am["month_end"].unique())
        idx = pd.Index(sorted(am["account_id"].unique()), name="account_id")
        piv = lambda col: am.pivot(index="account_id", columns="month_end", values=col).reindex(index=idx, columns=self.months).to_numpy(float)
        self.D, self.B, self.DUE, self.PAID, self.SPEND = (piv(c) for c in ("dpd", "balance", "due", "paid", "spend"))
        self.ids = idx.to_numpy()
        a = acc.set_index("account_id").reindex(idx)
        self.acc = a
        self.cust_of = a["customer_id"].to_numpy()
        self.limit = a["principal_or_limit"].to_numpy(float)
        self.open_month = pd.to_datetime(a["open_date"]).dt.to_period("M")
        c = cust.set_index("customer_id").reindex(a["customer_id"])
        self.cust = c.reset_index(drop=True)
        cidx = pd.Index(sorted(cm["customer_id"].unique()))
        cpiv = lambda col: cm.pivot(index="customer_id", columns="month_end", values=col).reindex(index=cidx, columns=self.months).to_numpy(float)
        rows = cidx.get_indexer(self.cust_of)          # -1 = customer without monthly data
        self._crow = rows
        self.SAL, self.EB, self.DS, self.CASH, self.DC = (cpiv(c) for c in ("salary_credit", "end_balance", "debit_spend", "cash_withdrawn", "debit_count"))

    def t(self, snap):
        return self.months.index(snap)

    def _cust_mat(self, M):
        out = np.full((len(self.ids), M.shape[1]), np.nan)
        ok = self._crow >= 0
        out[ok] = M[self._crow[ok]]
        return out

    def alive(self, t):
        d = self.D[:, t]
        return ~np.isnan(d) & (d < 90)

    def labels(self, t):
        """Official rule (kit.credit_labels): 90+ at any of the next six month-ends; a missing month counts as not late."""
        if t + WINDOW > len(self.months) - 1:
            raise ValueError("snapshot has fewer than six month-ends of follow-up")
        ahead = np.nan_to_num(self.D[:, t + 1:t + 1 + WINDOW], nan=0.0)
        return (ahead.max(axis=1) >= 90).astype(int)

    def features(self, t, *, cashflow=False, pressure=False, history=False):
        D, B, DUE, PAID, SP = self.D, self.B, self.DUE, self.PAID, self.SPEND
        w = lambda M, k: M[:, max(0, t - k + 1):t + 1]
        with np.errstate(all="ignore"):
            f = {}
            f["dpd"] = D[:, t]
            for k in (3, 6, 12):
                f[f"dpd_max_{k}"] = np.nanmax(np.where(np.isnan(w(D, k)), -1, w(D, k)), axis=1)
            for k in (6, 12):
                f[f"late_cnt_{k}"] = np.nansum(w(D, k) > 0, axis=1)
            f["dpd_d1"] = D[:, t] - (D[:, t - 1] if t >= 1 else np.nan)
            f["dpd_d3"] = D[:, t] - (D[:, t - 3] if t >= 3 else np.nan)
            hist = D[:, :t + 1]
            f["ever_90"] = (np.nan_to_num(hist, nan=0) >= 90).any(axis=1).astype(float)
            late = np.nan_to_num(hist, nan=0) > 0
            f["months_since_late"] = np.where(late.any(axis=1), np.argmax(late[:, ::-1], axis=1), 99)
            f["months_on_book"] = (~np.isnan(hist)).sum(axis=1)
            lim = np.where(self.limit > 0, self.limit, np.nan)
            f["balance"] = B[:, t]
            f["limit"] = self.limit
            util = B / lim[:, None]
            f["util"] = util[:, t]
            f["util_d3"] = util[:, t] - (util[:, t - 3] if t >= 3 else np.nan)
            f["util_mean_6"] = np.nanmean(w(util, 6), axis=1)
            f["bal_ratio_3"] = B[:, t] / (B[:, t - 3] if t >= 3 else np.nan)
            pr = np.clip(PAID / np.where(DUE > 0, DUE, np.nan), 0, 5)
            f["pay_ratio"] = pr[:, t]
            f["pay_ratio_mean_3"] = np.nanmean(w(pr, 3), axis=1)
            f["pay_ratio_min_6"] = np.nanmin(np.where(np.isnan(w(pr, 6)), 9, w(pr, 6)), axis=1)
            f["short_pay_cnt_6"] = np.nansum(w(pr, 6) < 0.99, axis=1)
            f["due_to_limit"] = DUE[:, t] / lim
            f["spend_mean_3"] = np.nanmean(w(SP, 3), axis=1)
            f["spend_to_limit"] = f["spend_mean_3"] / lim
            f["spend_trend"] = f["spend_mean_3"] - np.nanmean(SP[:, max(0, t - 5):max(1, t - 2)], axis=1)
            a = self.acc
            f["annual_rate"] = a["annual_rate"].to_numpy(float)
            f["tenor_months"] = a["tenor_months"].to_numpy(float)
            f["installment_to_limit"] = a["installment"].to_numpy(float) / lim
            snap = pd.Period(self.months[t], "M")
            f["months_open"] = np.array([(snap - m).n if pd.notna(m) else np.nan for m in self.open_month], float)
            c = self.cust
            for col in ("age", "monthly_salary", "tenure_years"):
                f[col] = c[col].to_numpy(float)
            # customer's own monthly banking (debit account)
            SAL, EB, DSP, CASH, DC = (self._cust_mat(M) for M in (self.SAL, self.EB, self.DS, self.CASH, self.DC))
            prev_sal = np.nanmean(SAL[:, max(0, t - 6):t], axis=1) if t >= 1 else np.full(len(self.ids), np.nan)
            f["salary_now"] = SAL[:, t]
            f["salary_drop"] = SAL[:, t] / prev_sal
            f["no_salary_3"] = np.nansum(w(SAL, 3) <= 0, axis=1)
            f["end_balance"] = EB[:, t]
            f["end_balance_d3"] = EB[:, t] - (EB[:, t - 3] if t >= 3 else np.nan)
            f["cash_to_salary_3"] = np.nanmean(w(CASH, 3), axis=1) / np.where(prev_sal > 0, prev_sal, np.nan)
            f["debit_spend_3"] = np.nanmean(w(DSP, 3), axis=1)
            f["debit_count_trend"] = DC[:, t] - np.nanmean(DC[:, max(0, t - 6):t], axis=1) if t >= 1 else np.nan
            f["installment_to_salary"] = a["installment"].to_numpy(float) / c["monthly_salary"].to_numpy(float)
        # Six-month risk depends on how long the loan remains exposed and whether
        # recent payment stress is unusual for this particular account.
        with np.errstate(divide="ignore", invalid="ignore"):
            f["early_months_remaining"] = f["tenor_months"] - f["months_open"]
            installment = a["installment"].to_numpy(float)
            f["early_installments_left"] = B[:, t] / np.where(installment > 0, installment, np.nan)
            salary = np.where(f["monthly_salary"] > 0, f["monthly_salary"], np.nan)
            sal_hist = w(SAL, 6) / salary[:, None]
            f["early_salary_fraction"] = sal_hist[:, -1]
            f["early_salary_fraction_3"] = np.nanmean(sal_hist[:, -3:], axis=1)
            f["early_deposit_to_salary"] = EB[:, t] / salary
            f["early_due_to_salary"] = DUE[:, t] / salary
            f["early_pay_ratio_previous"] = pr[:, t - 1] if t else np.nan
            f["early_pay_ratio_mean_6"] = np.nanmean(w(pr, 6), axis=1)
            f["early_util_peak_6"] = np.nanmax(w(util, 6), axis=1)
            observed = np.isfinite(hist).sum(axis=1)
            f["early_prior_late_rate"] = late.sum(axis=1) / np.where(observed > 0, observed, np.nan)
        if cashflow:
            # Compare current behavior with this customer's own preceding months.
            with np.errstate(divide="ignore", invalid="ignore"):
                for name, matrix in (("cash", CASH), ("debit", DSP), ("activity", DC),
                                     ("deposit", EB), ("salary", SAL), ("card_spend", SP)):
                    recent = np.nanmean(w(matrix, 2), axis=1)
                    past = matrix[:, max(0, t - 7):max(0, t - 1)]
                    usual = np.nanmean(past, axis=1) if past.shape[1] else np.full(len(self.ids), np.nan)
                    f[f"flow_{name}_change"] = recent / np.where(usual > 0, usual, np.nan)
                f["flow_cash_fraction"] = CASH[:, t] / np.where(CASH[:, t] + DSP[:, t] > 0, CASH[:, t] + DSP[:, t], np.nan)
                f["flow_net_income"] = (SAL[:, t] - CASH[:, t] - DSP[:, t]) / salary
                f["flow_debit_ticket"] = DSP[:, t] / np.where(DC[:, t] > 0, DC[:, t], np.nan) / salary
                f["flow_cash_income"] = CASH[:, t] / salary
                f["flow_debit_income"] = DSP[:, t] / salary
                f["flow_liquidity_change"] = f["end_balance_d3"] / salary
                due_now = DUE[:, t]
                f["flow_reserve_to_due"] = EB[:, t] / np.where(due_now > 0, due_now, np.nan)
                f["flow_spend_limit_now"] = SP[:, t] / lim
                last_six = w(pr, 6)
                for threshold in (0.05, 0.8):
                    f[f"flow_underpaid_{threshold}"] = np.sum(last_six < threshold, axis=1)
                f["flow_salary_low_count"] = np.sum(sal_hist < 0.8, axis=1)
                f["flow_recovered"] = np.sum((hist[:, :-1] > 0) & (hist[:, 1:] == 0), axis=1)
                f["flow_late_starts"] = np.sum((hist[:, :-1] == 0) & (hist[:, 1:] > 0), axis=1)
        if pressure:
            # Aggregate actual payments across products before comparing them to income.
            customer_codes = pd.factorize(self.cust_of)[0]
            if (customer_codes < 0).any():
                raise ValueError("Missing account owner")
            paid_total = np.bincount(customer_codes, np.nan_to_num(PAID[:, t]))[customer_codes]
            due_total = np.bincount(customer_codes, np.nan_to_num(DUE[:, t]))[customer_codes]
            with np.errstate(divide="ignore", invalid="ignore"):
                f["stress_total_due"] = due_total / salary
                f["stress_outflow"] = (DSP[:, t] + CASH[:, t] + paid_total) / salary
                f["stress_free_income"] = (SAL[:, t] - DSP[:, t] - CASH[:, t] - due_total) / salary
                f["stress_deposit_delta"] = (EB[:, t] - EB[:, t - 1]) / salary if t else np.nan
                f["stress_salary_gap"] = np.nanmax(sal_hist, axis=1) - sal_hist[:, -1]
                f["stress_cash_rate"] = np.nanmean(w(CASH, 6), axis=1) / salary
                f["stress_debit_rate"] = np.nanmean(w(DSP, 6), axis=1) / salary
                f["stress_salary_min"] = np.nanmin(sal_hist, axis=1)
                f["stress_cash_share"] = CASH[:, t] / (DSP[:, t] + CASH[:, t])
                f["stress_share_delta"] = f["stress_cash_share"] - np.nanmean(w(CASH, 6) / (w(DSP, 6) + w(CASH, 6)), axis=1)
                f["stress_balance_min"] = np.nanmin(w(EB, 6), axis=1) / salary
                f["stress_payment_fraction"] = PAID[:, t] / np.where(B[:, t] > 0, B[:, t], np.nan)
                f["stress_spend_ratio"] = SP[:, t] / salary
                f["stress_missing_due"] = (DUE[:, t] - PAID[:, t]) / salary
                spend = np.nansum(w(SP, 3), axis=1)
                f["stress_spend_coverage"] = np.nansum(w(PAID, 3), axis=1) / np.where(spend > 0, spend, np.nan)
                for name, matrix in (("cash", CASH), ("debit", DSP), ("activity", DC)):
                    usual = np.nanmean(w(matrix, 6), axis=1)
                    f[f"stress_{name}_ratio"] = matrix[:, t] / np.where(usual > 0, usual, np.nan)
        if history:
            # Contrast a new disruption with long-standing strain. A customer may
            # have several active accounts, all visible at the same month-end.
            with np.errstate(divide="ignore", invalid="ignore"):
                f["history_payments_due"] = np.ceil(D[:, t] / 30)
                f["history_worst_bucket"] = np.ceil(f["dpd_max_6"] / 30)
                f["history_rolling"] = np.sum(np.diff(w(D, 6), axis=1) >= 30, axis=1)
                f["history_stable_salary"] = np.nanstd(w(SAL, 12), axis=1) / salary
                f["history_shock"] = np.maximum(0, 1 - sal_hist[:, -1])
                f["history_recent_shortfall"] = np.nanmean(np.maximum(0, 1 - sal_hist[:, -3:]), axis=1)
                f["history_months_low"] = np.sum(sal_hist < 0.9, axis=1)
                f["history_bottomed"] = np.sum(w(EB, 6) <= 0, axis=1)
                f["history_peak_drawdown"] = (np.nanmax(w(EB, 6), axis=1) - EB[:, t]) / salary
                f["history_balance_d2"] = (EB[:, t] - EB[:, t-2]) / salary if t >= 2 else np.nan
                f["history_cash_delta"] = (CASH[:, t] - np.nanmean(w(CASH, 6), axis=1)) / salary
                f["history_debit_delta"] = (DSP[:, t] - np.nanmean(w(DSP, 6), axis=1)) / salary
                f["history_late_rate"] = np.mean(w(D, 3) > 0, axis=1)
                f["history_util_delta"] = f["util"] - f["util_mean_6"]
                f["history_liquidity"] = (EB[:, t] + SAL[:, t] - DUE[:, t]) / salary
                f["history_peak_sibling"] = pd.Series(f["dpd_max_6"]).groupby(self.cust_of).transform("max").to_numpy()
        df = pd.DataFrame(f)
        # same customer, same month: other accounts' lateness and total utilisation
        cur = pd.DataFrame({"c": self.cust_of, "dpd": np.nan_to_num(D[:, t], nan=np.nan), "bal": B[:, t], "lim": self.limit,
                            "late": (np.nan_to_num(D[:, t], nan=0) > 0).astype(float), "alive": ~np.isnan(D[:, t])})
        cur = cur[cur["alive"]]
        g = cur.groupby("c")
        agg = pd.DataFrame({"cust_n_accounts": g.size(), "cust_max_dpd": g["dpd"].max(), "cust_late_all": g["late"].sum(),
                            "cust_util": g["bal"].sum() / g["lim"].sum().where(lambda s: s > 0)})
        df = pd.concat([df, agg.reindex(self.cust_of).reset_index(drop=True)], axis=1)
        df["cust_late_other"] = df["cust_late_all"] - (np.nan_to_num(D[:, t], nan=0) > 0)
        df = df.drop(columns="cust_late_all")
        df["product"] = self.acc["product"].astype(str).to_numpy()
        for col in ("employer_type", "segment"):
            df[col] = c[col].astype(str).to_numpy()
        df.insert(0, "account_id", self.ids)
        return df


# ===================================================================================================== fraud
FRAUD_CATS = ["channel", "category"]
_BIG = np.int64(10 ** 9)      # separates groups in int64 sort keys (> any time span in seconds)


def _codes(*cols):
    if len(cols) == 1:
        return pd.factorize(cols[0])[0].astype(np.int64)
    return pd.MultiIndex.from_arrays(cols).factorize()[0].astype(np.int64)


def _prior(key, secs, val, window=None):
    """Count and sum of `val` over rows with the same key and time in [t - window, t) (all history if window is None)."""
    order = np.lexsort((secs, key))
    k, s, v = key[order], secs[order], val[order]
    comp = k * _BIG + s
    right = np.searchsorted(comp, comp, side="left")
    lo = k * _BIG + (np.maximum(s - window, 0) if window else 0)
    left = np.searchsorted(comp, lo, side="left")
    # Running sums restart for every key, so a key's totals never depend on other keys' rows (exact under the
    # organizers' "remove later transactions" check, where other cards' later rows disappear).
    n = len(key)
    start = np.searchsorted(comp, k * _BIG, side="left")          # first sorted index of each row's key
    csg = pd.Series(v).groupby(k).cumsum().to_numpy()
    def upto(i):                                                   # sum of this key's rows at sorted positions < i
        j = i - 1
        return np.where(j >= start, csg[np.maximum(j, 0)], 0.0)
    cnt, tot = np.empty(n), np.empty(n)
    cnt[order], tot[order] = right - left, upto(right) - upto(left)
    return cnt, tot


def _known_labels(key, secs, ev_mask, ev_secs, y):
    """Per row: labelled events with the same key whose label was known strictly before the row's time, and frauds among them."""
    ek, es, ey = key[ev_mask], ev_secs[ev_mask], y[ev_mask]
    o = np.lexsort((es, ek))
    ek, es, ey = ek[o], es[o], ey[o]
    comp = ek * _BIG + es
    hi = np.searchsorted(comp, key * _BIG + secs, side="left")
    lo = np.searchsorted(comp, key * _BIG, side="left")
    cs = np.concatenate([[0.0], np.cumsum(ey)])
    return hi - lo, cs[hi] - cs[lo]


def fraud_table(data, with_labels=True, *, context=False, behavior=False, tickets=False, labeled_only=False):
    """All payments (sorted by time) with point-in-time features. `is_fraud` is NaN where no label exists."""
    tx = read(data, "transactions")
    mer = read(data, "merchants").rename(columns={"country": "m_country"})
    t = tx.merge(mer, on="merchant_id", how="left")
    t["ts"] = pd.to_datetime(t["ts"])
    lab_path = Path(data) / "fraud_train_labels.csv"
    if with_labels and lab_path.exists():
        t = t.merge(read(data, "fraud_train_labels"), on="txn_id", how="left")
    else:
        t["is_fraud"] = np.nan
    if labeled_only:
        # Retain unlabeled history between the first and last known labels.
        t = t[t.ts <= t.loc[t.is_fraud.notna(), "ts"].max()]
    t = t.sort_values(["ts", "txn_id"], kind="stable").reset_index(drop=True)
    origin = pd.Timestamp("2025-01-01")                       # fixed, so removing rows never shifts the clock
    secs = ((t["ts"] - origin).dt.total_seconds()).to_numpy().astype(np.int64)
    amt = t["amount_kwd"].to_numpy(float)
    ones = np.ones(len(t))
    card = _codes(t["account_id"].to_numpy())

    f = pd.DataFrame(index=t.index)
    f["amount"] = amt
    f["log_amount"] = np.log1p(amt)
    f["hour"] = t["ts"].dt.hour
    f["dow"] = t["ts"].dt.dayofweek
    f["is_night"] = f["hour"].isin([0, 1, 2, 3, 4, 5]).astype(int)

    cnt, tot = _prior(card, secs, amt)
    _, sq = _prior(card, secs, amt ** 2)
    with np.errstate(all="ignore"):
        mean = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
        var = np.where(cnt > 1, sq / np.maximum(cnt, 1) - mean ** 2, np.nan)
        f["card_prior_cnt"] = cnt
        f["card_is_new"] = (cnt == 0).astype(int)
        f["card_prior_mean"] = mean
        f["amt_to_mean"] = amt / mean
        f["amt_z"] = (amt - mean) / np.sqrt(np.clip(var, 1, None))
    # previous payment time and largest earlier amount, strictly earlier timestamps
    order = np.lexsort((secs, card))
    k_o, s_o, a_o = card[order], secs[order], amt[order]
    first_tie = np.r_[True, (k_o[1:] != k_o[:-1]) | (s_o[1:] != s_o[:-1])]
    first_card = np.r_[True, k_o[1:] != k_o[:-1]]
    tie_start = np.maximum.accumulate(np.where(first_tie, np.arange(len(k_o)), 0))
    run_max = pd.Series(a_o).groupby(k_o).cummax().to_numpy()
    prev = tie_start - 1
    ok = (prev >= 0) & ~first_card[tie_start]
    pmax, pprev = np.full(len(t), np.nan), np.full(len(t), np.nan)
    pmax[order] = np.where(ok, run_max[np.maximum(prev, 0)], np.nan)
    pprev[order] = np.where(ok, s_o[np.maximum(prev, 0)], np.nan)
    f["card_prior_max"] = pmax
    f["amt_to_max"] = amt / pmax
    f["secs_since_prev"] = secs - pprev

    for name, wsec in (("1h", 3600), ("24h", 86400), ("7d", 7 * 86400)):
        c, s = _prior(card, secs, amt, wsec)
        f[f"cnt_{name}"], f[f"sum_{name}"] = c, s

    def novelty(col, name):
        c, _ = _prior(_codes(t["account_id"].to_numpy(), t[col].astype(str).to_numpy()), secs, ones)
        f[f"card_{name}_prior_cnt"] = c
        f[f"new_{name}"] = ((c == 0) & (cnt > 0)).astype(int)
        return c

    cm = novelty("merchant_id", "merchant")
    cc = novelty("channel", "channel")
    novelty("country", "country")
    f["card_channel_share"] = np.where(cnt > 0, cc / np.maximum(cnt, 1), np.nan)
    f["merchant_prior_cnt"], _ = _prior(_codes(t["merchant_id"].to_numpy()), secs, ones)
    f["foreign"] = (t["country"].astype(str) != "KW").astype(int)
    f["merchant_country_diff"] = (t["country"].astype(str) != t["m_country"].astype(str)).astype(int)
    # streaks: new merchants / foreign payments on this card in the last hour and day (earlier payments only)
    for col, name in (("new_merchant", "new_merch"), ("foreign", "foreign")):
        for wname, wsec in (("1h", 3600), ("24h", 86400)):
            f[f"{name}_{wname}"] = _prior(card, secs, f[col].to_numpy(float), wsec)[1]
    # devices: blank is information; counts only for payments that carry a device
    has_dev = t["device_id"].notna().to_numpy()
    f["has_device"] = has_dev.astype(int)
    dev = t["device_id"].fillna("").to_numpy()
    dev_all, _ = _prior(_codes(dev), secs, ones)
    dev_card, _ = _prior(_codes(dev, t["account_id"].to_numpy()), secs, ones)
    f["device_prior_cnt"] = np.where(has_dev, dev_all, np.nan)
    f["device_other_cards_prior"] = np.where(has_dev, dev_all - dev_card, np.nan)
    f["new_device"] = np.where(has_dev, ((dev_card == 0) & (cnt > 0)).astype(float), np.nan)

    # label-based: only labels already reported (payment time + delay) strictly before this payment
    y = t["is_fraud"].fillna(0).to_numpy(float)
    ev = t["is_fraud"].notna().to_numpy()
    ev_secs = secs + LABEL_DELAY_DAYS * 86400
    n_all, f_all = _known_labels(np.zeros(len(t), np.int64), secs, ev, ev_secs, y)
    prior = np.where(n_all > 0, (f_all + 1) / (n_all + 100), 0.004)
    n_m, f_m = _known_labels(_codes(t["merchant_id"].to_numpy()), secs, ev, ev_secs, y)
    f["merchant_fraud_rate"] = (f_m + 20 * prior) / (n_m + 20)
    _, f_c = _known_labels(card, secs, ev, ev_secs, y)
    f["card_prior_fraud"] = (f_c > 0).astype(int)
    _, f_d = _known_labels(_codes(dev), secs, ev, ev_secs, y)
    f["device_prior_fraud"] = np.where(has_dev, (f_d > 0).astype(float), np.nan)

    f["channel"] = t["channel"].astype(str)
    f["category"] = t["category"].fillna("unknown").astype(str)
    if context or behavior or tickets:
        add_payment_context(f, t, card, secs, amt, dev, has_dev)
    if behavior or tickets:
        add_behavior(f, card, secs, amt)
    f.insert(0, "txn_id", t["txn_id"].to_numpy())
    f["ts"] = t["ts"]
    f["is_fraud"] = t["is_fraud"]
    if tickets:
        from ticket import add_ticket_features
        add_ticket_features(f, t.account_id.to_numpy(), data)
        # Train on labels, but never require historical labels as predictors.
        f.drop(columns=["merchant_fraud_rate", "card_prior_fraud", "device_prior_fraud"], inplace=True)
    return f


def add_payment_context(f, t, card, secs, amount, devices, has_device):
    """Compare each payment with strictly earlier activity in its market."""
    country = _codes(t.country.fillna("unknown").to_numpy())
    channel = _codes(f.channel.to_numpy())
    category = _codes(f.category.to_numpy())
    merchant = _codes(t.merchant_id.to_numpy())
    device = _codes(devices)
    log_amount = np.log1p(amount)
    total = np.searchsorted(secs, secs, side="left")
    for name, key in (("country", country), ("market", _codes(country, channel)),
                      ("merchant", merchant), ("category", category)):
        count, sums = _prior(key, secs, log_amount)
        f[f"ctx_{name}_share"] = (count + 1) / (total + 1)
        f[f"ctx_{name}_price"] = log_amount - sums / np.maximum(count, 1)
    f["ctx_market_rare"] = (f.ctx_market_share < .001).astype(float)
    f["ctx_rounded"] = (np.rint(amount * 1000).astype(np.int64) % 10 == 0).astype(float)
    for name, key in (("card_market", _codes(card, country, channel)),
                      ("card_category", _codes(card, category))):
        count, sums = _prior(key, secs, log_amount)
        f[f"ctx_{name}_count"] = count
        f[f"ctx_{name}_price"] = log_amount - sums / np.maximum(count, 1)
    for name, values in (("rare", f.ctx_market_rare.to_numpy()),
                         ("small", (amount < 2).astype(float)),
                         ("new_device", f.new_device.fillna(0).to_numpy())):
        f[f"ctx_{name}_day"] = _prior(card, secs, values, 86400)[1]
    for name, key in (("country", country), ("channel", channel)):
        same, _ = _prior(_codes(card, key), secs, amount, 86400)
        f[f"ctx_other_{name}_day"] = f.cnt_24h - same
    device_count, _ = _prior(device, secs, amount, 86400)
    card_count, _ = _prior(_codes(card, device), secs, amount, 86400)
    f["ctx_device_day"] = np.where(has_device, device_count, np.nan)
    f["ctx_device_other_day"] = np.where(has_device, device_count - card_count, np.nan)


def add_behavior(f, card, secs, amount):
    """Capture recent sequences of unusual payments before labels have arrived."""
    physical = f.channel.isin(["pos", "contactless", "atm"]).to_numpy()
    foreign = f.foreign.to_numpy(bool)
    log_amount = np.log1p(amount)
    count = f.card_prior_cnt.to_numpy()
    _, sums = _prior(card, secs, log_amount)
    _, squares = _prior(card, secs, log_amount ** 2)
    mean = sums / np.maximum(count, 1)
    deviation = np.sqrt(np.maximum(.1, squares / np.maximum(count, 1) - mean ** 2))
    f["seq_amount_z"] = (log_amount - mean) / deviation
    f["seq_variability"] = deviation
    f["seq_physical_foreign"] = (physical & foreign).astype(float)
    f["seq_domestic_pos"] = ((f.channel == "pos") & ~foreign).astype(float)
    f["seq_high_category"] = (f.ctx_category_price > .75).astype(float)
    f["seq_new_large"] = ((f.new_merchant == 1) & (f.ctx_category_price > .5)).astype(float)
    for name in ("physical_foreign", "domestic_pos", "high_category", "new_large"):
        _, recent = _prior(card, secs, f["seq_" + name].to_numpy(), 7 * 86400)
        f[f"seq_{name}_week"] = recent
    for name, values in (("pos", physical & ~foreign), ("foreign", physical & foreign),
                         ("device", f.new_device.fillna(0).to_numpy()),
                         ("unusual", f.ctx_market_rare.to_numpy())):
        _, past = _prior(card, secs, values.astype(float), 6 * 3600)
        f[f"seq_{name}_6h"] = past
    f["seq_large_24h"] = _prior(card, secs, (f.seq_amount_z.to_numpy() > 1.5).astype(float), 86400)[1]


def model_columns(df, task):
    drop = {"account_id", "txn_id", "ts", "is_fraud", "default_6m", "exposure_kwd", "snapshot"}
    return [c for c in df.columns if c not in drop]


def to_matrix(df, cols, cats, levels):
    """Categoricals as fixed integer codes (levels learned in training; unseen -> -1 -> treated as missing)."""
    X = df[cols].copy()
    for c in cats:
        if c in X:
            X[c] = pd.Categorical(X[c].astype(str), categories=levels[c]).codes.astype(float)
            X.loc[X[c] < 0, c] = np.nan
    return X.astype(float)
