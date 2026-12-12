"""New credit feature groups on top of the cash-flow model; official scorer on two windows. Keep only what wins both."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
K = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(K / "handover"), str(K / "tools")]
import ds_scoring as S  # noqa: E402
import train as T  # noqa: E402
from features import CREDIT_CATS, CreditData, model_columns, to_matrix  # noqa: E402

cd = CreditData(K / "data")
OPEN = np.array([m.ordinal if pd.notna(m) else np.nan for m in cd.open_month], float)
MONTH_ORD = [pd.Period(m, "M").ordinal for m in cd.months]


def cust_sum(values, mask):
    s = pd.Series(np.where(mask, values, 0.0)).groupby(cd.cust_of).transform("sum")
    return s.to_numpy()


def extra(t):
    D, B, DUE, PAID = cd.D, cd.B, cd.DUE, cd.PAID
    w = lambda M, k: M[:, max(0, t - k + 1):t + 1]
    alive = ~np.isnan(D[:, t])
    g = {}
    with np.errstate(all="ignore"):
        # 1. roll behaviour: how often the account slipped into lateness and how often it cured
        h = np.nan_to_num(w(D, 12), nan=0.0)
        g["roll"] = {"slips_12": ((h[:, 1:] > 0) & (h[:, :-1] == 0)).sum(1),
                     "cures_12": ((h[:, 1:] == 0) & (h[:, :-1] > 0)).sum(1),
                     "arrears_to_due": (np.nansum(w(DUE, 3), 1) - np.nansum(w(PAID, 3), 1)) / np.where(DUE[:, t] > 0, DUE[:, t], np.nan)}
        # 2. credit hunger: the customer's new accounts and limit growth (accounts open by the snapshot only)
        now = MONTH_ORD[t]
        opened = (OPEN <= now)
        new6 = opened & (OPEN > now - 6)
        lim = np.nan_to_num(cd.limit)
        g["hunger"] = {"cust_new_acc_6": cust_sum(new6.astype(float), opened),
                       "cust_total_limit": cust_sum(lim, opened & alive),
                       "cust_bal_growth_3": cust_sum(np.nan_to_num(B[:, t]), alive) / np.where(cust_sum(np.nan_to_num(B[:, max(0, t - 3)]), alive) > 0, cust_sum(np.nan_to_num(B[:, max(0, t - 3)]), alive), np.nan)}
        # 3. liquidity: deposit balance against all the customer's dues; salary regularity
        EB, SAL, CASH = (cd._cust_mat(M) for M in (cd.EB, cd.SAL, cd.CASH))
        tot_due = cust_sum(np.nan_to_num(DUE[:, t]), alive)
        s6 = w(SAL, 6)
        g["liquidity"] = {"deposit_to_all_dues": EB[:, t] / np.where(tot_due > 0, tot_due, np.nan),
                          "salary_cv_6": np.nanstd(s6, 1) / np.nanmean(s6, 1),
                          "months_since_salary": np.where((np.nan_to_num(s6) > 0).any(1), np.argmax((np.nan_to_num(s6) > 0)[:, ::-1], 1), 9),
                          "cash_spike": CASH[:, t] / np.nanmean(CASH[:, max(0, t - 6):t], 1)}
        # 4. sibling distress: any other account of the customer already 90+ or rising
        d_now = np.nan_to_num(D[:, t])
        d_prev = np.nan_to_num(D[:, max(0, t - 1)])
        n90 = cust_sum((d_now >= 90).astype(float), alive) - (d_now >= 90)
        rising = cust_sum(((d_now > d_prev) & (d_now > 0)).astype(float), alive) - ((d_now > d_prev) & (d_now > 0))
        g["siblings"] = {"cust_other_90": n90, "cust_other_rising": rising}
    return {k: pd.DataFrame(v) for k, v in g.items()}


def rows(snaps, groups):
    parts = []
    for s in snaps:
        t = cd.t(s)
        f = cd.features(t, cashflow=True)
        ex = extra(t)
        for gname in groups:
            f = pd.concat([f.reset_index(drop=True), ex[gname].reset_index(drop=True)], axis=1)
        f["default_6m"], f["exposure_kwd"], f["snapshot"] = cd.labels(t), cd.B[:, t], s
        parts.append(f[cd.alive(t)])
    return pd.concat(parts, ignore_index=True)


VARIANTS = {"current": [], "roll": ["roll"], "hunger": ["hunger"], "liquidity": ["liquidity"], "siblings": ["siblings"],
            "all four": ["roll", "hunger", "liquidity", "siblings"]}
res = {}
for cutoff in ("2025-05-31", "2025-11-30"):
    snaps = T.training_months(cd.months, cutoff)
    for name, groups in VARIANTS.items():
        tr, va = rows(snaps, groups), rows([cutoff], groups)
        cols = model_columns(tr, "credit")
        lv = {c: sorted(tr[c].astype(str).unique()) for c in CREDIT_CATS}
        p = T.make_model("credit", "sklearn").fit(to_matrix(tr, cols, CREDIT_CATS, lv), tr.default_6m).predict_proba(to_matrix(va, cols, CREDIT_CATS, lv))[:, 1]
        m = S.CreditEval(p.tolist(), va.default_6m.tolist(), va.exposure_kwd.fillna(0).tolist()).metrics()
        res.setdefault(name, []).append((m["score"], m["ap_skill"], m["lce"]))
    print("window", cutoff, "done", flush=True)
b = res["current"]
for n, r in res.items():
    win = n != "current" and all(r[i][0] > b[i][0] for i in range(2))
    print(f"{n:10s} May {r[0][0]:.4f}  Nov {r[1][0]:.4f}  mean {np.mean([x[0] for x in r]):.4f}  (Nov skill {r[1][1]:.4f}, lce {r[1][2]:.3f})" + ("  WINS BOTH" if win else ""))
