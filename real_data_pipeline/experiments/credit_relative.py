"""Relative-position features for the credit classifier; official scorer, four checks.

Why: training pools 12-18 monthly snapshots while conditions drift (rates, salaries, utilisation levels). A tree split on a
raw level such as util > 0.8 means something different in each month. Each account's percentile within its own snapshot
(and within its product at that snapshot) is drift-free and uses only that month's cross-section: no future data, no IDs.
Pre-set feature list, nothing tuned. Added to the cash-flow classifier only; the hazard half is unchanged.
Keep only if it beats the current blend on all four checks.

  python experiments/credit_relative.py            (from the kit folder that holds data/, tools/, handover/)
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
K = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(K / "handover"), str(K / "tools"), str(K / "experiments")]
import credit_monotone as M  # noqa: E402  (rows, fit_classifier, fit_hazard, evaluate, paired_interval)
import train as T  # noqa: E402
from features import CreditData  # noqa: E402

REL = ["dpd_max_6", "util", "pay_ratio_mean_3", "pay_ratio_min_6", "short_pay_cnt_6", "spend_to_limit", "installment_to_salary",
       "salary_drop", "flow_net_income", "flow_reserve_to_due", "flow_cash_income", "end_balance_d3", "cust_util", "cust_late_other"]


def add_relative(df):
    out = df.copy()
    for c in [c for c in REL if c in df.columns]:
        out[f"rel_{c}"] = df.groupby("snapshot")[c].rank(pct=True)
        out[f"relp_{c}"] = df.groupby(["snapshot", "product"])[c].rank(pct=True)
    return out


def main():
    t0 = time.time()
    cd = CreditData(K / "data")
    held = np.array([isinstance(c, str) and M.held_customer(c) for c in cd.cust_of])
    everyone = np.ones(len(cd.ids), bool)
    res, nov = {}, {}
    for cutoff in ("2025-05-31", "2025-11-30"):
        snaps = T.training_months(cd.months, cutoff)
        for check, train_keep, val_keep in (("all", everyone, everyone), ("unseen", ~held, held)):
            tr, va = M.rows(cd, snaps, train_keep), M.rows(cd, [cutoff], val_keep)
            if check == "unseen":      # ranks of held-out accounts are taken within the full snapshot, like at predict time
                full = add_relative(M.rows(cd, [cutoff], everyone))
                va_rel = full[val_keep[cd.alive(cd.t(cutoff))]].reset_index(drop=True)
                assert va_rel.default_6m.equals(va.default_6m) and len(va_rel) == len(va)
            else:
                va_rel = add_relative(va)
            hazard = T.predict_hazard(M.fit_hazard(cd, cutoff, train_keep, False), va.drop(columns="customer_id"))
            base = T.predict(M.fit_classifier(tr.drop(columns="customer_id"), False), va.drop(columns="customer_id"))
            rel = T.predict(M.fit_classifier(add_relative(tr).drop(columns="customer_id"), False), va_rel.drop(columns="customer_id"))
            for name, q in (("current", 0.5 * (base + hazard)), ("relative", 0.5 * (rel + hazard))):
                m = M.evaluate(q, va).metrics()
                res.setdefault(name, {})[(cutoff, check)] = m
                if cutoff == "2025-11-30" and check == "all":
                    nov[name] = q
            print(f"{cutoff} {check}: done ({time.time() - t0:.0f}s)", flush=True)

    keys = [(c, k) for c in ("2025-05-31", "2025-11-30") for k in ("all", "unseen")]
    print("\nvariant   " + "  ".join(f"{c[:7]} {k:6s}" for c, k in keys) + "   (Nov all: skill / loss error)")
    for name, r in res.items():
        line = "  ".join(f"{r[k]['score']:.4f}        " for k in keys)
        print(f"{name:9s} {line} {r[keys[2]]['ap_skill']:.4f} / {r[keys[2]]['lce']:.3f}")
    wins = sum(res["relative"][k]["score"] > res["current"][k]["score"] for k in keys)
    va = M.rows(cd, ["2025-11-30"], everyone)
    lo, hi = M.paired_interval(nov["relative"], nov["current"], va)
    print(f"\nrelative wins {wins}/4 checks; Nov 2025 all-accounts difference 95% interval [{lo:+.4f}, {hi:+.4f}]")
    print("VERDICT:", "KEEP (wins all four)" if wins == 4 else "REJECT (does not win all four)")


if __name__ == "__main__":
    main()
