"""Fallback credit model for a portfolio that arrives WITHOUT customer_months.csv; official scorer on four checks.

Problem: the current blend learned to lean on the banking (customer_months) features. When that file is missing, every
banking feature is blank, which the model never saw in training: Nov 2025 drops from 0.63 to 0.42 and the mean
prediction falls ~30% below the default rate (calibration penalty).

Idea (nothing tuned): train the same blend (same classifier and hazard settings) on data where customer_months is treated
as absent, so the model learns from what it will actually get. predict.py would use it only when the file is missing.

Checks, all scored with customer_months treated as missing at prediction time (the case this model is for):
  May 2025 / Nov 2025, all accounts; May 2025 / Nov 2025, unseen customers (same 1-in-5 hashed holdout).
Keep only if the fallback wins all four against the current model fed blank banking features.
Also printed: the fallback on the NORMAL data (it must not be used there; shown only to size the gap).

  python experiments/credit_nocm.py            (from the kit folder that holds data/, tools/, handover/)
"""
import copy
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
K = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(K / "handover"), str(K / "tools"), str(K / "experiments")]
import credit_monotone as M  # noqa: E402  (shared helpers: rows, fit_classifier, fit_hazard, evaluate, paired_interval)
import train as T  # noqa: E402
from features import CreditData  # noqa: E402


def without_banking(cd):
    nobank = copy.copy(cd)
    nobank._crow = np.full(len(cd.ids), -1)       # exactly what CreditData builds when the file is absent
    return nobank


def fit_blend(cd, tr, cutoff, keep):
    bundle = M.fit_classifier(tr.drop(columns="customer_id"), False)
    bundle["hazard"] = M.fit_hazard(cd, cutoff, keep, False)
    return bundle


def main():
    t0 = time.time()
    cd = CreditData(K / "data")
    nb = without_banking(cd)
    held = np.array([isinstance(c, str) and M.held_customer(c) for c in cd.cust_of])
    everyone = np.ones(len(cd.ids), bool)
    res, nov = {}, {}
    for cutoff in ("2025-05-31", "2025-11-30"):
        snaps = T.training_months(cd.months, cutoff)
        for check, train_keep, val_keep in (("all", everyone, everyone), ("unseen", ~held, held)):
            va_blank = M.rows(nb, [cutoff], val_keep)
            current = fit_blend(cd, M.rows(cd, snaps, train_keep), cutoff, train_keep)
            fallback = fit_blend(nb, M.rows(nb, snaps, train_keep), cutoff, train_keep)
            for name, bundle in (("current", current), ("fallback", fallback)):
                p = T.predict(bundle, va_blank.drop(columns="customer_id"))
                m = M.evaluate(p, va_blank).metrics()
                m["mean_p"], m["rate"] = p.mean(), va_blank.default_6m.mean()
                res.setdefault(name, {})[(cutoff, check)] = m
                if cutoff == "2025-11-30" and check == "all":
                    nov[name] = (p, bundle)
            print(f"{cutoff} {check}: done ({time.time() - t0:.0f}s)", flush=True)

    keys = [(c, k) for c in ("2025-05-31", "2025-11-30") for k in ("all", "unseen")]
    print("\nscored WITHOUT customer_months")
    print("variant   " + "  ".join(f"{c[:7]} {k:6s}" for c, k in keys) + "   (Nov all: skill / loss error / mean p vs rate)")
    for name, r in res.items():
        line = "  ".join(f"{r[k]['score']:.4f}        " for k in keys)
        n = r[keys[2]]
        print(f"{name:9s} {line} {n['ap_skill']:.4f} / {n['lce']:.3f} / {n['mean_p']:.4f} vs {n['rate']:.4f}")
    wins = sum(res["fallback"][k]["score"] > res["current"][k]["score"] for k in keys)
    va = M.rows(nb, ["2025-11-30"], everyone)
    lo, hi = M.paired_interval(nov["fallback"][0], nov["current"][0], va)
    print(f"\nfallback wins {wins}/4 checks; Nov 2025 all-accounts difference 95% interval [{lo:+.4f}, {hi:+.4f}]")
    print("VERDICT:", "KEEP (wins all four)" if wins == 4 else "REJECT (does not win all four)")

    full = M.rows(cd, ["2025-11-30"], everyone)
    for name, (_, bundle) in nov.items():
        m = M.evaluate(T.predict(bundle, full.drop(columns="customer_id")), full).metrics()
        print(f"reference, Nov 2025 WITH customer_months: {name:9s} score {m['score']:.4f}")


if __name__ == "__main__":
    main()
