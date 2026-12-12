"""Learn from near-misses: an auxiliary 60+ DPD classifier added to the credit blend; official scorer.

Why: only ~3% of accounts reach 90+, so the classifier learns the ranking from few positives. Accounts that reach 60+
but stop short share most of the risk signal and roughly double the positives. Pre-set, nothing tuned:
  clf60  = same cash-flow classifier trained on "60+ at any of the next six month-ends" (same snapshots, no new data)
  r      = (90+ rate) / (60+ rate) in the TRAINING rows only, to put clf60 on the 90+ scale
  aux    = 0.5 * hazard + 0.5 * (0.5 * clf90 + 0.5 * r * clf60)
Keep only if aux beats the current 50/50 blend on all four checks.

  python experiments/credit_aux.py            # all four checks
  python experiments/credit_aux.py --screen   # the two Nov 2025 checks only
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
from features import WINDOW, CreditData  # noqa: E402


def label60(cd, snaps, keep):
    out = []
    for s in snaps:
        t = cd.t(s)
        ahead = np.nan_to_num(cd.D[:, t + 1:t + 1 + WINDOW], nan=0.0)
        out.append((ahead.max(axis=1) >= 60).astype(int)[cd.alive(t) & keep])
    return np.concatenate(out)


def main():
    screen = "--screen" in sys.argv
    t0 = time.time()
    cd = CreditData(K / "data")
    held = np.array([isinstance(c, str) and M.held_customer(c) for c in cd.cust_of])
    everyone = np.ones(len(cd.ids), bool)
    cutoffs = ("2025-11-30",) if screen else ("2025-05-31", "2025-11-30")
    res, nov = {}, {}
    for cutoff in cutoffs:
        snaps = T.training_months(cd.months, cutoff)
        for check, train_keep, val_keep in (("all", everyone, everyone), ("unseen", ~held, held)):
            tr, va = M.rows(cd, snaps, train_keep), M.rows(cd, [cutoff], val_keep)
            y60 = label60(cd, snaps, train_keep)
            assert len(y60) == len(tr) and (y60 >= tr.default_6m.to_numpy()).all()
            X = va.drop(columns="customer_id")
            clf = T.predict(M.fit_classifier(tr.drop(columns="customer_id"), False), X)
            haz = T.predict_hazard(M.fit_hazard(cd, cutoff, train_keep, False), X)
            clf60 = T.predict(M.fit_classifier(tr.drop(columns="customer_id").assign(default_6m=y60), False), X)
            r = tr.default_6m.mean() / y60.mean()
            for name, q in (("current", 0.5 * (clf + haz)), ("aux", 0.5 * haz + 0.5 * (0.5 * clf + 0.5 * r * clf60))):
                m = M.evaluate(q, va).metrics()
                res.setdefault(name, {})[(cutoff, check)] = m
                if cutoff == "2025-11-30" and check == "all":
                    nov[name] = q
            print(f"{cutoff} {check}: done, r={r:.3f} ({time.time() - t0:.0f}s)", flush=True)

    keys = [(c, k) for c in cutoffs for k in ("all", "unseen")]
    nk = ("2025-11-30", "all")
    print("\nvariant   " + "  ".join(f"{c[:7]} {k:6s}" for c, k in keys) + "   (Nov all: skill / loss error)")
    for name, r_ in res.items():
        line = "  ".join(f"{r_[k]['score']:.4f}        " for k in keys)
        print(f"{name:9s} {line} {r_[nk]['ap_skill']:.4f} / {r_[nk]['lce']:.3f}")
    wins = sum(res["aux"][k]["score"] > res["current"][k]["score"] for k in keys)
    va = M.rows(cd, ["2025-11-30"], everyone)
    lo, hi = M.paired_interval(nov["aux"], nov["current"], va)
    print(f"\naux wins {wins}/{len(keys)} checks; Nov 2025 all-accounts difference 95% interval [{lo:+.4f}, {hi:+.4f}]")
    if screen:
        print("SCREEN:", "PASS -> run the full four checks" if wins == 2 else "FAIL -> reject")
    else:
        print("VERDICT:", "KEEP (wins all four)" if wins == 4 else "REJECT (does not win all four)")


if __name__ == "__main__":
    main()
