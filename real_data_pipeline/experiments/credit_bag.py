"""Feature-bagged classifier half: 5 copies of the same cash-flow HGB, each split trying a random 50% of features,
different seeds, averaged. Variance reduction without a weaker model family. Pre-set, nothing tuned.
  bag = 0.5 * hazard + 0.5 * mean(5 bagged classifiers)
Keep only if it beats the current 50/50 blend on all four checks.

  python experiments/credit_bag.py --screen   # the two Nov 2025 checks only
  python experiments/credit_bag.py            # all four checks
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
K = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(K / "handover"), str(K / "tools"), str(K / "experiments")]
import credit_monotone as M  # noqa: E402
import train as T  # noqa: E402
from features import CREDIT_CATS, CreditData, model_columns, to_matrix  # noqa: E402


def bagged(tr, X, n=5):
    cols = model_columns(tr, "credit")
    levels = {c: sorted(tr[c].astype(str).unique()) for c in CREDIT_CATS}
    A, B = to_matrix(tr, cols, CREDIT_CATS, levels), to_matrix(X, cols, CREDIT_CATS, levels)
    ps = []
    for seed in range(n):
        model = T.make_model("credit", "sklearn").set_params(max_features=0.5, random_state=seed)
        ps.append(model.fit(A, tr.default_6m.astype(int)).predict_proba(B)[:, 1])
    return np.mean(ps, axis=0)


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
            tr, va = M.rows(cd, snaps, train_keep).drop(columns="customer_id"), M.rows(cd, [cutoff], val_keep)
            X = va.drop(columns="customer_id")
            clf = T.predict(M.fit_classifier(tr, False), X)
            haz = T.predict_hazard(M.fit_hazard(cd, cutoff, train_keep, False), X)
            bag = bagged(tr, X)
            for name, q in (("current", 0.5 * (clf + haz)), ("bag", 0.5 * (bag + haz))):
                m = M.evaluate(q, va).metrics()
                res.setdefault(name, {})[(cutoff, check)] = m
                if cutoff == "2025-11-30" and check == "all":
                    nov[name] = q
            print(f"{cutoff} {check}: done ({time.time() - t0:.0f}s)", flush=True)

    keys = [(c, k) for c in cutoffs for k in ("all", "unseen")]
    nk = ("2025-11-30", "all")
    print("\nvariant   " + "  ".join(f"{c[:7]} {k:6s}" for c, k in keys) + "   (Nov all: skill / loss error)")
    for name, r in res.items():
        print(f"{name:9s} " + "  ".join(f"{r[k]['score']:.4f}        " for k in keys) + f" {r[nk]['ap_skill']:.4f} / {r[nk]['lce']:.3f}")
    wins = sum(res["bag"][k]["score"] > res["current"][k]["score"] for k in keys)
    lo, hi = M.paired_interval(nov["bag"], nov["current"], M.rows(cd, ["2025-11-30"], everyone))
    print(f"\nbag wins {wins}/{len(keys)} checks; Nov 2025 all-accounts difference 95% interval [{lo:+.4f}, {hi:+.4f}]")
    print("SCREEN:" if screen else "VERDICT:", ("PASS" if wins == len(keys) else "FAIL") if screen else
          ("KEEP (wins all four)" if wins == 4 else "REJECT (does not win all four)"))


if __name__ == "__main__":
    main()
