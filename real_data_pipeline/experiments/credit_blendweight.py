"""Blend weight and blend form of the credit model, chosen on TRAINING data only (out-of-fold); official scorer, four checks.

The blend is a fixed 50/50 average of the cash-flow classifier and the monthly hazard model. Ranking skill is where the
score can still move, and the blend weight changes ranking. Variants:
  oof_weight - weight w in {0.0, 0.1, ..., 1.0} on the classifier, picked by the mean official score over the last six
               training snapshots, using out-of-fold predictions (3 customer folds). Nothing from the check window.
  logit_avg  - pre-set: equal average in logit space instead of probability space (rewards agreement of both models).
  rank_cal   - pre-set: equal average of the two models' within-snapshot percentile ranks for ORDER, then each account
               gets the 50/50 probability of the account at that rank (same values, reordered); tests ranking alone.
Keep a variant only if it beats the current blend on all four checks.

  python experiments/credit_blendweight.py            (from the kit folder that holds data/, tools/, handover/)
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
K = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(K / "handover"), str(K / "tools"), str(K / "experiments")]
import credit_calibrate as C  # noqa: E402  (fold_of)
import credit_monotone as M  # noqa: E402  (rows, fit_classifier, fit_hazard, evaluate, paired_interval)
import train as T  # noqa: E402
from features import CreditData  # noqa: E402

GRID = np.round(np.arange(0, 1.01, 0.1), 1)


def parts(cd, tr, cutoff, keep, rows):
    clf = M.fit_classifier(tr.drop(columns="customer_id"), False)
    haz = M.fit_hazard(cd, cutoff, keep, False)
    X = rows.drop(columns="customer_id")
    return T.predict(clf, X), T.predict_hazard(haz, X)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def oof_weight(cd, snaps, cutoff, train_keep):
    tr = M.rows(cd, snaps, train_keep)
    acc_fold = np.array([C.fold_of(c) for c in cd.cust_of])
    row_fold = np.array([C.fold_of(c) for c in tr.customer_id])
    a, b = np.full(len(tr), np.nan), np.full(len(tr), np.nan)
    for f in range(C.FOLDS):
        a[row_fold == f], b[row_fold == f] = parts(cd, tr[row_fold != f], cutoff, train_keep & (acc_fold != f), tr[row_fold == f])
    last = sorted(tr.snapshot.unique())[-6:]
    score = {}
    for w in GRID:
        p = w * a + (1 - w) * b
        score[w] = np.mean([M.evaluate(p[(tr.snapshot == s).to_numpy()], tr[tr.snapshot == s]).metrics()["score"] for s in last])
    best = max(GRID, key=lambda w: score[w])
    print("  OOF scores by weight: " + " ".join(f"{w:.1f}:{score[w]:.4f}" for w in GRID) + f" -> {best:.1f}", flush=True)
    return best


def main():
    t0 = time.time()
    cd = CreditData(K / "data")
    held = np.array([isinstance(c, str) and M.held_customer(c) for c in cd.cust_of])
    everyone = np.ones(len(cd.ids), bool)
    res, nov = {}, {}
    for cutoff in ("2025-05-31", "2025-11-30"):
        snaps = T.training_months(cd.months, cutoff)
        for check, train_keep, val_keep in (("all", everyone, everyone), ("unseen", ~held, held)):
            va = M.rows(cd, [cutoff], val_keep)
            a, b = parts(cd, M.rows(cd, snaps, train_keep), cutoff, train_keep, va)
            current = 0.5 * (a + b)
            w = oof_weight(cd, snaps, cutoff, train_keep)
            ra, rb = a.argsort().argsort() / len(a), b.argsort().argsort() / len(b)
            order = (0.5 * (ra + rb)).argsort(kind="stable")
            rank_cal = np.empty(len(current))
            rank_cal[order] = np.sort(current)
            variants = {"current": current, "oof_weight": w * a + (1 - w) * b,
                        "logit_avg": 1 / (1 + np.exp(-0.5 * (logit(a) + logit(b)))), "rank_cal": rank_cal}
            for name, q in variants.items():
                m = M.evaluate(q, va).metrics()
                m["mean_p"], m["rate"] = q.mean(), va.default_6m.mean()
                res.setdefault(name, {})[(cutoff, check)] = m
                if cutoff == "2025-11-30" and check == "all":
                    nov[name] = q
            print(f"{cutoff} {check}: done, oof weight {w:.1f} ({time.time() - t0:.0f}s)", flush=True)

    keys = [(c, k) for c in ("2025-05-31", "2025-11-30") for k in ("all", "unseen")]
    print("\nvariant     " + "  ".join(f"{c[:7]} {k:6s}" for c, k in keys) + "   (Nov all: skill / loss error / mean p vs rate)")
    for name, r in res.items():
        line = "  ".join(f"{r[k]['score']:.4f}        " for k in keys)
        n = r[keys[2]]
        print(f"{name:11s} {line} {n['ap_skill']:.4f} / {n['lce']:.3f} / {n['mean_p']:.4f} vs {n['rate']:.4f}")
    va = M.rows(cd, ["2025-11-30"], everyone)
    for name in ("oof_weight", "logit_avg", "rank_cal"):
        wins = sum(res[name][k]["score"] > res["current"][k]["score"] for k in keys)
        lo, hi = M.paired_interval(nov[name], nov["current"], va)
        print(f"\n{name} wins {wins}/4 checks; Nov 2025 all-accounts difference 95% interval [{lo:+.4f}, {hi:+.4f}]")
        print(f"VERDICT {name}:", "KEEP (wins all four)" if wins == 4 else "REJECT (does not win all four)")


if __name__ == "__main__":
    main()
