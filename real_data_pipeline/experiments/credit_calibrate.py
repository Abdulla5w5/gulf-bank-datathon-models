"""Calibration of the final credit blend, fitted only on training data (out-of-fold); official scorer on four checks.

Why: ranking skill is flat (0.649-0.652) across every variant; the score moves through the loss-calibration penalty.
Idea (fixed in advance, nothing tuned on a check window):
  1. Split the TRAINING customers into 3 groups (hashed customer_id; the hash only picks folds, never a feature).
  2. For each group, fit the current blend on the other two and predict the group's training rows -> out-of-fold p.
  3. Fit a calibrator mapping out-of-fold p to the 6-month default, weighted by exposure (the penalty is on p x balance):
       isotonic  - monotone step function (sklearn IsotonicRegression, out_of_bounds="clip")
       platt     - logistic regression on logit(p)
       centered  - isotonic, then linear interpolation through the midpoint of each flat step (strictly increasing, so the
                   ranking and therefore the AP skill stay exactly as they are; the scorer treats tied p as one block)
  4. Apply it to the full blend's predictions at the check snapshot.
Keep a variant only if it beats the current blend on all four checks (May / Nov 2025, all accounts / unseen customers).

  python experiments/credit_calibrate.py            (from the kit folder that holds data/, tools/, handover/)
"""
import hashlib
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
K = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(K / "handover"), str(K / "tools"), str(K / "experiments")]
import credit_monotone as M  # noqa: E402  (shared helpers: rows, fit_classifier, fit_hazard, evaluate, paired_interval)
import train as T  # noqa: E402
from features import CreditData  # noqa: E402

FOLDS = 3


def fold_of(customer):
    if not isinstance(customer, str):
        return 0
    return int.from_bytes(hashlib.sha256(("fold:" + customer).encode()).digest()[4:8], "big") % FOLDS


def fit_blend(cd, tr, cutoff, keep):
    bundle = M.fit_classifier(tr.drop(columns="customer_id"), False)
    bundle["hazard"] = M.fit_hazard(cd, cutoff, keep, False)
    return bundle


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def calibrators(cd, snaps, cutoff, train_keep):
    tr = M.rows(cd, snaps, train_keep)
    acc_fold = np.array([fold_of(c) for c in cd.cust_of])
    row_fold = np.array([fold_of(c) for c in tr.customer_id])
    oof = np.full(len(tr), np.nan)
    for f in range(FOLDS):
        keep = train_keep & (acc_fold != f)
        bundle = fit_blend(cd, tr[row_fold != f], cutoff, keep)
        oof[row_fold == f] = T.predict(bundle, tr[row_fold == f].drop(columns="customer_id"))
    y = tr.default_6m.to_numpy(int)
    w = tr.exposure_kwd.fillna(0).clip(lower=0).to_numpy(float) + 1.0     # +1 KWD so zero-balance rows still count
    iso = IsotonicRegression(y_min=1e-6, y_max=1 - 1e-6, out_of_bounds="clip").fit(oof, y, sample_weight=w)
    platt = LogisticRegression(C=1e6).fit(logit(oof), y, sample_weight=w / w.mean())
    xs = np.array([oof[(iso.predict(oof) == level)].mean() for level in np.unique(iso.predict(oof))])
    ys = np.unique(iso.predict(oof))


    def centered(p):
        p = np.asarray(p, float)
        q = np.interp(p, xs, ys)
        lo, hi = p < xs[0], p > xs[-1]
        q[lo] = ys[0] * p[lo] / xs[0]
        q[hi] = ys[-1] + (p[hi] - xs[-1]) * (1 - ys[-1]) / max(1e-12, 1 - xs[-1])
        return np.clip(q, 1e-6, 1 - 1e-6)

    return {"centered": centered,
            "isotonic": lambda p: np.clip(iso.predict(p), 1e-6, 1 - 1e-6),
            "platt": lambda p: platt.predict_proba(logit(p))[:, 1]}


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
            p = T.predict(fit_blend(cd, M.rows(cd, snaps, train_keep), cutoff, train_keep), va.drop(columns="customer_id"))
            variants = {"current": p}
            for name, cal in calibrators(cd, snaps, cutoff, train_keep).items():
                variants[name] = cal(p)
            for name, q in variants.items():
                m = M.evaluate(q, va).metrics()
                m["mean_p"], m["rate"] = q.mean(), va.default_6m.mean()
                res.setdefault(name, {})[(cutoff, check)] = m
                if cutoff == "2025-11-30" and check == "all":
                    nov[name] = q
            print(f"{cutoff} {check}: done ({time.time() - t0:.0f}s)", flush=True)

    keys = [(c, k) for c in ("2025-05-31", "2025-11-30") for k in ("all", "unseen")]
    print("\nvariant   " + "  ".join(f"{c[:7]} {k:6s}" for c, k in keys) + "   (Nov all: skill / loss error / mean p vs rate)")
    for name, r in res.items():
        line = "  ".join(f"{r[k]['score']:.4f}        " for k in keys)
        n = r[keys[2]]
        print(f"{name:9s} {line} {n['ap_skill']:.4f} / {n['lce']:.3f} / {n['mean_p']:.4f} vs {n['rate']:.4f}")
    va = M.rows(cd, ["2025-11-30"], everyone)
    for name in ("isotonic", "platt", "centered"):
        wins = sum(res[name][k]["score"] > res["current"][k]["score"] for k in keys)
        lo, hi = M.paired_interval(nov[name], nov["current"], va)
        print(f"\n{name} wins {wins}/4 checks; Nov 2025 all-accounts difference 95% interval [{lo:+.4f}, {hi:+.4f}]")
        print(f"VERDICT {name}:", "KEEP (wins all four)" if wins == 4 else "REJECT (does not win all four)")


if __name__ == "__main__":
    main()
