"""A genuinely different third model for the credit blend: regularised logistic regression; official scorer.

Why: the blend has two gradient-boosted trees that make similar errors. A linear model on quantile-normalised features
(plus missing flags and one-hot categories) fails differently, so averaging can improve ranking. Pre-set, nothing tuned:
  blend3 = equal thirds of cash-flow classifier, hazard model and logistic regression (C=0.05).
Keep only if blend3 beats the current 50/50 blend on all four checks.

  python experiments/credit_logreg.py            # all four checks
  python experiments/credit_logreg.py --screen   # the two Nov 2025 checks only (quick screen)
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, QuantileTransformer

warnings.filterwarnings("ignore")
K = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(K / "handover"), str(K / "tools"), str(K / "experiments")]
import credit_monotone as M  # noqa: E402  (rows, fit_classifier, fit_hazard, evaluate, paired_interval)
import train as T  # noqa: E402
from features import CREDIT_CATS, CreditData, model_columns, to_matrix  # noqa: E402


def fit_logreg(tr):
    cols = model_columns(tr, "credit")
    levels = {c: sorted(tr[c].astype(str).unique()) for c in CREDIT_CATS}
    X = to_matrix(tr, cols, CREDIT_CATS, levels)
    num = [c for c in cols if c not in CREDIT_CATS]
    cat = [c for c in cols if c in CREDIT_CATS]
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"),
                              QuantileTransformer(n_quantiles=200, output_distribution="normal", subsample=200_000,
                                                  random_state=0)), num),
        ("miss", MissingIndicator(features="missing-only", error_on_new=False), num),
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value=-1),
                              OneHotEncoder(handle_unknown="ignore")), cat),
    ])
    noinf = FunctionTransformer(lambda d: d.replace([np.inf, -np.inf], np.nan))   # ratios with a zero denominator
    model = make_pipeline(noinf, prep, LogisticRegression(C=0.05, max_iter=1000))
    model.fit(X, tr.default_6m.astype(int))
    return {"model": model, "cols": cols, "cats": CREDIT_CATS, "levels": levels}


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
            X = va.drop(columns="customer_id")
            clf = T.predict(M.fit_classifier(tr.drop(columns="customer_id"), False), X)
            haz = T.predict_hazard(M.fit_hazard(cd, cutoff, train_keep, False), X)
            lr = T.predict(fit_logreg(tr.drop(columns="customer_id")), X)
            for name, q in (("current", 0.5 * (clf + haz)), ("blend3", (clf + haz + lr) / 3), ("logreg", lr)):
                m = M.evaluate(q, va).metrics()
                res.setdefault(name, {})[(cutoff, check)] = m
                if cutoff == "2025-11-30" and check == "all":
                    nov[name] = q
            print(f"{cutoff} {check}: done ({time.time() - t0:.0f}s)", flush=True)

    keys = [(c, k) for c in cutoffs for k in ("all", "unseen")]
    print("\nvariant   " + "  ".join(f"{c[:7]} {k:6s}" for c, k in keys) + "   (Nov all: skill / loss error)")
    nk = ("2025-11-30", "all")
    for name, r in res.items():
        line = "  ".join(f"{r[k]['score']:.4f}        " for k in keys)
        print(f"{name:9s} {line} {r[nk]['ap_skill']:.4f} / {r[nk]['lce']:.3f}")
    wins = sum(res["blend3"][k]["score"] > res["current"][k]["score"] for k in keys)
    va = M.rows(cd, ["2025-11-30"], everyone)
    lo, hi = M.paired_interval(nov["blend3"], nov["current"], va)
    print(f"\nblend3 wins {wins}/{len(keys)} checks; Nov 2025 all-accounts difference 95% interval [{lo:+.4f}, {hi:+.4f}]")
    if screen:
        print("SCREEN:", "PASS -> run the full four checks" if wins == 2 else "FAIL -> reject")
    else:
        print("VERDICT:", "KEEP (wins all four)" if wins == 4 else "REJECT (does not win all four)")


if __name__ == "__main__":
    main()
