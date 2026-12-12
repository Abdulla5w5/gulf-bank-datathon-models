"""Monotone constraints on the credit blend (cash-flow classifier + monthly hazard), official scorer on four checks.

Idea (fixed in advance, nothing tuned): risk may only rise with lateness and utilisation and only fall with repayment.
Trees then cannot learn reversed steps from a few accounts, which should transfer better to customers never seen
(the 14:00 portfolio). Directions are set from credit logic, not from the data.

Checks (same as the hazard decision in RESULTS.md):
  May 2025 / Nov 2025, all accounts         - train on snapshots whose 6-month outcome is known by the cutoff
  May 2025 / Nov 2025, unseen customers     - the 1-in-5 hashed customer holdout of credit_experiment.py is removed from
                                              training (classifier and hazard) and scored alone. The hash only picks the
                                              holdout; no ID is ever a model input.
Keep the change only if it wins all four. A paired customer-level bootstrap gives a 95% interval on the Nov difference.
Extra diagnostic (not a decision check): Nov 2025 with the customer_months file treated as missing.

  python experiments/credit_monotone.py            (from the kit folder that holds data/, tools/, handover/)
"""
import copy
import hashlib
import sys
import time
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

UP = ["dpd", "dpd_max_3", "dpd_max_6", "dpd_max_12", "late_cnt_6", "late_cnt_12", "ever_90", "util", "util_mean_6",
      "short_pay_cnt_6", "cust_max_dpd", "cust_late_other", "early_prior_late_rate", "early_util_peak_6",
      "flow_underpaid_0.05", "flow_underpaid_0.8"]
DOWN = ["months_since_late", "pay_ratio", "pay_ratio_mean_3", "pay_ratio_min_6", "early_pay_ratio_mean_6"]


def directions(cols, extra=0):
    return [1 if c in UP else -1 if c in DOWN else 0 for c in cols] + [0] * extra


def held_customer(customer):
    # identical rule to credit_experiment.reserved: picks the holdout only
    return int.from_bytes(hashlib.sha256(customer.encode()).digest()[:4], "big") % 5 == 0


def fit_classifier(tr, mono):
    cols = model_columns(tr, "credit")
    levels = {c: sorted(tr[c].astype(str).unique()) for c in CREDIT_CATS}
    model = T.make_model("credit", "sklearn")
    if mono:
        model.set_params(monotonic_cst=directions(cols))
    model.fit(to_matrix(tr, cols, CREDIT_CATS, levels), tr.default_6m.astype(int))
    return {"model": model, "cols": cols, "cats": CREDIT_CATS, "levels": levels, "backend": "sklearn"}


def fit_hazard(cd, cutoff, keep, mono):
    """train.fit_hazard with an account mask (to drop held-out customers) and optional monotone constraints."""
    end = cd.t(cutoff)
    groups = []
    for snapshot in [s for s in cd.months[:end] if s >= T.CREDIT_FIRST_SNAP]:
        t = cd.t(snapshot)
        active = cd.alive(t) & keep
        groups.append((cd.features(t, cashflow=True).loc[active], cd.D[active, t + 1:min(t + 7, end + 1)] >= 90))
    cols = model_columns(groups[0][0], "credit")
    levels = {c: sorted(set().union(*(r[c].astype(str).unique() for r, _ in groups))) for c in CREDIT_CATS}
    n = sum(len(r) * fu.shape[1] for r, fu in groups)          # preallocate like train.fit_hazard (memory)
    matrix, target, offset = np.empty((n, len(cols) + 1), dtype=np.float32), np.empty(n, dtype=np.int8), 0
    for rows, future in groups:
        values = to_matrix(rows, cols, CREDIT_CATS, levels).to_numpy(dtype=np.float32)
        at_risk = np.ones(len(rows), dtype=bool)
        for k, event in enumerate(future.T, start=1):
            stop = offset + at_risk.sum()
            matrix[offset:stop, :-1], matrix[offset:stop, -1], target[offset:stop] = values[at_risk], k, event[at_risk]
            at_risk &= ~event
            offset = stop
    model = T.make_model("credit", "sklearn").set_params(max_iter=140, min_samples_leaf=180)
    if mono:
        model.set_params(monotonic_cst=directions(cols, extra=1))
    model.fit(matrix[:offset], target[:offset])
    return dict(model=model, cols=cols, cats=CREDIT_CATS, levels=levels)


def rows(cd, snaps, keep):
    parts = []
    for s in snaps:
        t = cd.t(s)
        f = cd.features(t, cashflow=True)
        f["default_6m"], f["exposure_kwd"], f["snapshot"] = cd.labels(t), cd.B[:, t], s
        f["customer_id"] = cd.cust_of
        parts.append(f[cd.alive(t) & keep])
    return pd.concat(parts, ignore_index=True)


def evaluate(p, va):
    return S.CreditEval(p.tolist(), va.default_6m.tolist(), va.exposure_kwd.fillna(0).tolist())


def paired_interval(p_new, p_old, va, n=300):
    groups, unique = pd.factorize(va.customer_id, use_na_sentinel=False)
    new, old = evaluate(p_new, va), evaluate(p_old, va)
    rng = np.random.default_rng(42)
    diffs = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))[groups].tolist()
        diffs.append(new.metrics(w)["score"] - old.metrics(w)["score"])
    return np.quantile(diffs, [0.025, 0.975])


def main():
    t0 = time.time()
    cd = CreditData(K / "data")
    held = np.array([isinstance(c, str) and held_customer(c) for c in cd.cust_of])
    everyone = np.ones(len(cd.ids), bool)
    res, nov = {}, {}
    for cutoff in ("2025-05-31", "2025-11-30"):
        snaps = T.training_months(cd.months, cutoff)
        for check, train_keep, val_keep in (("all", everyone, everyone), ("unseen", ~held, held)):
            tr, va = rows(cd, snaps, train_keep), rows(cd, [cutoff], val_keep)
            for name, mono in (("current", False), ("monotone", True)):
                bundle = fit_classifier(tr.drop(columns="customer_id"), mono)
                bundle["hazard"] = fit_hazard(cd, cutoff, train_keep, mono)
                p = T.predict(bundle, va.drop(columns="customer_id"))
                m = evaluate(p, va).metrics()
                res.setdefault(name, {})[(cutoff, check)] = m
                if cutoff == "2025-11-30" and check == "all":
                    nov[name] = (p, bundle)
            print(f"{cutoff} {check}: done ({time.time() - t0:.0f}s)", flush=True)

    keys = [(c, k) for c in ("2025-05-31", "2025-11-30") for k in ("all", "unseen")]
    print("\nvariant   " + "  ".join(f"{c[:7]} {k:6s}" for c, k in keys) + "   (Nov all: skill / loss error)")
    for name, r in res.items():
        line = "  ".join(f"{r[k]['score']:.4f}        " for k in keys)
        print(f"{name:9s} {line} {r[keys[2]]['ap_skill']:.4f} / {r[keys[2]]['lce']:.3f}")
    wins = sum(res["monotone"][k]["score"] > res["current"][k]["score"] for k in keys)
    va = rows(cd, ["2025-11-30"], everyone)
    lo, hi = paired_interval(nov["monotone"][0], nov["current"][0], va)
    print(f"\nmonotone wins {wins}/4 checks; Nov 2025 all-accounts difference 95% interval [{lo:+.4f}, {hi:+.4f}]")
    print("VERDICT:", "KEEP (wins all four)" if wins == 4 else "REJECT (does not win all four)")

    # Diagnostic only: banking file missing at prediction time (customer_months is optional in the organizers' spec).
    nobank = copy.copy(cd)
    nobank._crow = np.full(len(cd.ids), -1)       # exactly what CreditData builds when the file is absent
    blank = rows(nobank, ["2025-11-30"], everyone)
    for name, (_, bundle) in nov.items():
        p = T.predict(bundle, blank.drop(columns="customer_id"))
        m = evaluate(p, blank).metrics()
        print(f"diagnostic, Nov 2025 without customer_months: {name:9s} score {m['score']:.4f} | mean p {p.mean():.4f} "
              f"vs rate {blank.default_6m.mean():.4f}")


if __name__ == "__main__":
    main()
