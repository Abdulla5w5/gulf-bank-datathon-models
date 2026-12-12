"""Train both models on the main data and save them in handover/models/.

  python handover/train.py DATA_DIR                 # final models (all labelled history), saved for predict.py
  python handover/train.py DATA_DIR --validate      # honest local check with the official scorer (tools/ds_scoring.py)

Validation follows the kit: credit trains on snapshots up to 2025-05-31 and is checked at 2025-11-30;
fraud trains on payments before 2026-03-01 (labels known by then) and is checked on 2026-03-01 to 2026-05-31.
"""
import argparse
import copy
import json
import runpy
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from features import (CREDIT_CATS, FRAUD_CATS, LABEL_DELAY_DAYS, CreditData, fraud_table,  # noqa: E402
                      model_columns, to_matrix)

CREDIT_FIRST_SNAP = "2024-06-30"
CREDIT_VAL_SNAP = "2025-11-30"
FRAUD_VAL_START = pd.Timestamp("2026-03-01")


def make_model(task, backend):
    if backend == "lightgbm":
        import lightgbm as lgb
        if task == "credit":
            return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
                                      random_state=42, verbose=-1, n_jobs=4)
        return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
                                  random_state=42, verbose=-1, n_jobs=4)
    from sklearn.ensemble import HistGradientBoostingClassifier
    if task == "credit":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100,
                                              l2_regularization=2.0, early_stopping=False, random_state=42)
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=50,
                                          l2_regularization=2.0, early_stopping=False, random_state=42)


def fit(task, rows, label, cats, backend, sample_weight=None):
    cols = model_columns(rows, task)
    levels = {c: sorted(rows[c].astype(str).unique()) for c in cats}
    X = to_matrix(rows, cols, cats, levels)
    model = make_model(task, backend).fit(X, rows[label].astype(int), sample_weight=sample_weight)
    return {"model": model, "cols": cols, "cats": cats, "levels": levels, "backend": backend}


def predict(bundle, rows):
    X = to_matrix(rows, bundle["cols"], bundle["cats"], bundle["levels"])
    p = bundle["model"].predict_proba(X)[:, 1]
    if "exposure_model" in bundle:
        p = 0.5 * (p + bundle["exposure_model"].predict_proba(X)[:, 1])
    if "hazard" in bundle:                          # equal blend with the monthly first-default (hazard) model
        p = 0.5 * (p + predict_hazard(bundle["hazard"], rows))
    return p


def predict_hazard(bundle, rows):
    """P(90+ within six months) = 1 - product over months k=1..6 of (1 - P(first reaching 90+ in month k))."""
    values = to_matrix(rows, bundle["cols"], bundle["cats"], bundle["levels"]).to_numpy(dtype=np.float32)
    x = np.column_stack((values, np.zeros(len(rows), dtype=np.float32)))
    survival = np.ones(len(rows))
    for month in range(1, 7):
        x[:, -1] = month
        survival *= 1 - bundle["model"].predict_proba(x)[:, 1]
    return 1 - survival


def fit_hazard(cd, cutoff):
    """Teammate's monthly hazard model: one row per account, snapshot and follow-up month, until the account first
    reaches 90+ or the cutoff. Uses only outcomes observed by `cutoff`; a missing month counts as not late."""
    end = cd.t(cutoff)
    months = [s for s in cd.months[:end] if s >= CREDIT_FIRST_SNAP]
    groups = []
    for snapshot in months:
        t = cd.t(snapshot)
        active = cd.alive(t)
        groups.append((cd.features(t, cashflow=True).loc[active], cd.D[active, t + 1:min(t + 7, end + 1)] >= 90))
    cols = model_columns(groups[0][0], "credit")
    levels = {c: sorted(set().union(*(r[c].astype(str).unique() for r, _ in groups))) for c in CREDIT_CATS}
    n = sum(len(r) * fu.shape[1] for r, fu in groups)
    matrix, target, offset = np.empty((n, len(cols) + 1), dtype=np.float32), np.empty(n, dtype=np.int8), 0
    for rows, future in groups:
        values = to_matrix(rows, cols, CREDIT_CATS, levels).to_numpy(dtype=np.float32)
        at_risk = np.ones(len(rows), dtype=bool)
        for k, event in enumerate(future.T, start=1):
            stop = offset + at_risk.sum()
            matrix[offset:stop, :-1], matrix[offset:stop, -1], target[offset:stop] = values[at_risk], k, event[at_risk]
            at_risk &= ~event
            offset = stop
    model = make_model("credit", "sklearn").set_params(max_iter=140, min_samples_leaf=180)
    model.fit(matrix[:offset], target[:offset])
    return dict(model=model, cols=cols, cats=CREDIT_CATS, levels=levels)


def add_exposure_model(bundle, rows):
    """A shallower second estimator with capped, training-only exposure weights."""
    X = to_matrix(rows, bundle["cols"], bundle["cats"], bundle["levels"])
    balance = rows.exposure_kwd.clip(lower=0)
    scale = max(1.0, balance.median())
    weights = np.sqrt((balance / scale).clip(0.25, 4.0))
    model = make_model("credit", "sklearn").set_params(max_leaf_nodes=9, max_iter=300, l2_regularization=6)
    bundle["exposure_model"] = model.fit(X, rows.default_6m, sample_weight=weights / weights.mean())


def fit_pressure(rows):
    """Favor relative financial measures for transfer across segments."""
    core = ["dpd", "dpd_max_6", "dpd_d1", "months_since_late", "late_cnt_6",
            "util", "util_d3", "pay_ratio", "pay_ratio_mean_3", "pay_ratio_min_6",
            "short_pay_cnt_6", "spend_to_limit", "salary_drop", "installment_to_salary",
            "cust_max_dpd", "cust_n_accounts", "cust_late_other", "cust_util",
            "months_open", "no_salary_3", "monthly_salary"]
    cols = core + CREDIT_CATS + [c for c in rows if c.startswith(("stress_", "early_"))]
    levels = {c: sorted(rows[c].astype(str).unique()) for c in CREDIT_CATS}
    X = to_matrix(rows, cols, CREDIT_CATS, levels)
    model = make_model("credit", "sklearn").set_params(max_leaf_nodes=11, max_iter=180, l2_regularization=5)
    model.fit(X, rows.default_6m)
    return {"model": model, "cols": cols, "cats": CREDIT_CATS, "levels": levels, "backend": "sklearn"}


def fit_history(rows):
    # DPD within a 30-day band is noisy. Use the number of missed installments.
    exclude = {"dpd", "dpd_d1", "dpd_d3", "dpd_max_3", "dpd_max_6", "dpd_max_12", "cust_max_dpd",
               "age", "tenure_years", "limit", "balance", "end_balance", "salary_now", "spend_mean_3",
               "spend_trend", "debit_spend_3", "end_balance_d3", "debit_count_trend"}
    cols = [c for c in model_columns(rows, "credit") if c not in exclude]
    levels = {c: sorted(rows[c].astype(str).unique()) for c in CREDIT_CATS}
    X = to_matrix(rows, cols, CREDIT_CATS, levels)
    model = make_model("credit", "sklearn").set_params(max_leaf_nodes=10, max_iter=150, l2_regularization=4)
    model.fit(X, rows.default_6m)
    return {"model": model, "cols": cols, "cats": CREDIT_CATS, "levels": levels, "backend": "sklearn"}


def training_months(months, cutoff):
    """Use only snapshots with six consecutive, observed month-ends by cutoff."""
    available = set(pd.to_datetime(months))
    cutoff = pd.Timestamp(cutoff)
    result = []
    for month in months:
        snapshot = pd.Timestamp(month)
        end = snapshot + pd.offsets.MonthEnd(6)
        if month >= CREDIT_FIRST_SNAP and end <= cutoff:
            followup = pd.date_range(snapshot + pd.offsets.MonthEnd(1), end, freq="ME")
            if len(followup) != 6 or not available.issuperset(followup):
                raise ValueError(f"Incomplete monthly history following {month}")
            result.append(month)
    return result


def credit_rows(cd, snaps, *, cashflow=False, pressure=False, history=False):
    parts = []
    for s in snaps:
        t = cd.t(s)
        f = cd.features(t, cashflow=cashflow, pressure=pressure, history=history)
        f["default_6m"] = cd.labels(t)
        f["exposure_kwd"] = cd.B[:, t]
        f["snapshot"] = s
        parts.append(f[cd.alive(t)])
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--backend", default="auto", choices=["auto", "lightgbm", "sklearn"])
    ap.add_argument("--task", default="both", choices=["both", "credit", "fraud", "credit_nocm"])
    a = ap.parse_args()
    backend = a.backend
    if backend == "auto":
        try:
            import lightgbm  # noqa: F401
            backend = "lightgbm"
        except Exception:  # noqa: BLE001
            backend = "sklearn"
    data = Path(a.data)
    out = HERE / "models"
    out.mkdir(exist_ok=True)
    t0 = time.time()

    if a.task in ("both", "credit"):
        cd = CreditData(data)
        months = cd.months
        snaps = training_months(months, CREDIT_VAL_SNAP if a.validate else months[-1])
        tr = credit_rows(cd, snaps, cashflow=True)
        credit_backend = "sklearn" if a.backend == "auto" else a.backend
        bundle = fit("credit", tr, "default_6m", CREDIT_CATS, credit_backend)
        # Hazard blend: won all four checks (full May and Nov 2025 windows, and unseen customers in both).
        bundle["hazard"] = fit_hazard(cd, CREDIT_VAL_SNAP if a.validate else months[-1])
        from roll import blend_overdue, fit_overdue   # overdue specialist (credit-stress branch): won all four checks
        bundle["overdue"] = fit_overdue(cd, snaps)
        print(f"credit: trained on {len(tr):,} rows from {len(snaps)} snapshots, default rate {tr.default_6m.mean():.4f} ({credit_backend}, {time.time() - t0:.0f}s)")
        if a.validate:
            scorer = next(path for directory in (data.resolve().parent / "tools", HERE.parent / "tools")
                          for path in (directory / "ds_scoring.py", directory / "ds_scoring.pyw") if path.is_file())
            credit_eval = runpy.run_path(str(scorer))["CreditEval"]
            va = credit_rows(cd, [CREDIT_VAL_SNAP], cashflow=True)
            p = predict(bundle, va)
            p = blend_overdue(bundle["overdue"], cd, cd.t(CREDIT_VAL_SNAP), va, p)
            m = credit_eval(p.tolist(), va.default_6m.tolist(), va.exposure_kwd.fillna(0).tolist()).metrics()
            base = credit_eval(np.where(va.dpd > 0, va.dpd / 90, 0.01).tolist(), va.default_6m.tolist(), va.exposure_kwd.fillna(0).tolist()).metrics()
            print(f"  CREDIT check {CREDIT_VAL_SNAP}: score {m['score']:.4f} | skill {m['ap_skill']:.4f} | loss error {m['lce']:.3f} | "
                  f"loss ratio {m['loss_ratio']:.2f} | mean p {p.mean():.4f} vs rate {va.default_6m.mean():.4f}  [dpd-only rule: {base['score']:.4f}]")
            (HERE.parent / "work").mkdir(exist_ok=True)
            pd.DataFrame({"account_id": va.account_id, "p_default": p}).to_csv(HERE.parent / "work" / "val_credit.csv", index=False)
        else:
            joblib.dump(bundle, out / "credit.joblib", compress=3)

    if a.task == "credit_nocm" and not a.validate:
        # Fallback for a portfolio without customer_months.csv: same blend, trained with the banking data treated as
        # absent so it learns from what it will get. predict.py uses it only when that file is missing.
        nobank = copy.copy(CreditData(data))
        nobank._crow = np.full(len(nobank.ids), -1)       # exactly what CreditData builds when the file is absent
        snaps = training_months(nobank.months, nobank.months[-1])
        tr = credit_rows(nobank, snaps, cashflow=True)
        bundle = fit("credit", tr, "default_6m", CREDIT_CATS, "sklearn")
        bundle["hazard"] = fit_hazard(nobank, nobank.months[-1])
        joblib.dump(bundle, out / "credit_nocm.joblib", compress=3)
        print(f"credit_nocm: trained on {len(tr):,} rows from {len(snaps)} snapshots ({time.time() - t0:.0f}s)")

    if a.task in ("both", "fraud"):
        t1 = time.time()
        ft = fraud_table(data)
        lab = ft[ft.is_fraud.notna()]
        if a.validate:
            avail = lab.ts + pd.Timedelta(days=LABEL_DELAY_DAYS)
            tr, va = lab[(lab.ts < FRAUD_VAL_START) & (avail <= FRAUD_VAL_START)], lab[lab.ts >= FRAUD_VAL_START]
        else:
            tr = lab
        # The fraud score counts money saved, so payments teach in proportion to log(amount). Chosen because it beat
        # unweighted training on two separate windows (Dec-Feb 0.856 -> 0.866, Mar-May 0.891 -> 0.894).
        weight = np.log1p(tr.amount.to_numpy(float))
        bundle = fit("fraud", tr, "is_fraud", FRAUD_CATS, backend, sample_weight=weight / weight.mean())
        print(f"fraud: trained on {len(tr):,} payments, {int(tr.is_fraud.sum())} frauds ({backend}, {time.time() - t1:.0f}s)")
        if a.validate:
            sys.path.insert(0, str(HERE.parent / "tools"))
            import ds_scoring as S
            p = predict(bundle, va)
            y, amt = va.is_fraud.astype(int).tolist(), va.amount.tolist()
            for name, pr in (("p x amount", p * va.amount.to_numpy()), ("probability", p), ("amount only", va.amount.to_numpy())):
                m = S.FraudEval(pr.tolist(), y, amt).metrics()
                print(f"  FRAUD check {name:12s}: score {m['score']:.4f} | caught {m['caught']:.0f}/{m['fraud']:.0f} frauds in {m['alerts']} reviews | net {m['net_kwd']:,.0f} KWD")
            v = p * va.amount.to_numpy()
            pd.DataFrame({"txn_id": va.txn_id, "p_fraud": np.round(v / (v + 50.0), 10)}).to_csv(HERE.parent / "work" / "val_fraud.csv", index=False)
        else:
            joblib.dump(bundle, out / "fraud.joblib", compress=3)

    if not a.validate and a.task in ("both", "fraud"):
        (out / "trained.json").write_text(json.dumps({"backend": backend, "data": str(data), "seconds": round(time.time() - t0)}, indent=2))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
