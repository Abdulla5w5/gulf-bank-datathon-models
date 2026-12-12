"""Compare the pressure model with the incumbent across time and unseen customer folds."""
import argparse
import hashlib
import json
import runpy
from pathlib import Path

import numpy as np

from credit_experiment import split_cohorts
from credit_portfolio_experiment import shift_weights
from train import CREDIT_CATS, CreditData, credit_rows, fit, fit_pressure, fit_history, predict, training_months


def customer_fold(owner):
    return int.from_bytes(hashlib.sha256(owner.encode()).digest()[:4], "big") % 5


def compare(data, scorer, history=False, cashflow=False, blend=False):
    official = runpy.run_path(str(scorer))["CreditEval"]
    cd = CreditData(data)
    owners = cd.acc.customer_id
    if owners.isna().any() or not owners.index.is_unique:
        raise ValueError("Incomplete ownership")
    folds = owners.map(customer_fold)
    train_months = training_months(cd.months, "2025-11-30")
    options = dict(pressure=not blend, history=history, cashflow=history or cashflow or blend)
    train = credit_rows(cd, train_months, **options)
    results = {}
    for stage in ("development", "official_window", "unseen_0", "unseen_1", "unseen_2", "unseen_3", "unseen_4"):
        cutoff = "2025-05-31" if stage == "development" else "2025-11-30"
        months = training_months(cd.months, cutoff)
        tr = train[train.snapshot.isin(months)]
        va = credit_rows(cd, [cutoff], **options)
        if stage != "official_window":
            block = 0 if stage == "development" else int(stage[-1])
            held = set(owners[folds == block])
            tr, va = split_cohorts(tr, va, owners, held, "development" if stage == "development" else "unseen_customers")
        if blend:
            previous = tr.drop(columns=tr.filter(regex="^flow_").columns)
            first = predict(fit("credit", previous, "default_6m", CREDIT_CATS, "sklearn"), va)
            second = predict(fit("credit", tr, "default_6m", CREDIT_CATS, "sklearn"), va)
            predictions = {"previous": first, "cashflow": second, "blend": (first + second) / 2}
        elif history:
            predictions = {"history": predict(fit_history(tr), va)}
        else:
            baseline = fit("credit", tr.drop(columns=tr.filter(regex="^stress_").columns), "default_6m", CREDIT_CATS, "sklearn")
            first = predict(baseline, va)
            pressure = predict(fit_pressure(tr), va)
            predictions = {"cashflow" if cashflow else "incumbent": first,
                           "pressure": pressure, "average": (first + pressure) / 2}
        scores = {}
        for name, p in predictions.items():
            metric = official(p.tolist(), va.default_6m.tolist(), va.exposure_kwd.tolist())
            m = metric.metrics()
            scores[name] = {k: m[k] for k in ("score", "ap", "lce", "loss_ratio")}
            scores[name]["mass_cards_scenario"] = metric.metrics(shift_weights(va).tolist())["score"]
            high = np.where(va.segment != "Mass", 3, 1)
            scores[name]["premium_scenario"] = metric.metrics(high.tolist())["score"]
        results[stage] = dict(training_through=months[-1], cutoff=cutoff, accounts=len(va),
                              defaults=int(va.default_6m.sum()), scores=scores)
        if blend:
            e = va.exposure_kwd.to_numpy()
            y = va.default_6m.to_numpy()
            groups = {"top_balance_quartile": e >= np.quantile(e, 0.75)}
            for column in ("product", "segment"):
                for value in va[column].unique():
                    groups[f"{column}/{value}"] = va[column].eq(value).to_numpy()
            results[stage]["loss_slices"] = {
                group: {
                    "accounts": int(mask.sum()),
                    "actual": float(np.dot(e[mask], y[mask])),
                    "predicted": {name: float(np.dot(e[mask], p[mask])) for name, p in predictions.items()},
                }
                for group, mask in groups.items()
            }
        print(stage, scores, flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--history", action="store_true")
    modes.add_argument("--cashflow", action="store_true")
    modes.add_argument("--blend", action="store_true")
    for arg in ("data", "scorer", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.data, args.scorer, args.history, args.cashflow, args.blend), indent=2) + "\n")
