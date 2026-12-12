"""Select on May, then compare a frozen credit recipe with the incumbent in November."""
import argparse
import json
import runpy
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from credit_experiment import reserved, split_cohorts
from train import CREDIT_CATS, CreditData, add_exposure_model, credit_rows, fit, predict, training_months


def shift_weights(valid):
    # Scenario: twice the representation for credit cards and for Mass customers.
    return (1 + valid["product"].eq("credit_card").astype(int)) * (1 + valid.segment.eq("Mass").astype(int))


def corrected(p, multiplier):
    return p * multiplier / (1 + p * (multiplier - 1))


def calibration_multiplier(p, valid):
    e = valid.exposure_kwd.to_numpy()
    actual = np.dot(e, valid.default_6m)
    target = lambda k: np.dot(e, corrected(p, k)) - actual
    # Shrink toward the unadjusted model and bound the effect of one vintage.
    lo, hi = 0.8, 1.25
    bound = lo if target(lo) >= 0 else hi if target(hi) <= 0 else brentq(target, lo, hi)
    return float(np.sqrt(bound))


def experiment(data, scorer):
    official = runpy.run_path(str(scorer))["CreditEval"]
    cd = CreditData(data)
    owners = cd.acc.customer_id
    if owners.isna().any() or not owners.index.is_unique:
        raise ValueError("Incomplete account ownership")
    held = {c for c in owners.unique() if reserved(c)}
    rows = credit_rows(cd, training_months(cd.months, "2025-11-30"), cashflow=True)
    flow = [c for c in rows if c.startswith("flow_")]
    multipliers = {}
    selected = None
    results = {}
    for stage, cutoff in (("calibration", "2025-02-28"), ("development", "2025-05-31"),
                          ("official_window", "2025-11-30"), ("unseen_customers", "2025-11-30")):
        months = training_months(cd.months, cutoff)
        train, valid = split_cohorts(rows[rows.snapshot.isin(months)], credit_rows(cd, [cutoff], cashflow=True),
                                     owners, held, stage)
        scores = {}
        stage_info = dict(cutoff=cutoff, training_through=months[-1], train_rows=len(train),
                          accounts=len(valid), defaults=int(valid.default_6m.sum()), scores=scores)
        for variant in ("incumbent", "cashflow", "blend"):
            wanted = selected is None or variant == "incumbent" or selected.split("+")[0] == variant
            if variant != "blend":
                if not wanted and not (variant == "cashflow" and selected.startswith("blend")):
                    continue
                inputs = train.drop(columns=flow) if variant == "incumbent" else train
                bundle = fit("credit", inputs, "default_6m", CREDIT_CATS, "sklearn")
            elif wanted:
                add_exposure_model(bundle, train)
            if not wanted:
                continue
            p = predict(bundle, valid)
            if stage == "calibration":
                multipliers[variant] = calibration_multiplier(p, valid)
            if stage == "development":
                feb, may = multipliers[variant], calibration_multiplier(p, valid)
                multipliers[variant] = (min(feb, may) if min(feb, may) > 1 else
                                        max(feb, may) if max(feb, may) < 1 else 1.0)
            options = [(variant, 1.0)]
            if selected and selected.endswith("+cal"):
                options.append((variant + "+cal", multipliers[variant]))
            for name, k in options:
                if selected and name not in ("incumbent", selected):
                    continue
                adjusted = corrected(p, k)
                model = official(adjusted.tolist(), valid.default_6m.tolist(), valid.exposure_kwd.tolist())
                base = model.metrics()
                mix = model.metrics(shift_weights(valid).tolist())
                scores[name] = {key: base[key] for key in ("score", "ap", "lce", "loss_ratio")}
                scores[name]["mix_scenario_score"] = mix["score"]
        if stage == "development":
            selected = max(scores, key=lambda key: min(scores[key]["score"], scores[key]["mix_scenario_score"]))
            if multipliers[selected] != 1:
                selected += "+cal"
        results[stage] = stage_info
        print(stage, selected, scores, flush=True)
    return dict(development_choice=selected, frozen_multipliers=multipliers, stages=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "scorer", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(experiment(args.data, args.scorer), indent=2) + "\n")
