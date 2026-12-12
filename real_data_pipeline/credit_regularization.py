"""Evaluate two preselected regularization recipes on matured credit snapshots."""
import argparse
import json
import runpy
from pathlib import Path

from credit_transfer import customer_fold
from credit_experiment import split_cohorts
from train import CREDIT_CATS, CreditData, credit_rows, fit, predict, training_months

RECIPES = {
    "regularized": dict(max_leaf_nodes=11, min_samples_leaf=220, l2_regularization=6),
    "monotone": dict(max_leaf_nodes=11, min_samples_leaf=220, l2_regularization=6,
                     monotonic_cst={"dpd": 1, "dpd_max_6": 1}),
}


def compare(data, scorer, output):
    metric = runpy.run_path(str(scorer))["CreditEval"]
    cd = CreditData(data)
    owners = cd.acc.customer_id
    folds = owners.map(customer_fold)
    rows = credit_rows(cd, training_months(cd.months, "2025-11-30"), cashflow=True)
    results = {}
    for stage, cutoff, fold in [
        ("February", "2025-02-28", 0), ("May", "2025-05-31", 0),
        ("November", "2025-11-30", None),
        *((f"unseen_{k}", "2025-11-30", k) for k in range(5)),
    ]:
        eligible = training_months(cd.months, cutoff)
        train = rows[rows.snapshot.isin(eligible)]
        valid = credit_rows(cd, [cutoff], cashflow=True)
        if fold is not None:
            held = set(owners[folds == fold])
            train, valid = split_cohorts(train, valid, owners, held,
                                         "unseen_customers" if stage.startswith("unseen") else "development")
        scores = {}
        for name, params in RECIPES.items():
            bundle = fit("credit", train, "default_6m", CREDIT_CATS, "sklearn", settings=params)
            p = predict(bundle, valid)
            result = metric(p.tolist(), valid.default_6m.tolist(), valid.exposure_kwd.tolist()).metrics()
            scores[name] = {key: result[key] for key in ("score", "ap", "lce", "loss_ratio")}
        results[stage] = scores
        output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(stage, {name: round(score["score"], 4) for name, score in scores.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "scorer", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    compare(args.data, args.scorer, args.output)
