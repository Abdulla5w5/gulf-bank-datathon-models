"""Run credit_stress.py first on the same data to generate the team baseline."""
import argparse
import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd

from credit_stress import ROOT, T, reserved
from credit_experiment import score_difference
from roll import blend_overdue, state, train_state


def compare(data, scorer):
    cd = T.CreditData(data)
    metric = runpy.run_path(str(scorer))["CreditEval"]
    held = cd.acc.customer_id.map(reserved).to_numpy()
    frames = {}
    dates = ("2025-11-30", "2025-05-31")
    for t in range(cd.t(T.CREDIT_FIRST_SNAP), cd.t(dates[0]) + 1):
        rows = state(cd, t)
        rows["held"] = held
        rows["y"] = cd.labels(t)
        frames[t] = rows.loc[cd.alive(t)]
    results = []
    for cutoff in dates:
        t = cd.t(cutoff)
        months = T.training_months(cd.months, cutoff)
        training = pd.concat([frames[cd.t(month)] for month in months])
        for unseen in (False, True):
            train = training[~training.held] if unseen else training
            valid = frames[t]
            if unseen:
                valid = valid[valid.held]
            x = train.drop(columns=["held", "y"])
            test = valid[x.columns]
            with np.load(ROOT / "work" / "stress" / f"{cutoff}-{unseen}.npz") as file:
                np.testing.assert_array_equal(valid.index, file["ids"])
                base = file["p"]
            exposure = pd.Series(cd.B[:, t], index=cd.ids).loc[valid.index]
            predictions = {"base": base}
            for name, mask in (("all", x.stage_0 >= 0), ("late", x.stage_0 > 0)):
                active = test.stage_0 > 0 if name == "late" else test.stage_0 >= 0
                model = train_state(x[mask], train.y[mask])
                p = base.copy()
                p[active] = model.predict_proba(test[active])[:, 1]
                predictions[name] = (2 * base + p) / 3
                predictions[name + "_alone"] = p
                if name == "late":
                    current = pd.Series(cd.D[:, t], index=cd.ids).loc[valid.index]
                    rows = pd.DataFrame({"account_id": valid.index, "dpd": current.to_numpy()})
                    deployed = blend_overdue(model, cd, t, rows, base)
                    np.testing.assert_allclose(deployed, predictions[name], atol=1e-14)
                    predictions[name] = deployed
            result = dict(cutoff=cutoff, unseen=unseen, accounts=len(valid),
                          overdue=int((test.stage_0 > 0).sum()))
            evaluators = {}
            for name, p in predictions.items():
                evaluators[name] = metric(p.tolist(), valid.y.tolist(), exposure.tolist())
                scores = evaluators[name].metrics()
                result[name] = {k: scores[k] for k in ("score", "ap", "lce")}
            if cutoff == dates[0] and not unseen:
                owners = cd.acc.loc[valid.index, "customer_id"]
                result["paired_interval"] = score_difference(
                    {"expanded": evaluators["late"], "handover": evaluators["base"]}, owners)
            print(cutoff, unseen, result["late"], result.get("paired_interval"), flush=True)
            results.append(result)
    Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("scorer", type=Path)
    args = parser.parse_args()
    compare(args.data, args.scorer)
