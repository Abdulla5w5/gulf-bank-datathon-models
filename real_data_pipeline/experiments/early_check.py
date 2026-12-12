"""Compare current-account specialists with the existing overdue blend."""
import sys
import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd

from credit_stress import ROOT, T, reserved
from early import early_features, fit_group_models, blend_current
from roll import train_state, state, blend_overdue


def evaluate(data, scorer):
    cd = T.CreditData(data)
    metric = runpy.run_path(str(scorer))["CreditEval"]
    held = cd.acc.customer_id.map(reserved).to_numpy()
    frames = {}
    for t in range(cd.t(T.CREDIT_FIRST_SNAP), cd.t("2025-11-30") + 1):
        active = cd.alive(t)
        frame = early_features(cd, t).loc[active].copy()
        frame["target"] = cd.labels(t)[active]
        frame["held"] = held[active]
        frames[t] = frame
    results = []
    folder = ROOT / "work" / "stress"
    for date in ("2025-11-30", "2025-05-31"):
        t = cd.t(date)
        train = pd.concat([frames[cd.t(m)] for m in T.training_months(cd.months, date)])
        for unseen in (False, True):
            tr = train[~train.held] if unseen else train
            valid = frames[t]
            if unseen:
                valid = valid[valid.held]
            x = tr.drop(columns=["held", "target"])
            test = valid[x.columns]
            with np.load(folder / f"{date}-{unseen}.npz") as saved:
                np.testing.assert_array_equal(saved["ids"], valid.index)
                raw = saved["p"]
            late = x.stage_0 > 0
            columns = state(cd, t).columns
            overdue = train_state(x.loc[late, columns], tr.target[late])
            dpd = pd.Series(cd.D[:, t], index=cd.ids).loc[valid.index]
            rows = pd.DataFrame({"account_id": valid.index, "dpd": dpd.to_numpy()})
            base = blend_overdue(overdue, cd, t, rows, raw)
            exposure = pd.Series(cd.B[:, t], index=cd.ids).loc[valid.index]
            predictions = {"overdue": base}
            current = test.stage_0 == 0
            fit = x.stage_0 == 0
            model = train_state(x.loc[fit], tr.target[fit])
            p = base.copy()
            p[current] = model.predict_proba(test.loc[current])[:, 1]
            blend = (2 * base + p) / 3
            predictions["current"] = blend
            predictions["income_drop"] = np.where(test.income_0 < .8, blend, base)
            predictions["linked_late"] = np.where(test.other_stage_0 > 0, blend, base)
            owners = cd.acc.loc[x.index[fit], "customer_id"]
            models = fit_group_models(x[fit], tr.target[fit], owners)
            group = base.copy()
            group[current] = np.mean([m.predict_proba(test[current])[:, 1] for m in models], axis=0)
            np.save(folder / f"group-{date}-{unseen}.npy", group)
            np.save(folder / f"late-{date}-{unseen}.npy", 3 * base - 2 * raw)
            predictions["group"] = (2 * base + group) / 3
            predictions["group_smooth"] = blend_current(models, cd, t, rows, base)
            np.testing.assert_allclose(predictions["group_smooth"],
                                       base + np.minimum(1, base / .1) * (group - base) / 3)
            result = dict(date=date, unseen=unseen)
            for name, pred in predictions.items():
                scores = metric(pred.tolist(), valid.target.tolist(), exposure.tolist()).metrics()
                result[name] = {k:scores[k] for k in ("score", "ap", "lce")}
                top = np.argsort(-pred)[:len(pred)//20]
                result[name]["caught"] = int(valid.target.iloc[top].sum())
            results.append(result)
            print(date, unseen, {k:round(result[k]["score"],6) for k in predictions}, flush=True)
    Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]))
