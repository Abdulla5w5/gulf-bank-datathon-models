"""Test customer-group averaging on the overdue specialist."""
import sys
import runpy
import json
from pathlib import Path
import pandas as pd
import numpy as np

from credit_stress import ROOT, T, reserved
from early import fit_group_models
from roll import state, train_state


def compare(data, scorer):
    cd = T.CreditData(data)
    metric = runpy.run_path(str(scorer))["CreditEval"]
    held = cd.acc.customer_id.map(reserved)
    folder = ROOT / "work" / "stress"
    frames = {}
    for t in range(cd.t(T.CREDIT_FIRST_SNAP), cd.t("2025-11-30") + 1):
        overdue = cd.alive(t) & (cd.D[:, t] > 0)
        rows = state(cd, t).loc[overdue].copy()
        rows["target"] = cd.labels(t)[overdue]
        frames[t] = rows
    results = []
    for date in ("2025-11-30", "2025-05-31"):
        t = cd.t(date)
        train = pd.concat([frames[cd.t(m)] for m in T.training_months(cd.months, date)])
        for unseen in (False, True):
            key = f"{date}-{unseen}"
            tr = train.loc[~held.loc[train.index].to_numpy()] if unseen else train
            active = cd.alive(t) & (held.to_numpy() if unseen else True)
            ids = cd.ids[active]
            late = cd.D[active, t] > 0
            with np.load(folder / f"{key}.npz") as saved:
                np.testing.assert_array_equal(ids, saved["ids"])
                raw = saved["p"]
            group = np.load(folder / f"group-{key}.npy")
            base = raw.copy()
            base[~late] += np.minimum(1, raw[~late] / .1) * (group[~late] - raw[~late]) / 3
            x = tr.drop(columns="target")
            valid = frames[t].loc[ids[late], x.columns]
            owners = cd.acc.loc[x.index, "customer_id"]
            single = train_state(x, tr.target).predict_proba(valid)[:, 1]
            models = fit_group_models(x, tr.target, owners)
            average = np.mean([model.predict_proba(valid)[:, 1] for model in models], axis=0)
            np.save(folder / f"late_group-{key}.npy", average)
            result = dict(date=date, unseen=unseen)
            for name, specialist in (("base", single), ("groups", average), ("combined", (average + single)/2)):
                p = base.copy()
                p[late] = (2 * raw[late] + specialist)/3
                scores = metric(p.tolist(), cd.labels(t)[active].tolist(), cd.B[active,t].tolist()).metrics()
                result[name] = {k:scores[k] for k in ("score", "ap", "lce")}
            print(key, result, flush=True)
            results.append(result)
    Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
