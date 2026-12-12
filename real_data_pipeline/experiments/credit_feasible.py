"""Test a timing model restricted to months reachable under 30-day delinquency steps."""
import sys
import runpy
import json
from pathlib import Path

import numpy as np
import pandas as pd
from credit_stress import T, ROOT, reserved
from roll import state, train_state, fit_timing, blend_timing


def fit_reachable(cd, end, include):
    batches = []
    for t in range(cd.t(T.CREDIT_FIRST_SNAP), end):
        active = include & cd.alive(t) & (cd.D[:, t] > 0)
        x = state(cd, t)
        for k in range(1, min(6, end-t) + 1):
            event = cd.D[:, t + k] >= 90
            possible = cd.D[:, t] + 30 * k >= 90
            if np.any(active & ~possible & event):
                raise ValueError("History contradicts the 30-day step assumption")
            selected = active & possible
            frame = x.loc[selected].copy()
            frame["month"] = k
            frame["target"] = event[selected]
            batches.append(frame)
            active &= ~event
    rows = pd.concat(batches, ignore_index=True)
    y = rows.pop("target")
    return train_state(rows, y)


def compare(data, scorer):
    metric = runpy.run_path(str(scorer))["CreditEval"]
    cd = T.CreditData(data)
    held = cd.acc.customer_id.map(reserved).to_numpy()
    folder = ROOT / "work" / "stress"
    results = []
    for date in ("2025-11-30", "2025-05-31"):
        t = cd.t(date)
        for unseen in (False, True):
            key = f"{date}-{unseen}"
            include = ~held if unseen else np.ones_like(held)
            active = cd.alive(t) & (held if unseen else True)
            rows = pd.DataFrame({"account_id": cd.ids[active], "dpd": cd.D[active, t]})
            late = rows.dpd.to_numpy() > 0
            with np.load(folder / f"{key}.npz") as saved:
                np.testing.assert_array_equal(saved["ids"], rows.account_id)
                base = (2 * saved["p"] + np.load(folder / f"late-{key}.npy")) / 3
            group = np.load(folder / f"group-{key}.npy")
            base[~late] += np.minimum(1, base[~late] / .1) * (group[~late] - base[~late]) / 3
            old = fit_timing(cd, T.CREDIT_FIRST_SNAP, date, include)
            reference = blend_timing(old, cd, t, rows, base)
            model = fit_reachable(cd, t, include)
            test = state(cd,t).loc[rows.account_id[late]]
            survival = np.ones(len(test))
            for k in range(1, 7):
                eligible = rows.dpd.to_numpy()[late] + 30 * k >= 90
                hazard = model.predict_proba(test.assign(month=k))[:, 1]
                survival *= 1 - np.where(eligible, hazard, 0)
            candidate = base.copy()
            candidate[late] = (3 * base[late] + (1 - survival)) / 4
            result = dict(date=date, unseen=unseen)
            for name, p in (("reference", reference), ("reachable", candidate)):
                scores = metric(p.tolist(), cd.labels(t)[active].tolist(), cd.B[active, t].tolist()).metrics()
                result[name] = {k: scores[k] for k in ("score", "ap", "lce")}
            print(result, flush=True)
            results.append(result)
    Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
