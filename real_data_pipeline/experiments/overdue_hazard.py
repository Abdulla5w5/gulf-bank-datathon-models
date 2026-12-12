"""Run after credit_stress.py and early_check.py with the same kit."""
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from credit_stress import ROOT, T, reserved
from credit_experiment import score_difference
from roll import fit_timing, blend_timing


def compare(data, scorer):
    cd = T.CreditData(data)
    metric = runpy.run_path(str(scorer))["CreditEval"]
    held = cd.acc.customer_id.map(reserved).to_numpy()
    folder = ROOT / "work" / "stress"
    results = []
    for date in ("2025-11-30", "2025-05-31"):
        t = cd.t(date)
        for unseen in (False, True):
            key = f"{date}-{unseen}"
            active = cd.alive(t) & (held if unseen else True)
            rows = pd.DataFrame({"account_id": cd.ids[active], "dpd": cd.D[active, t]})
            current = rows.dpd.eq(0).to_numpy()
            with np.load(folder / f"{key}.npz") as file:
                np.testing.assert_array_equal(file["ids"], rows.account_id)
                raw = file["p"]
            base = (2 * raw + np.load(folder / f"late-{key}.npy")) / 3
            group = np.load(folder / f"group-{key}.npy")
            weight = np.minimum(1, base[current] / .1) / 3
            base[current] += weight * (group[current] - base[current])
            model = fit_timing(cd, T.CREDIT_FIRST_SNAP, date, ~held if unseen else None)
            monthly = blend_timing(model, cd, t, rows, base)
            np.testing.assert_array_equal(monthly[current], base[current])
            result = dict(date=date, unseen=unseen)
            evaluators = {}
            for name, p in (("base", base), ("monthly", monthly)):
                evaluator = metric(p.tolist(), cd.labels(t)[active].tolist(), cd.B[active, t].tolist())
                evaluators[name] = evaluator
                scores = evaluator.metrics()
                result[name] = {k: scores[k] for k in ("score", "ap", "lce")}
            if date == "2025-11-30" and not unseen:
                result["paired_interval"] = score_difference(
                    {"handover": evaluators["base"], "expanded": evaluators["monthly"]}, cd.cust_of[active])
            results.append(result)
            print(result, flush=True)
    Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
