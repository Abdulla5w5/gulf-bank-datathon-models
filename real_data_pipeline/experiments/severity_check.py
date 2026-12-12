"""Use matured stage-three payment cohorts to regularize high-risk credit estimates."""
import json
import runpy
import sys
from pathlib import Path
import numpy as np
from credit_stress import ROOT, T, reserved
from severity import fit_rates, shrink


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
            active = cd.alive(t) & (held if unseen else True)
            dpd = cd.D[active, t]
            paid = cd.PAID[active, t]
            with np.load(folder / f"{key}.npz") as file:
                np.testing.assert_array_equal(file["ids"], cd.ids[active])
                raw = file["p"]
            base = (2 * raw + np.load(folder / f"late-{key}.npy")) / 3
            group = np.load(folder / f"group-{key}.npy")
            base += np.where(dpd == 0, np.minimum(1,base/.1) * (group-base)/3, 0)
            rates = fit_rates(cd, T.training_months(cd.months,date), ~held if unseen else None)
            result = dict(date=date, unseen=unseen, rates=rates.tolist())
            for name, p in (("base", base), ("shrink", shrink(rates,dpd,paid,base))):
                m = metric(p.tolist(), cd.labels(t)[active].tolist(), cd.B[active,t].tolist()).metrics()
                result[name] = {k: m[k] for k in ("score", "ap", "lce")}
            results.append(result)
            print(result, flush=True)
    Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    compare(Path(sys.argv[1]),Path(sys.argv[2]))
