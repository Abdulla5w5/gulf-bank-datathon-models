"""Evaluate the team blend with an additional credit stress classifier."""
import argparse
import copy
import runpy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from credit_experiment import reserved
import train as T


def baseline(cd, cutoff, unseen):
    owners = cd.acc.customer_id
    held = owners.map(reserved).to_numpy()
    valid = T.credit_rows(cd, [cutoff], cashflow=True)
    if unseen:
        valid = valid.loc[valid.account_id.map(owners).map(reserved)]
    if unseen:
        original = cd.alive
        cd = copy.copy(cd)
        cd.alive = lambda t: original(t) & ~held
    months = T.training_months(cd.months, cutoff)
    rows = T.credit_rows(cd, months, cashflow=True)
    model = T.fit("credit", rows, "default_6m", T.CREDIT_CATS, "sklearn")
    model["hazard"] = T.fit_hazard(cd, cutoff)
    return valid, T.predict(model, valid)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("scorer", type=Path)
    args = parser.parse_args()
    metric = runpy.run_path(str(args.scorer))["CreditEval"]
    cd = T.CreditData(args.data)
    folder = ROOT / "work" / "stress"
    folder.mkdir(parents=True, exist_ok=True)
    for cutoff in ("2025-11-30", "2025-05-31"):
        for unseen in (False, True):
            valid, p = baseline(cd, cutoff, unseen)
            score = metric(p.tolist(), valid.default_6m.tolist(), valid.exposure_kwd.tolist()).metrics()
            print(cutoff, unseen, score["score"], flush=True)
            np.savez(folder / f"{cutoff}-{unseen}.npz", ids=valid.account_id.to_numpy(str), p=p)


if __name__ == "__main__":
    main()
