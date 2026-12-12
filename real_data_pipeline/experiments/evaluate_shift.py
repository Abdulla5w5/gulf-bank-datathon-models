"""Run after credit_stress.py, using the same kit data and official scoring module."""
import argparse
import json
import runpy

import numpy as np
import pandas as pd

from pathlib import Path
from credit_stress import ROOT, T, reserved
from credit_experiment import score_difference
from credit_shift import shifts


def evaluate(data, scorer):
    metric = runpy.run_path(str(scorer))["CreditEval"]
    cd = T.CreditData(data)
    folder = ROOT / "work" / "stress"
    owners = cd.acc.customer_id
    months = T.training_months(cd.months, "2025-11-30")
    frames = []
    for month in months + ["2025-11-30"]:
        rows = T.credit_rows(cd, [month], cashflow=True)
        frames.append(rows.join(shifts(cd, cd.t(month)), on="account_id", validate="one_to_one"))
    rows = pd.concat(frames, ignore_index=True)
    reserved_rows = rows.account_id.map(owners.map(reserved))
    results = []
    for cutoff in ("2025-11-30", "2025-05-31"):
        mature = rows.snapshot.isin(T.training_months(cd.months, cutoff))
        for unseen in (False, True):
            train = rows[mature & ~reserved_rows] if unseen else rows[mature]
            valid = rows[(rows.snapshot == cutoff) & (reserved_rows if unseen else True)]
            model = T.fit("credit", train, "default_6m", T.CREDIT_CATS, "sklearn")
            extra = T.predict(model, valid)
            with np.load(folder / f"{cutoff}-{unseen}.npz") as saved:
                np.testing.assert_array_equal(saved["ids"], valid.account_id)
                base = saved["p"]
            blended = (2 * base + extra) / 3
            focused = base + np.minimum(1, base / .1) * (extra - base) / 3
            high = base >= .10
            ranked = base.copy()
            ranks = pd.Series(blended[high]).rank(method="average").to_numpy() - 1
            if high.any():
                ranked[high] = np.interp(ranks, np.arange(high.sum()), np.sort(base[high]))
            metrics = {}
            for name, p in (("baseline", base), ("shift", blended), ("focused", focused), ("ranked", ranked)):
                metrics[name] = metric(p.tolist(), valid.default_6m.tolist(), valid.exposure_kwd.tolist())
            result = dict(cutoff=cutoff, unseen=unseen, accounts=len(valid))
            for name, evaluator in metrics.items():
                scores = evaluator.metrics()
                result[name] = {k: scores[k] for k in ("score", "ap", "lce")}
            print(result, flush=True)
            if cutoff == "2025-11-30" and not unseen:
                result["paired_interval"] = score_difference(
                    {"handover": metrics["baseline"], "expanded": metrics["shift"]},
                    valid.account_id.map(owners))
            results.append(result)
            Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("scorer", type=Path)
    args = parser.parse_args()
    evaluate(args.data, args.scorer)
