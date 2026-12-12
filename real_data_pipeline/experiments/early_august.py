"""Extra chronological check with overlapping outcome windows."""
import sys
import runpy
import json
from pathlib import Path

import numpy as np
from credit_stress import T, ROOT, baseline
from early import fit_current, blend_current
from roll import fit_overdue, blend_overdue, fit_timing, blend_timing


def evaluate(data, scorer):
    cd = T.CreditData(data)
    metric = runpy.run_path(str(scorer))["CreditEval"]
    date = "2025-08-31"
    t = cd.t(date)
    months = T.training_months(cd.months, date)
    valid = T.credit_rows(cd, [date], cashflow=True)
    cache = ROOT / "work" / "stress" / f"{date}-False.npz"
    if cache.exists():
        with np.load(cache) as saved:
            np.testing.assert_array_equal(saved["ids"], valid.account_id)
            p = saved["p"]
    else:
        valid, p = baseline(cd, date, False)
    overdue = blend_overdue(fit_overdue(cd, months), cd, t, valid, p)
    current = blend_current(fit_current(cd, months), cd, t, valid, overdue)
    timing = blend_timing(fit_timing(cd, T.CREDIT_FIRST_SNAP, date), cd, t, valid, current)
    result = {}
    for name, pred in (("overdue", overdue), ("group_smooth", current), ("timing", timing)):
        scores = metric(pred.tolist(), valid.default_6m.tolist(), valid.exposure_kwd.tolist()).metrics()
        result[name] = {k: scores[k] for k in ("score", "ap", "lce")}
        result[name]["caught"] = int(valid.default_6m.iloc[np.argsort(-pred)[:len(pred)//20]].sum())
    print(result)
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]))
