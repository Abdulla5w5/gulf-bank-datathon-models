"""Check whether a linked card's utilization and payment fraction help overdue accounts."""
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from credit_stress import ROOT, T, reserved
from roll import state, train_state


def card_features(cd, t):
    values = state(cd, t)
    owner = pd.factorize(cd.cust_of)[0]
    limit = np.maximum(cd.limit, 1)
    card = values.card.to_numpy().astype(bool)
    for lag in range(3):
        j = t - lag
        balance = cd.B[:, j-1]
        for name, v in {
            "spend": cd.SPEND[:, j] / limit,
            "prior_util": balance / limit,
            "repaid": cd.PAID[:, j] / np.maximum(balance, 1),
        }.items():
            v = np.where(card, v, np.nan)
            values[f"{name}_{lag}"] = v
            values[f"owner_{name}_{lag}"] = np.bincount(owner, np.nan_to_num(v))[owner]
    return values


def compare(data, scorer):
    cd = T.CreditData(data)
    metric = runpy.run_path(str(scorer))["CreditEval"]
    held = cd.acc.customer_id.map(reserved)
    frames = {}
    for t in range(cd.t(T.CREDIT_FIRST_SNAP), cd.t("2025-11-30")+1):
        active = cd.alive(t) & (cd.D[:, t] > 0)
        frame = card_features(cd, t).loc[active].copy()
        frame["y"] = cd.labels(t)[active]
        frames[t] = frame
    results = []
    for cutoff in ("2025-11-30", "2025-05-31"):
        t = cd.t(cutoff)
        train = pd.concat([frames[cd.t(m)] for m in T.training_months(cd.months, cutoff)])
        for unseen in (False, True):
            tr = train.loc[~held.loc[train.index].to_numpy()] if unseen else train
            valid = frames[t]
            if unseen:
                valid = valid.loc[held.loc[valid.index].to_numpy()]
            model = train_state(tr.drop(columns="y"), tr.y)
            active = cd.alive(t) & (held.to_numpy() if unseen else True)
            current = cd.D[active,t] > 0
            with np.load(ROOT / "work" / "stress" / f"{cutoff}-{unseen}.npz") as cached:
                np.testing.assert_array_equal(cd.ids[active], cached["ids"])
                p = cached["p"]
            np.testing.assert_array_equal(cd.ids[active][current], valid.index)
            extra = model.predict_proba(valid.drop(columns="y"))[:,1]
            p[current] = (2*p[current] + extra)/3
            scores = metric(p.tolist(), cd.labels(t)[active].tolist(), cd.B[active,t].tolist()).metrics()
            result = dict(cutoff=cutoff, unseen=unseen, score=scores["score"], ap=scores["ap"], lce=scores["lce"])
            results.append(result)
            print(result, flush=True)
    Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
