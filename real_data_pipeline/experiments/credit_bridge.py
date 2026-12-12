"""Learn six-month default risk through an observed three-month intermediate state."""
import argparse
import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from credit_stress import ROOT, T, reserved


def fit_bridge(cd, months, cutoff, included):
    # Each transition uses three consecutive month-ends. A default at any
    # intermediate month counts even if the account later recovers.
    end = cd.t(cutoff)
    transitions = []
    for t in range(cd.t(T.CREDIT_FIRST_SNAP), end - 2):
        active = cd.alive(t) & included
        frame = months[t].loc[active].copy()
        frame["default_6m"] = (cd.D[active, t + 1:t + 4] >= 90).any(axis=1).astype(int)
        transitions.append(frame)
    training = pd.concat(transitions, ignore_index=True)
    teacher = T.fit("credit", training, "default_6m", T.CREDIT_CATS, "sklearn")
    # Estimate continuation risk using information at the intermediate date.
    # The final learner only receives features at the original snapshot.
    targets = []
    for t, frame in enumerate(transitions, start=cd.t(T.CREDIT_FIRST_SNAP)):
        middle = months[t + 3].loc[frame.index]
        continuation = T.predict(teacher, middle)
        continuation[~middle.dpd.notna().to_numpy()] = 0
        targets.append(np.where(frame.default_6m.to_numpy(), 1.0, continuation))
    matrix = T.to_matrix(training, teacher["cols"], teacher["cats"], teacher["levels"])
    student = HistGradientBoostingRegressor(loss="poisson", max_iter=160, learning_rate=.05,
                                            max_leaf_nodes=15, min_samples_leaf=100,
                                            l2_regularization=2, early_stopping=False, random_state=42)
    student.fit(matrix, np.concatenate(targets))
    return dict(model=student, cols=teacher["cols"], cats=teacher["cats"], levels=teacher["levels"])


def evaluate(data, scorer):
    metric = runpy.run_path(str(scorer))["CreditEval"]
    cd = T.CreditData(data)
    held = cd.acc.customer_id.map(reserved).to_numpy()
    months = {t: cd.features(t, cashflow=True) for t in range(cd.t(T.CREDIT_FIRST_SNAP), cd.t("2025-11-30") + 1)}
    folder = ROOT / "work" / "stress"
    results = []
    for cutoff in ("2025-11-30", "2025-05-31"):
        t = cd.t(cutoff)
        for unseen in (False, True):
            model = fit_bridge(cd, months, cutoff, ~held if unseen else np.ones_like(held))
            active = cd.alive(t) & (held if unseen else True)
            valid = months[t].loc[active]
            matrix = T.to_matrix(valid, model["cols"], model["cats"], model["levels"])
            bridge = np.clip(model["model"].predict(matrix), 0, 1)
            with np.load(folder / f"{cutoff}-{unseen}.npz") as saved:
                np.testing.assert_array_equal(saved["ids"], valid.account_id)
                base = saved["p"]
            y = cd.labels(t)[active].tolist()
            exposure = cd.B[active, t].tolist()
            result = dict(cutoff=cutoff, unseen=unseen)
            for name, p in (("baseline", base), ("bridge", bridge), ("blend", (base * 2 + bridge) / 3)):
                scores = metric(p.tolist(), y, exposure).metrics()
                result[name] = {k: scores[k] for k in ("score", "ap", "lce")}
            print(result, flush=True)
            results.append(result)
            Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("scorer", type=Path)
    args = parser.parse_args()
    evaluate(args.data, args.scorer)
