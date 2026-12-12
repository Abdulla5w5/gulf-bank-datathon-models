"""Overdue-account paths: progression, recovery, and aligned rolling severity."""
import json
import sys
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from credit_stress import ROOT, T, reserved
from roll import state, train_state


def path_features(cd, t):
    f = state(cd, t)
    stage = f.stage_0
    z = pd.DataFrame(index=f.index)
    z["level_two"] = stage >= 2
    z["level_three"] = stage >= 3
    z["rising"] = f.roll_0
    z["declining"] = stage < f.stage_1
    z["stuck"] = stage == f.stage_1
    z["zero"] = f.paid_0.eq(0)
    z["under"] = f.paid_0.clip(0,1)
    z["covered"] = f.paid_0 >= 1
    z["short_term"] = f.unpaid_run.clip(0,3)
    z["recurrence"] = f.prior_cures.clip(0,4)
    z["persistent"] = (f.roll_0 + f.roll_1 + f.roll_2) / np.maximum(stage,1)
    z["late_rate"] = f.late_rate
    z["loan_load"] = f.load.clip(0,1)
    z["family_load"] = f.all_load.clip(0,1)
    z["card"] = f.card
    z["card_util"] = f.card * f.util.clip(0,1.5)
    z["card_change"] = f.card * f.util_change.clip(-.5,.5)
    z["private"] = f.private
    z["linked"] = f.sibling_count
    z["linked_default"] = f.other_defaults
    for j in range(3):
        income = f[f"income_{j}"]
        reserve = f[f"reserve_{j}"]
        z[f"low_{j}"] = income < .8
        z[f"gap_{j}"] = (1 - income).clip(0,1)
        z[f"negative_{j}"] = reserve < 0
        z[f"drained_{j}"] = reserve <= .01
        z[f"buffer_{j}"] = reserve.clip(-.6,1)
        z[f"cash_{j}"] = f[f"cash_share_{j}"]
        z[f"sibling_{j}"] = f[f"other_roll_{j}"]
        z[f"missed_{j}"] = f[f"other_miss_{j}"]
        z[f"lag_{j}"] = f[f"other_stage_{j}"].clip(0,3)
    z["multi_shock"] = z.low_0 & z.low_1
    z["shock_start"] = z.low_0 & ~z.low_1
    z["restored"] = ~z.low_0 & z.low_1
    z["simultaneous"] = f.roll_0 * f.other_roll_0
    z["zero_roll"] = z.zero * f.roll_0
    z["advanced_zero"] = z.level_two & z.zero
    z["new_and_stable"] = (stage == 1) & ~z.low_0 & (f.other_stage_0 == 0)
    return z.astype(float)


def compare(data, scorer):
    cd = T.CreditData(data)
    metric = runpy.run_path(str(scorer))["CreditEval"]
    held = cd.acc.customer_id.map(reserved)
    folder = ROOT / "work" / "stress"
    frames = {}
    for t in range(cd.t(T.CREDIT_FIRST_SNAP), cd.t("2025-11-30")+1):
        active = cd.alive(t) & (cd.D[:,t] > 0)
        frame = path_features(cd,t).loc[active].copy()
        frame["y"] = cd.labels(t)[active]
        frames[t] = frame
    results = []
    for date in ("2025-11-30", "2025-05-31"):
        t = cd.t(date)
        train = pd.concat([frames[cd.t(m)] for m in T.training_months(cd.months, date)])
        for unseen in (False, True):
            key = f"{date}-{unseen}"
            tr = train[~held.loc[train.index].to_numpy()] if unseen else train
            active = cd.alive(t) & (held.to_numpy() if unseen else True)
            late = cd.D[active,t] > 0
            with np.load(folder / f"{key}.npz") as file:
                np.testing.assert_array_equal(file["ids"], cd.ids[active])
                raw = file["p"]
            base = (2 * raw + np.load(folder / f"late-{key}.npy")) / 3
            group = np.load(folder / f"group-{key}.npy")
            base[~late] += np.minimum(1, base[~late]/.1) * (group[~late] - base[~late])/3
            x = tr.drop(columns="y")
            valid = frames[t].loc[cd.ids[active][late], x.columns]
            logistic = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                     LogisticRegression(C=.1,max_iter=500))
            simple = HistGradientBoostingClassifier(max_iter=130, max_leaf_nodes=5, learning_rate=.06,
                                                     min_samples_leaf=60, l2_regularization=5,
                                                     early_stopping=False, random_state=42)
            result = dict(date=date,unseen=unseen)
            for name, model in (("logistic", logistic), ("tree",simple)):
                prob = model.fit(x, tr.y).predict_proba(valid)[:,1]
                np.save(folder / f"path-{name}-{key}.npy",prob)
                p = base.copy()
                p[late] = (3*base[late] + prob)/4
                scores = metric(p.tolist(),cd.labels(t)[active].tolist(),cd.B[active,t].tolist()).metrics()
                result[name] = {k:scores[k] for k in ("score","ap","lce")}
            print(key,result,flush=True)
            results.append(result)
    Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
