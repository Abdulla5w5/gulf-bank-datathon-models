"""Credit v3 candidates on 6 checks: full May/Nov 2025 + new-portfolio-like subgroup (Mass, salary<1000) in each."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
K = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(K / "handover"), str(K / "tools")]
import ds_scoring as S  # noqa: E402
import train as T  # noqa: E402
from features import CREDIT_CATS, CreditData, model_columns, to_matrix  # noqa: E402

cd = CreditData(K / "data")
cust = pd.read_csv(K / "data" / "customers.csv", dtype={"customer_id": str}).set_index("customer_id")
res = {}
for cutoff in ("2025-05-31", "2025-11-30"):
    tr = T.credit_rows(cd, T.training_months(cd.months, cutoff), cashflow=True)
    va = T.credit_rows(cd, [cutoff], cashflow=True)
    cols = model_columns(tr, "credit")
    lv = {c: sorted(tr[c].astype(str).unique()) for c in CREDIT_CATS}
    Xtr, Xva = to_matrix(tr, cols, CREDIT_CATS, lv), to_matrix(va, cols, CREDIT_CATS, lv)
    hz = T.predict_hazard(T.fit_hazard(cd, cutoff), va)
    base = T.make_model("credit", "sklearn").fit(Xtr, tr.default_6m).predict_proba(Xva)[:, 1]
    # bagging: 5 fits on customer bootstraps (variance reduction, steadier calibration)
    owners = cd.acc.customer_id.reindex(tr.account_id).to_numpy()
    uo, inv = np.unique(owners.astype(str), return_inverse=True)
    bag = []
    for seed in range(5):
        cnt = np.bincount(np.random.default_rng(seed).integers(len(uo), size=len(uo)), minlength=len(uo))[inv]
        bag.append(T.make_model("credit", "sklearn").set_params(random_state=seed).fit(Xtr, tr.default_6m, sample_weight=cnt).predict_proba(Xva)[:, 1])
    bagged = np.mean(bag, axis=0)
    import lightgbm as lgb
    lg = T.make_model("credit", "lightgbm").fit(Xtr, tr.default_6m).predict_proba(Xva)[:, 1]
    preds = {"current (base+hazard)": (base + hz) / 2, "bagged base + hazard": (bagged + hz) / 2,
             "base+hazard+lgbm (thirds)": (base + hz + lg) / 3, "bagged+hazard+lgbm": (bagged + hz + lg) / 3}
    c = cust.reindex(cd.acc.customer_id.reindex(va.account_id).to_numpy())
    sub = ((c.segment == "Mass") & (c.monthly_salary < 1000)).to_numpy()
    for name, p in preds.items():
        for part, m in (("full", np.ones(len(va), bool)), ("like-new", sub)):
            r = S.CreditEval(p[m].tolist(), va.default_6m[m].tolist(), va.exposure_kwd.fillna(0)[m].tolist()).metrics()
            res.setdefault(name, {})[f"{cutoff[:7]} {part}"] = r["score"]
    print("done", cutoff, flush=True)
keys = list(next(iter(res.values())))
print(f"{'variant':28s} " + " ".join(f"{k:>17s}" for k in keys))
base = res["current (base+hazard)"]
for n, r in res.items():
    wins = sum(r[k] > base[k] for k in keys)
    print(f"{n:28s} " + " ".join(f"{r[k]:17.4f}" for k in keys) + ("" if n.startswith("current") else f"   wins {wins}/6"))
