import sys, warnings; from pathlib import Path; import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); K = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(K/"handover"), str(K/"tools")]
import ds_scoring as S, train as T
from features import CREDIT_CATS, CreditData, model_columns, to_matrix
cd = CreditData(K/"data"); res = {}
for cutoff in ("2025-05-31", "2025-11-30"):
    va = T.credit_rows(cd, [cutoff], cashflow=True)
    for name, first, recency in (("current (from 2024-06)", "2024-06-30", False), ("from 2024-03", "2024-03-31", False),
                                 ("recency weighted", "2024-06-30", True)):
        T.CREDIT_FIRST_SNAP = first
        tr = T.credit_rows(cd, T.training_months(cd.months, cutoff), cashflow=True)
        cols = model_columns(tr, "credit"); lv = {c: sorted(tr[c].astype(str).unique()) for c in CREDIT_CATS}
        w = None
        if recency:
            order = {s: i for i, s in enumerate(sorted(tr.snapshot.unique()))}
            w = 0.5 + tr.snapshot.map(order).to_numpy() / max(1, len(order) - 1)      # oldest 0.5x .. newest 1.5x
        m = T.make_model("credit", "sklearn").fit(to_matrix(tr, cols, CREDIT_CATS, lv), tr.default_6m, sample_weight=w)
        p = m.predict_proba(to_matrix(va, cols, CREDIT_CATS, lv))[:, 1]
        res.setdefault(name, []).append(S.CreditEval(p.tolist(), va.default_6m.tolist(), va.exposure_kwd.fillna(0).tolist()).metrics()["score"])
base = res["current (from 2024-06)"]
for n, r in res.items():
    print(f"{n:24s} May {r[0]:.4f}  Nov {r[1]:.4f}  mean {np.mean(r):.4f}" + ("  WINS BOTH" if n != "current (from 2024-06)" and all(r[i] > base[i] for i in range(2)) else ""))
