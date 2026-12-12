import sys, warnings; warnings.filterwarnings("ignore"); from pathlib import Path; import numpy as np, pandas as pd
K = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(K/"handover"), str(K/"tools")]
import ds_scoring as S, train as T
from features import FRAUD_CATS, LABEL_DELAY_DAYS, fraud_table, model_columns, to_matrix
lab = fraud_table(K/"data"); lab = lab[lab.is_fraud.notna()]; res = {}
TINY = ["tiny_1h", "tiny_24h", "tiny_7d"]
for start, end in (("2025-12-01", "2026-03-01"), ("2026-03-01", "2026-06-01")):
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    tr = lab[(lab.ts < s) & (lab.ts + pd.Timedelta(days=LABEL_DELAY_DAYS) <= s)]; va = lab[(lab.ts >= s) & (lab.ts < e)]
    w = np.log1p(tr.amount.to_numpy()); w = w / w.mean()
    for name, drop in (("current", TINY), ("+ card-testing features", [])):
        cols = [c for c in model_columns(tr, "fraud") if c not in drop]; lv = {c: sorted(tr[c].astype(str).unique()) for c in FRAUD_CATS}
        p = T.make_model("fraud", "sklearn").fit(to_matrix(tr, cols, FRAUD_CATS, lv), tr.is_fraud.astype(int), sample_weight=w).predict_proba(to_matrix(va, cols, FRAUD_CATS, lv))[:, 1]
        ev = S.FraudEval((p * va.amount.to_numpy()).tolist(), va.is_fraud.astype(int).tolist(), va.amount.tolist())
        r = ev.metrics()
        sw = np.where(va.tiny_24h.to_numpy() > 0, 3.0, 1.0)          # new portfolio: ~3x more payments after a tiny one
        rs = ev.metrics(sw.tolist(), with_ap=False)
        res.setdefault(name, []).append((r["score"], rs["score"]))
for n, r in res.items():
    print(f"{n:24s} original: Dec-Feb {r[0][0]:.4f} Mar-May {r[1][0]:.4f} | new-portfolio-like (3x card testing): Dec-Feb {r[0][1]:.4f} Mar-May {r[1][1]:.4f}"
          + ("  SCENARIO WINS BOTH" if n != "current" and all(r[i][1] > res["current"][i][1] for i in range(2)) else ""))
