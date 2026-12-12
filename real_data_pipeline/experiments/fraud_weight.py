import sys, warnings; from pathlib import Path; import numpy as np, pandas as pd
warnings.filterwarnings("ignore"); K = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(K/"handover"), str(K/"tools")]
import ds_scoring as S, train as T
from features import FRAUD_CATS, LABEL_DELAY_DAYS, fraud_table, model_columns, to_matrix
lab = fraud_table(K/"data"); lab = lab[lab.is_fraud.notna()]; res = {}
for start, end in (("2025-12-01", "2026-03-01"), ("2026-03-01", "2026-06-01")):
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    tr = lab[(lab.ts < s) & (lab.ts + pd.Timedelta(days=LABEL_DELAY_DAYS) <= s)]; va = lab[(lab.ts >= s) & (lab.ts < e)]
    cols = model_columns(tr, "fraud"); lv = {c: sorted(tr[c].astype(str).unique()) for c in FRAUD_CATS}
    Xtr, Xva = to_matrix(tr, cols, FRAUD_CATS, lv), to_matrix(va, cols, FRAUD_CATS, lv)
    amt = tr.amount.to_numpy()
    for name, w in (("current", None), ("weight sqrt(amount)", np.sqrt(amt) / np.sqrt(amt).mean()), ("weight log(amount)", np.log1p(amt) / np.log1p(amt).mean())):
        p = T.make_model("fraud", "sklearn").fit(Xtr, tr.is_fraud.astype(int), sample_weight=w).predict_proba(Xva)[:, 1]
        r = S.FraudEval((p * va.amount.to_numpy()).tolist(), va.is_fraud.astype(int).tolist(), va.amount.tolist()).metrics()
        res.setdefault(name, []).append(r["score"])
    print(f"window {start}: train {len(tr):,}, check {len(va):,} ({int(va.is_fraud.sum())} frauds)", flush=True)
b = res["current"]
for n, r in res.items():
    print(f"{n:22s} Dec-Feb {r[0]:.4f}  Mar-May {r[1]:.4f}  mean {np.mean(r):.4f}" + ("  WINS BOTH" if n != "current" and all(r[i] > b[i] for i in range(2)) else ""))
