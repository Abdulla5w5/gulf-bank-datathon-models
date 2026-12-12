import sys, warnings; from pathlib import Path; import numpy as np
warnings.filterwarnings("ignore"); K = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(K/"handover"), str(K/"tools")]
import ds_scoring as S, train as T
from features import CREDIT_CATS, CreditData, model_columns, to_matrix
from sklearn.inspection import permutation_importance
cd = CreditData(K/"data")
def data(cutoff):
    tr = T.credit_rows(cd, T.training_months(cd.months, cutoff), cashflow=True); va = T.credit_rows(cd, [cutoff], cashflow=True)
    cols = model_columns(tr, "credit"); lv = {c: sorted(tr[c].astype(str).unique()) for c in CREDIT_CATS}
    return tr, va, cols, lv
def score(tr, va, cols, lv, keep):
    m = T.make_model("credit", "sklearn").fit(to_matrix(tr, cols, CREDIT_CATS, lv)[keep], tr.default_6m)
    p = m.predict_proba(to_matrix(va, cols, CREDIT_CATS, lv)[keep])[:, 1]
    return S.CreditEval(p.tolist(), va.default_6m.tolist(), va.exposure_kwd.fillna(0).tolist()).metrics()["score"], m
trM, vaM, cols, lvM = data("2025-05-31")
base_may, m = score(trM, vaM, cols, lvM, cols)
pi = permutation_importance(m, to_matrix(vaM, cols, CREDIT_CATS, lvM), vaM.default_6m, scoring="average_precision", n_repeats=3, random_state=0)
imp = dict(zip(cols, pi.importances_mean))
trN, vaN, colsN, lvN = data("2025-11-30")
base_nov, _ = score(trN, vaN, colsN, lvN, colsN)
print(f"all {len(cols)} features: May {base_may:.4f}  Nov {base_nov:.4f}")
for thr in (0.0, 0.0005):
    keep = [c for c in cols if imp[c] > thr]
    sm, _ = score(trM, vaM, cols, lvM, keep); sn, _ = score(trN, vaN, colsN, lvN, keep)
    print(f"keep importance > {thr}: {len(keep)} features: May {sm:.4f} (chosen here)  Nov {sn:.4f} (honest)  dropped: {sorted(set(cols)-set(keep))[:12]}")
