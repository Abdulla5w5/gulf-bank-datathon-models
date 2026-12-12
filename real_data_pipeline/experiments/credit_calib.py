import sys, warnings; from pathlib import Path; import numpy as np
warnings.filterwarnings("ignore"); K = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(K/"handover"), str(K/"tools")]
import ds_scoring as S
from features import CREDIT_CATS, CreditData, model_columns, to_matrix
from train import credit_rows, make_model, training_months
cd = CreditData(K/"data"); out = {}
for cutoff in ("2025-05-31", "2025-11-30"):
    tr = credit_rows(cd, training_months(cd.months, cutoff), cashflow=True); va = credit_rows(cd, [cutoff], cashflow=True)
    cols = model_columns(tr, "credit"); lv = {c: sorted(tr[c].astype(str).unique()) for c in CREDIT_CATS}
    p = make_model("credit", "sklearn").fit(to_matrix(tr, cols, CREDIT_CATS, lv), tr.default_6m).predict_proba(to_matrix(va, cols, CREDIT_CATS, lv))[:, 1]
    out[cutoff] = (p, va.default_6m.tolist(), va.exposure_kwd.fillna(0).tolist())
ev = lambda p, y, e: S.CreditEval(np.clip(p, 0, 1).tolist(), y, e).metrics()
pm, ym, em = out["2025-05-31"]; pn, yn, en = out["2025-11-30"]
s_may = 1 / ev(pm, ym, em)["loss_ratio"]; s_nov = 1 / ev(pn, yn, en)["loss_ratio"]
print(f"loss-ratio scale fitted on May window: {s_may:.3f} | on Nov window: {s_nov:.3f}")
for name, s in (("no scaling", 1.0), ("scale fitted on May (honest for Nov)", s_may), ("scale 1.05", 1.05), ("scale 1.10", 1.10)):
    a, b = ev(pm * s, ym, em), ev(pn * s, yn, en)
    print(f"{name:38s} May {a['score']:.4f} (lce {a['lce']:.3f})   Nov {b['score']:.4f} (lce {b['lce']:.3f}, loss ratio {b['loss_ratio']:.2f})")
