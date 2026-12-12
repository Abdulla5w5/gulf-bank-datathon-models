"""Credit variants on two independent time windows, official scorer. Keep a change only if it wins on both."""
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
K = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(K / "handover"), str(K / "tools")]
import ds_scoring as S  # noqa: E402
from features import CREDIT_CATS, CreditData, model_columns, to_matrix  # noqa: E402
from train import credit_rows, make_model, training_months  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
import lightgbm as lgb  # noqa: E402

cd = CreditData(K / "data")
WINDOWS = [("2025-05-31", "2025-05-31"), ("2025-11-30", "2025-11-30")]   # (training cutoff, check snapshot)


def hgb(**kw):
    base = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=2.0,
                early_stopping=False, random_state=42)
    base.update(kw)
    return HistGradientBoostingClassifier(**base)


MODELS = {
    "current": lambda: make_model("credit", "sklearn"),
    "hgb_slow_more": lambda: hgb(max_iter=500, learning_rate=0.025),
    "hgb_deeper": lambda: hgb(max_iter=350, learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=200),
    "lgbm": lambda: make_model("credit", "lightgbm"),
}
results = {}
for cutoff, snap in WINDOWS:
    tr = credit_rows(cd, training_months(cd.months, cutoff), cashflow=True)
    va = credit_rows(cd, [snap], cashflow=True)
    cols = model_columns(tr, "credit")
    levels = {c: sorted(tr[c].astype(str).unique()) for c in CREDIT_CATS}
    Xtr, Xva = to_matrix(tr, cols, CREDIT_CATS, levels), to_matrix(va, cols, CREDIT_CATS, levels)
    y, e = va.default_6m.tolist(), va.exposure_kwd.fillna(0).tolist()
    preds = {}
    for name, mk in MODELS.items():
        preds[name] = mk().fit(Xtr, tr.default_6m).predict_proba(Xva)[:, 1]
    preds["avg_current_lgbm"] = (preds["current"] + preds["lgbm"]) / 2
    preds["avg_all4"] = np.mean([preds[k] for k in MODELS], axis=0)
    preds["avg_current_slow"] = (preds["current"] + preds["hgb_slow_more"]) / 2
    for name, p in preds.items():
        m = S.CreditEval(p.tolist(), y, e).metrics()
        results.setdefault(name, []).append((m["score"], m["ap_skill"], m["lce"], m["loss_ratio"]))
    print(f"window {snap}: {len(tr):,} train rows, {len(va):,} check accounts", flush=True)

print(f"\n{'variant':18s} {'score May25':>11s} {'score Nov25':>11s} {'mean':>7s}   skill/lce/loss-ratio (Nov)")
base = results["current"]
for name, r in results.items():
    wins = all(r[i][0] > base[i][0] for i in range(2)) if name != "current" else None
    print(f"{name:18s} {r[0][0]:11.4f} {r[1][0]:11.4f} {np.mean([x[0] for x in r]):7.4f}   {r[1][1]:.4f}/{r[1][2]:.3f}/{r[1][3]:.2f}"
          + ("" if wins is None else ("   WINS BOTH" if wins else "")))
