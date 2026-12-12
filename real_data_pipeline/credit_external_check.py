"""Independent Taiwan credit benchmark using the same boosting settings as the handover."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent / "handover"))
from train import make_model


def benchmark(path):
    df = pd.read_csv(path)
    if len(df) != 30000 or not df.ID.is_unique:
        raise ValueError("Expected one row per UCI Taiwan customer")
    y = df.Y
    # Use only credit limit and financial histories. X6 and X12 are the latest month.
    raw = df[["X1"] + [f"X{i}" for i in range(6, 24)]]
    expanded = raw.copy()
    status = raw[[f"X{i}" for i in range(6, 12)]]
    bills = raw[[f"X{i}" for i in range(12, 18)]]
    expanded["late_rate"] = (status > 0).mean(axis=1)
    expanded["worst_status"] = status.max(axis=1)
    util = bills.div(raw.X1.where(raw.X1 > 0), axis=0)
    expanded["latest_util"] = util.iloc[:, 0]
    expanded["peak_util"] = util.max(axis=1)
    # September's payment is compared with August's statement, and so on.
    ratios = pd.concat([raw[f"X{18+i}"].div(raw[f"X{13+i}"].where(raw[f"X{13+i}"] > 0))
                        for i in range(5)], axis=1).clip(0, 5)
    expanded["payment_ratio_latest"] = ratios.iloc[:, 0]
    expanded["payment_ratio_mean"] = ratios.mean(axis=1)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(raw, y))
    records = []
    for variant, x in (("raw", raw), ("expanded", expanded)):
        for fold, (train, test) in enumerate(folds, start=1):
            model = make_model("credit", "sklearn").fit(x.iloc[train], y.iloc[train])
            p = model.predict_proba(x.iloc[test])[:, 1]
            records.append(dict(variant=variant, fold=fold, auc=roc_auc_score(y.iloc[test], p),
                                ap=average_precision_score(y.iloc[test], p), brier=brier_score_loss(y.iloc[test], p)))
    return dict(source="https://archive.ics.uci.edu/static/public/350/data.csv",
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                customers=len(df), defaults=int(y.sum()), folds=records,
                means=pd.DataFrame(records).groupby("variant")[["auc", "ap", "brier"]].mean().to_dict("index"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uci_csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = benchmark(args.uci_csv)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result["means"])
