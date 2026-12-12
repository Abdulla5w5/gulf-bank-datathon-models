"""Evaluate market and device context using rolling and absent fraud labels."""
import argparse
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "handover"))
import train as T


def compare(data, scorer):
    metric = runpy.run_path(str(scorer))["FraudEval"]
    table = T.fraud_table(data, context=True, labeled_only=True)
    folder = ROOT / "work" / "context"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_pickle(folder / "features.pkl")
    results = []
    for start, end in (("2025-12-01", "2026-03-01"), ("2026-03-01", "2026-06-01")):
        eligible = table.is_fraud.notna()
        train = table[eligible & (table.ts + pd.Timedelta(days=T.LABEL_DELAY_DAYS) <= pd.Timestamp(start))]
        valid = table[eligible & (table.ts >= start) & (table.ts < end)]
        weight = np.log1p(train.amount)
        amount = valid.amount.to_numpy()
        result = dict(start=start, count=len(valid))
        for name, tr in (("base", train.drop(columns=train.filter(regex="^ctx_").columns)), ("context", train)):
            fitted = T.fit("fraud", tr, "is_fraud", T.FRAUD_CATS, "sklearn", sample_weight=weight / weight.mean())
            for no_labels in (False, True):
                test = valid
                if no_labels:
                    test = valid.assign(merchant_fraud_rate=.004, card_prior_fraud=0,
                                        device_prior_fraud=np.where(valid.has_device, 0., np.nan))
                p = T.predict(fitted, test)
                key = name + ("_no_labels" if no_labels else "")
                value = p * amount
                output = np.round(value / (value + 50), 10)
                scores = metric(output.tolist(), valid.is_fraud.astype(int).tolist(), amount.tolist()).metrics()
                result[key] = {k:float(scores[k]) for k in ("score", "caught", "net_kwd", "alerts")}
                np.save(folder / f"{start}-{key}.npy", p)
                print(start, key, result[key], flush=True)
        results.append(result)
        Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("scorer", type=Path)
    args = parser.parse_args()
    compare(args.data, args.scorer)
