"""Paired card resampling and distribution-shift checks for the fraud queue."""
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fraud_context import ROOT
from features import read


def evaluate(data, scorer):
    metric = runpy.run_path(str(scorer))["FraudEval"]
    folder = ROOT / "work" / "context"
    columns = ["txn_id", "ts", "amount", "is_fraud", "foreign", "channel", "ctx_small_day"]
    table = pd.read_pickle(folder / "features.pkl")[columns]
    owners = read(data, "transactions", usecols=["account_id", "txn_id"]).set_index("txn_id").account_id
    results = []
    for start, end in (("2025-12-01", "2026-03-01"), ("2026-03-01", "2026-06-01")):
        valid = table[table.is_fraud.notna() & (table.ts >= start) & (table.ts < end)]
        groups, cards = pd.factorize(owners.loc[valid.txn_id])
        amount = valid.amount.to_numpy()
        measures = {}
        for name in ("base", "base_no_labels", "ticket"):
            value = np.load(folder / f"{start}-{name}.npy") * amount
            pred = np.round(value / (value + 50), 10)
            measures[name] = metric(pred.tolist(), valid.is_fraud.astype(int).tolist(), amount.tolist())
        rng = np.random.default_rng(42)
        differences = []
        for _ in range(300):
            drawn = rng.integers(0, len(cards), len(cards))
            weights = np.bincount(drawn, minlength=len(cards))[groups].tolist()
            scores = [measures[name].metrics(weights, with_ap=False)["score"] for name in ("ticket", "base")]
            differences.append(scores[0] - scores[1])
        result = dict(start=start, paired_interval=np.quantile(differences, [.025,.975]).tolist())
        for scenario, weighted in {
            "foreign": np.where(valid.foreign == 1, 1.65, 1.0),
            "contactless": np.where(valid.channel == "contactless", 1.5, 1.0),
            "recent_small_payment": np.where(valid.ctx_small_day > 0, 3., 1.),
        }.items():
            result[scenario] = {name: evaluator.metrics(weighted.tolist(), with_ap=False)["score"]
                                for name, evaluator in measures.items()}
        results.append(result)
        print(result, flush=True)
    Path(__file__).with_suffix(".json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]))
