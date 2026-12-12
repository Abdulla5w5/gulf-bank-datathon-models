"""Test more weight on scarce fraud labels and restore the prior odds before ranking."""
import sys
import json
import runpy
from pathlib import Path
import numpy as np
import pandas as pd
from fraud_context import ROOT, T


def evaluate(scorer):
    metric = runpy.run_path(str(scorer))["FraudEval"]
    folder = ROOT / "work" / "context"
    table = pd.read_pickle(folder / "tickets.pkl")
    results = []
    for start, end in (("2025-12-01","2026-03-01"),("2026-03-01","2026-06-01")):
        eligible = table.is_fraud.notna()
        train = table[eligible & (table.ts + pd.Timedelta(days=T.LABEL_DELAY_DAYS) <= pd.Timestamp(start))]
        valid = table[eligible & (table.ts >= start) & (table.ts < end)]
        multiplier = 10.
        weights = np.log1p(train.amount) * np.where(train.is_fraud > 0, multiplier, 1.)
        model = T.fit("fraud", train, "is_fraud", T.FRAUD_CATS, "sklearn", sample_weight=weights / weights.mean())
        probability = T.predict(model, valid)
        adjusted = probability / (probability + multiplier * (1 - probability))
        reference = np.load(folder / f"{start}-ticket.npy")
        np.save(folder / f"{start}-balanced.npy", adjusted)
        result = dict(start=start)
        for name, p in (("ticket",reference), ("balanced",adjusted), ("blend",(adjusted+reference)/2)):
            value = p * valid.amount.to_numpy()
            scores = metric(np.round(value/(value+50),10).tolist(), valid.is_fraud.astype(int).tolist(),
                            valid.amount.tolist()).metrics()
            result[name] = {k:float(scores[k]) for k in ("score","net_kwd","caught")}
        print(result,flush=True)
        results.append(result)
    Path(__file__).with_suffix(".json").write_text(json.dumps(results,indent=2)+"\n")


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
