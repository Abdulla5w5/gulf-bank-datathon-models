"""Compare rolling and label-independent models using identical validation windows."""
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fraud_context import ROOT, T
from features import add_behavior, read, _codes


def evaluate(data, scorer):
    metric = runpy.run_path(str(scorer))["FraudEval"]
    folder = ROOT/"work"/"context"
    table = pd.read_pickle(folder/"features.pkl")
    events = read(data,"transactions",usecols=["account_id","txn_id"]).set_index("txn_id")
    card = _codes(events.loc[table.txn_id, "account_id"].to_numpy())
    secs = (table.ts - pd.Timestamp("2025-01-01")).dt.total_seconds().to_numpy(np.int64)
    add_behavior(table, card, secs, table.amount.to_numpy())
    table.to_pickle(folder / "sequences.pkl")
    table = table.drop(columns=["merchant_fraud_rate","card_prior_fraud","device_prior_fraud"])
    results = []
    for start, end in (("2025-12-01","2026-03-01"),("2026-03-01","2026-06-01")):
        eligible = table.is_fraud.notna()
        train = table[eligible & (table.ts + pd.Timedelta(days=T.LABEL_DELAY_DAYS) <= pd.Timestamp(start))]
        valid = table[eligible & (table.ts >= start) & (table.ts < end)]
        weight = np.log1p(train.amount)
        model = T.fit("fraud", train, "is_fraud", T.FRAUD_CATS, "sklearn", sample_weight=weight/weight.mean())
        p = T.predict(model, valid)
        np.save(folder/f"{start}-sequence.npy",p)
        result = dict(start=start)
        for suffix in ("","_no_labels"):
            reference = np.load(folder/f"{start}-context{suffix}.npy")
            for name, prob in (("sequence",p),("context",reference),("average",(p+reference)/2)):
                value = prob * valid.amount.to_numpy()
                scores = metric(np.round(value/(value+50),10).tolist(), valid.is_fraud.astype(int).tolist(),
                                valid.amount.tolist()).metrics()
                result[name+suffix] = {k:float(scores[k]) for k in ("score","net_kwd","caught")}
        print(result,flush=True)
        results.append(result)
    Path(__file__).with_suffix(".json").write_text(json.dumps(results,indent=2)+"\n")


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]),Path(sys.argv[2]))
