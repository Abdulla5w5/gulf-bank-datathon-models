"""Task 2 only:  python predict_fraud.py DATA_DIR OUT_DIR  ->  OUT_DIR/fraud_submission.csv

Same code as the fraud part of our handover/predict.py. Loads the saved models, never trains.
"""
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from features import read  # noqa: E402
from fraud_features import build  # noqa: E402
from train_fraud import review_value  # noqa: E402

warnings.filterwarnings("ignore")
VALUE_SCALE = 50.0   # p_fraud = v / (v + 50) with v = P(fraud) x amount in KWD: per-row, keeps the money ranking


def main(data, out):
    out.mkdir(parents=True, exist_ok=True)
    # ---- Task 2: fraud, every payment scored from itself and earlier payments only
    bundle = json.loads((HERE / "models" / "fraud_model.json").read_text(encoding="utf-8"))
    test = read(data, "fraud_test_ids")
    pay = build(data)                                          # features use every earlier payment in the file
    first = pay.ts[pay.txn_id.isin(set(test.txn_id))].min()
    pay = pay[pay.ts >= first - pd.Timedelta(days=31)].reset_index(drop=True)   # step 2 looks back 30 days, no further
    unusual = joblib.load(HERE / "models" / "fraud_unusual.joblib")
    pay["value"] = review_value(bundle, unusual, pay)
    test = test.merge(pay[["txn_id", "value"]], on="txn_id", how="left")
    v = np.nan_to_num(test["value"].to_numpy(float), nan=0.0)
    pd.DataFrame({"txn_id": test.txn_id, "p_fraud": np.round(v / (v + VALUE_SCALE), 10)}).to_csv(out / "fraud_submission.csv", index=False)
    print("Wrote", out / "fraud_submission.csv")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python predict_fraud.py DATA_DIR OUT_DIR")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
