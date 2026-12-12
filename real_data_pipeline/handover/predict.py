"""Our final code. The organizers run:  python predict.py DATA_DIR OUT_DIR

Loads the models saved by train.py (handover/models/), never trains. Works on the main data and on the new portfolio
(same files, no labels). Writes OUT_DIR/credit_submission.csv and OUT_DIR/fraud_submission.csv.
"""
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from features import CreditData, fraud_table, read  # noqa: E402
from train import predict  # noqa: E402

warnings.filterwarnings("ignore")
VALUE_SCALE = 50.0   # p_fraud = v / (v + 50) with v = P(fraud) x amount in KWD: per-row, keeps the money ranking


def main(data, out):
    out.mkdir(parents=True, exist_ok=True)
    # ---- Task 1: credit, at the last month-end in the data
    credit = joblib.load(HERE / "models" / "credit.joblib")
    cd = CreditData(data)
    f = cd.features(len(cd.months) - 1)
    test = read(data, "credit_test_accounts").merge(f, on="account_id", how="left")
    p = np.clip(predict(credit, test), 1e-6, 1 - 1e-6)
    pd.DataFrame({"account_id": test.account_id, "p_default": np.round(p, 8)}).to_csv(out / "credit_submission.csv", index=False)

    # ---- Task 2: fraud, every payment scored from itself and earlier payments only
    fraud = joblib.load(HERE / "models" / "fraud.joblib")
    ft = fraud_table(data)
    test = read(data, "fraud_test_ids").merge(ft, on="txn_id", how="left")
    v = predict(fraud, test) * test["amount"].to_numpy(float)
    v = np.nan_to_num(v, nan=0.0)
    pd.DataFrame({"txn_id": test.txn_id, "p_fraud": np.round(v / (v + VALUE_SCALE), 10)}).to_csv(out / "fraud_submission.csv", index=False)
    print("Wrote", out / "credit_submission.csv", "and", out / "fraud_submission.csv")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python predict.py DATA_DIR OUT_DIR")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
