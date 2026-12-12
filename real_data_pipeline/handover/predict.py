"""Our final code. The organizers run:  python predict.py DATA_DIR OUT_DIR

Loads the models saved by train.py (handover/models/), never trains. Works on the main data and on the new portfolio
(same files, no labels). Writes OUT_DIR/credit_submission.csv and OUT_DIR/fraud_submission.csv.
"""
import argparse
import sys
import traceback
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


def predict_credit(data, out):
    """Task 1: credit, at the last month-end in the data."""
    credit = joblib.load(HERE / "models" / "credit.joblib")
    cm_file, fallback = Path(data) / "customer_months.csv", HERE / "models" / "credit_nocm.joblib"
    has_banking = cm_file.exists() and len(read(data, "customer_months")) > 0
    if not has_banking and fallback.exists():   # model trained without banking data; never used when the file is there
        credit = joblib.load(fallback)
        print("note: no customer_months data; credit uses models/credit_nocm.joblib", file=sys.stderr)
    cd = CreditData(data)
    last = len(cd.months) - 1
    f = cd.features(last, cashflow=any(c.startswith("flow_") for c in credit["cols"]))
    ids = read(data, "credit_test_accounts")
    if ids.empty or ids.account_id.isna().any() or ids.account_id.duplicated().any():
        raise ValueError("credit_test_accounts.csv is empty or has a blank or repeated account_id")
    # The kit's reaction check can push DPD above 90 while retaining the requested IDs. An account with no row at the
    # last month-end (or no history at all) is still scored: its missing features go to the model as missing values.
    observed = cd.ids[np.isfinite(cd.D[:, last])]
    unseen = ~ids.account_id.isin(observed)
    if unseen.any():
        print(f"warning: {int(unseen.sum())} requested accounts have no row at {cd.months[last]}; scored from their available history (missing values otherwise)",
              file=sys.stderr)
    test = ids[["account_id"]].merge(f, on="account_id", how="left", validate="many_to_one", sort=False)
    if not test.account_id.equals(ids.account_id):
        raise ValueError("Credit predictions must match every requested account in order")
    p = predict(credit, test)
    if "overdue" in credit:                    # overdue specialist: equal thirds for accounts 1-89 days past due
        from roll import blend_overdue
        p = blend_overdue(credit["overdue"], cd, last, test, p)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    if not np.isfinite(p).all():
        raise ValueError("Credit probabilities must be finite")
    pd.DataFrame({"account_id": test.account_id, "p_default": np.round(p, 8)}).to_csv(out / "credit_submission.csv", index=False)
    print("Wrote", out / "credit_submission.csv")


def predict_fraud(data, out):
    """Task 2: fraud, every payment scored from itself and earlier payments only."""
    fraud = joblib.load(HERE / "models" / "fraud.joblib")
    ft = fraud_table(data)
    test = read(data, "fraud_test_ids").merge(ft, on="txn_id", how="left")
    v = predict(fraud, test) * test["amount"].to_numpy(float)
    v = np.nan_to_num(v, nan=0.0)
    pd.DataFrame({"txn_id": test.txn_id, "p_fraud": np.round(v / (v + VALUE_SCALE), 10)}).to_csv(out / "fraud_submission.csv", index=False)
    print("Wrote", out / "fraud_submission.csv")


def main(data, out, credit_only=False):
    out.mkdir(parents=True, exist_ok=True)
    tasks = [predict_credit] if credit_only else [predict_credit, predict_fraud]
    for task in tasks:                 # never leave an older run's file behind if this run fails
        (out / f"{task.__name__.split('_')[1]}_submission.csv").unlink(missing_ok=True)
    failed = []
    for task in tasks:                 # one task failing never stops the other from being written
        try:
            task(data, out)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            failed.append(task.__name__)
    if failed:
        sys.exit(f"FAILED: {', '.join(failed)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--credit-only", action="store_true")
    args = parser.parse_args()
    main(args.data, args.out, args.credit_only)
