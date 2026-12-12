"""Our final code. The organizers run:  python predict.py DATA_DIR OUT_DIR

Loads the models saved by train.py (handover/models/), never trains. Works on the main data and on the new portfolio
(same files, no labels). Writes OUT_DIR/credit_submission.csv and OUT_DIR/fraud_submission.csv.
"""
import argparse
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


def main(data, out, credit_only=False):
    out.mkdir(parents=True, exist_ok=True)
    # ---- Task 1: credit, at the last month-end in the data
    credit = joblib.load(HERE / "models" / "credit.joblib")
    cd = CreditData(data)
    last = len(cd.months) - 1
    f = cd.features(last, cashflow=any(c.startswith("flow_") for c in credit["cols"]))
    ids = read(data, "credit_test_accounts")
    # The kit's reaction check can push DPD above 90 while retaining the requested IDs.
    observed = cd.ids[np.isfinite(cd.D[:, last])]
    if ids.empty or ids.account_id.isna().any() or not ids.account_id.isin(observed).all():
        raise ValueError("Missing test account at the last month-end")
    if cd.acc.customer_id.isna().any():
        raise ValueError("Missing customer_id in accounts.csv")
    test = ids.merge(f, on="account_id", how="left", validate="one_to_one", indicator=True, sort=False)
    if not test.account_id.equals(ids.account_id) or not test["_merge"].eq("both").all():
        raise ValueError("Credit predictions must match every requested account in order")
    p = predict(credit, test)
    if "overdue" in credit:
        from roll import blend_overdue
        p = blend_overdue(credit["overdue"], cd, last, test, p)
    if "timing" in credit:
        from roll import blend_timing
        p = blend_timing(credit["timing"], cd, last, test, p,
                         reachable=credit.get("reachable_timing", False))
    if "current" in credit:
        from early import blend_current
        p = blend_current(credit["current"], cd, last, test, p)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    if not np.isfinite(p).all():
        raise ValueError("Credit probabilities must be finite")
    pd.DataFrame({"account_id": test.account_id, "p_default": np.round(p, 8)}).to_csv(out / "credit_submission.csv", index=False)
    if credit_only:
        print("Wrote", out / "credit_submission.csv")
        return

    # ---- Task 2: fraud, every payment scored from itself and earlier payments only
    fraud = joblib.load(HERE / "models" / "fraud.joblib")
    tickets = any(c.startswith("ticket_") for c in fraud["cols"])
    ft = fraud_table(data, with_labels=not tickets, tickets=tickets)
    selected = read(data, "fraud_test_ids")
    test = selected.merge(ft, on="txn_id", how="left", validate="one_to_one", sort=False)
    if test.empty or test.amount.isna().any() or not selected.txn_id.equals(test.txn_id):
        raise ValueError("Missing payment or invalid fraud test IDs")
    v = predict(fraud, test) * test["amount"].to_numpy(float)
    v = np.nan_to_num(v, nan=0.0)
    pd.DataFrame({"txn_id": test.txn_id, "p_fraud": np.round(v / (v + VALUE_SCALE), 10)}).to_csv(out / "fraud_submission.csv", index=False)
    print("Wrote", out / "credit_submission.csv", "and", out / "fraud_submission.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--credit-only", action="store_true")
    args = parser.parse_args()
    main(args.data, args.out, args.credit_only)
