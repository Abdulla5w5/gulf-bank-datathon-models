"""Score the requested payments with the saved fraud model. No retraining.

  python predict.py --data FOLDER [--out FOLDER] [--requests FILE]

Reads the card transactions (plus merchants and fraud labels if present) and the
fraud request file from FOLDER, using the column names in gbd/config.py. Writes:
  fraud_submission.csv     fraud probability per requested payment, in request order
  fraud_review_queue.csv   the same payments ranked for review (separate from the submission)
  manifest.json            fingerprints of both files
If there are no fraud labels at all, use predict_nolabels.py instead.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from gbd import config, fraud, io, submission  # noqa: E402

MODEL = HERE / "model" / "fraud.joblib"
CARD = HERE / "model" / "model_card.json"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_requests(folder, override):
    if not override:
        return io.load("fraud_requests", folder)
    df = pd.read_csv(Path(folder) / override, dtype=str)
    df = df.rename(columns={real: canon for canon, real in config.COLUMNS["fraud_requests"].items()})
    return io.normalize("fraud_requests", df)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="folder with the portfolio CSVs")
    ap.add_argument("--out", type=Path, default=HERE / "outputs", help="output folder (default: outputs/)")
    ap.add_argument("--requests", help="request file name inside --data (default: from gbd/config.py)")
    args = ap.parse_args()
    t0 = time.time()

    card = json.loads(CARD.read_text())
    if sha256(MODEL) != card["model_sha256"]:
        raise SystemExit("model/fraud.joblib does not match model/model_card.json: wrong or modified model file")
    model = joblib.load(MODEL)

    tx = io.load("transactions", args.data)
    requests = load_requests(args.data, args.requests)
    if tx is None or requests is None:
        raise SystemExit(f"Need the card transactions and the fraud request file in {args.data} "
                         "(file and column names are set in gbd/config.py)")
    t = fraud.build(tx, io.load("merchants", args.data), io.load("fraud_labels", args.data))
    preds, unknown = fraud.predict_requests(model, t, requests)

    args.out.mkdir(parents=True, exist_ok=True)
    path = submission.write("fraud", preds, args.out)
    summary = submission.validate("fraud", path, requests, config.SAMPLE_SUBMISSIONS["fraud"],
                                  reference=preds["probability"])
    queue_path = args.out / "fraud_review_queue.csv"
    preds.sort_values("priority", ascending=False, kind="stable").to_csv(queue_path, index=False)
    submission.write_manifest([path, queue_path], args.out, extra={
        "package": card["package_id"], "model_sha256": card["model_sha256"],
        "time": datetime.now().isoformat(timespec="seconds"), "data": str(args.data)})

    # ---- checks to read before uploading ----
    rows = requests[["transaction_id"]].merge(t, on="transaction_id", how="left")
    p = preds["probability"]
    train_rate = card["train_fraud_rate"]
    new_categories = sorted(set(rows["category"].dropna().astype(str)) - set(model.enc.cats.get("category", [])))
    labeled = int(t["is_fraud"].notna().sum())
    k = max(1, math.ceil(config.REVIEW_BUDGET * len(preds)))
    print(f"fraud submission written and validated: {summary['rows']} rows -> {path}")
    print(f"  requested payments not found in transactions: {unknown}")
    print(f"  probabilities                   : min {p.min():.4f}, mean {p.mean():.4f}, max {p.max():.4f}")
    print(f"  fraud rate in training data     : {train_rate:.4f}")
    print(f"  first-ever payment on a card    : {float(rows['card_is_new'].mean()):.1%} of requests")
    print(f"  unknown channel                 : {float((rows['channel'] == 'unknown').mean()):.1%} of requests")
    print(f"  merchant categories never seen in training: {new_categories or 'none'}")
    print(f"  labeled payments in this data   : {labeled}")
    print(f"  review budget {config.REVIEW_BUDGET:.1%} = top {k} of the queue in {queue_path.name}")
    if unknown:
        print("  WARNING: some requested payments are missing from the transactions file.")
    if labeled == 0:
        print("  NOTE: no fraud labels in this data, so two label-based features (the merchant's reported "
              "fraud rate and the card's earlier fraud) use their default values. If the organizers gave labels "
              "for an earlier period, include them in the folder. With no labels anywhere, predict_nolabels.py is the fallback.")
    if not (train_rate / 5 <= p.mean() <= train_rate * 5):
        print("  WARNING: the average predicted fraud probability is far from the training fraud rate. "
              "Check that this portfolio looks like the training data.")
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
