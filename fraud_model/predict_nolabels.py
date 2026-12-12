"""Standalone fraud triage when NO fraud labels are given. Runs on its own,
independent of run.py and the supervised models.

  .venv/bin/python predict_nolabels.py --data-dir data/real
  .venv/bin/python predict_nolabels.py --data-dir data/real --requests fraud_requests_new.csv

Reads transactions (+ merchants if present) and the fraud request file from the
data folder using the column names in gbd/config.py. Any fraud label columns are
ignored. Writes:
  outputs/fraud_submission_nolabels.csv    submission format (validated)
  outputs/fraud_review_queue_nolabels.csv  ranked queue with a plain-language reason
"""
import argparse
import time
from pathlib import Path

import pandas as pd

from gbd import config, io, nolabels, submission


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", "--data", dest="data_dir", default=None, help="folder with the CSVs (default: config.DATA_DIR)")
    ap.add_argument("--requests", default=None, help="request file name inside the folder (default: config)")
    ap.add_argument("--out", default=None, help="output folder (default: outputs/)")
    args = ap.parse_args()

    t0 = time.time()
    data_dir = Path(args.data_dir or config.DATA_DIR)
    tx = io.load("transactions", data_dir)
    merchants = io.load("merchants", data_dir)
    if args.requests:
        req = io.normalize("fraud_requests", pd.read_csv(data_dir / args.requests, dtype=str).rename(
            columns={v: k for k, v in config.COLUMNS["fraud_requests"].items()}))
    else:
        req = io.load("fraud_requests", data_dir)
    if tx is None or req is None:
        raise SystemExit("Need transactions and a fraud request file in " + str(data_dir))

    preds, missing = nolabels.score_requests(tx, req, merchants)
    out_dir = Path(args.out or config.OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = dict(config.SUBMISSION["fraud"])
    path = out_dir / spec["file"].replace(".csv", "_nolabels.csv")
    preds[spec["id_cols"] + ["probability"]].rename(columns={"probability": spec["score_col"]}).to_csv(path, index=False)
    print(submission.validate("fraud", path, req, config.SAMPLE_SUBMISSIONS["fraud"]),
          f"| requested ids not found in transactions: {missing}")
    queue = preds.sort_values("priority", ascending=False)
    queue.to_csv(out_dir / "fraud_review_queue_nolabels.csv", index=False)
    print("top reasons in the first 1% of the queue:")
    top = queue.head(max(1, len(queue) // 100))
    print(top["reason"].value_counts().to_string())
    print(f"done in {time.time() - t0:.1f}s -> {path}")


if __name__ == "__main__":
    main()
