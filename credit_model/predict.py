"""Score the requested accounts with the saved credit model. No retraining.

  python predict.py --data FOLDER [--out FOLDER] [--requests FILE]

Reads the account history (plus accounts and customers if present) and the credit
request file from FOLDER, using the column names in gbd/config.py. Writes
credit_submission.csv (checked against the request file) and manifest.json.
"""
import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from gbd import config, credit, io, submission  # noqa: E402

MODEL = HERE / "model" / "credit.joblib"
CARD = HERE / "model" / "model_card.json"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_requests(folder, override):
    if not override:
        return io.load("credit_requests", folder)
    df = pd.read_csv(Path(folder) / override, dtype=str)
    df = df.rename(columns={real: canon for canon, real in config.COLUMNS["credit_requests"].items()})
    return io.normalize("credit_requests", df)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="folder with the portfolio CSVs")
    ap.add_argument("--out", type=Path, default=HERE / "outputs", help="output folder (default: outputs/)")
    ap.add_argument("--requests", help="request file name inside --data (default: from gbd/config.py)")
    args = ap.parse_args()
    t0 = time.time()

    card = json.loads(CARD.read_text())
    if sha256(MODEL) != card["model_sha256"]:
        raise SystemExit("model/credit.joblib does not match model/model_card.json: wrong or modified model file")
    model = joblib.load(MODEL)

    history = io.load("history", args.data)
    requests = load_requests(args.data, args.requests)
    if history is None or requests is None:
        raise SystemExit(f"Need the account history and the credit request file in {args.data} "
                         "(file and column names are set in gbd/config.py)")
    panel = credit.build(history, io.load("accounts", args.data), io.load("customers", args.data))
    preds, no_history = credit.predict_requests(model, panel, requests)

    args.out.mkdir(parents=True, exist_ok=True)
    path = submission.write("credit", preds, args.out)
    summary = submission.validate("credit", path, requests, config.SAMPLE_SUBMISSIONS["credit"],
                                  reference=preds["probability"])
    submission.write_manifest([path], args.out, extra={
        "package": card["package_id"], "model_sha256": card["model_sha256"],
        "time": datetime.now().isoformat(timespec="seconds"), "data": str(args.data)})

    # ---- checks to read before uploading ----
    p = preds["probability"]
    train_rate = card["train_default_rate"]
    seen = set(model.enc.cats.get("product", []))
    new_products = sorted(set(panel["product"].dropna().astype(str)) - seen)
    print(f"credit submission written and validated: {summary['rows']} rows -> {path}")
    print(f"  requests with no account history : {no_history}")
    print(f"  probabilities                    : min {p.min():.4f}, mean {p.mean():.4f}, max {p.max():.4f}")
    print(f"  default rate in training data    : {train_rate:.4f}")
    print(f"  product values never seen in training: {new_products or 'none'}")
    if no_history:
        print("  WARNING: some requested accounts have no history; they are scored from blanks.")
    if not (train_rate / 3 <= p.mean() <= train_rate * 3):
        print("  WARNING: the average predicted risk is far from the training default rate. "
              "Check that this portfolio looks like the training data (new product mix? different DPD definition?).")
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
