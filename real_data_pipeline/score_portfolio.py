"""Score a credit portfolio from its ZIP or data directory and verify the submission."""
import argparse
import csv
import math
import os
from pathlib import Path, PurePosixPath
import runpy
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

os.environ.setdefault("OMP_NUM_THREADS", "4")
from handover.predict import main as predict_portfolio


FILES = ("accounts.csv", "account_months.csv", "customers.csv", "customer_months.csv", "credit_test_accounts.csv")


def prepare_data(source, scratch):
    if source.is_dir():
        paths = [p for p in source.rglob("credit_test_accounts.csv") if "__MACOSX" not in p.parts]
        if len(paths) != 1:
            raise ValueError("Choose a folder containing exactly one credit_test_accounts.csv")
        data = paths[0].parent
        for name in FILES:
            if not (data / name).is_file():
                raise FileNotFoundError(data / name)
        return data
    with ZipFile(source) as archive:
        entries = [(info, PurePosixPath(info.filename)) for info in archive.infolist()]
        paths = [p for _, p in entries if p.name == "credit_test_accounts.csv" and "__MACOSX" not in p.parts]
        if len(paths) != 1:
            raise ValueError("Expected exactly one credit_test_accounts.csv inside the ZIP")
        for name in FILES:
            matches = [info for info, p in entries if p == paths[0].parent / name]
            if len(matches) != 1:
                raise ValueError(f"Missing or duplicate {name} beside the test IDs")
            with archive.open(matches[0]) as src, (scratch / name).open("wb") as dest:
                shutil.copyfileobj(src, dest)
    return scratch


def verify(data, submission, scorer):
    with (data / "credit_test_accounts.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        if next(reader) != ["account_id"]:
            raise ValueError("Expected only account_id in credit_test_accounts.csv")
        ids = [account for account, in reader]
    if not ids or len(set(ids)) != len(ids) or any(not x.strip() for x in ids):
        raise ValueError("Expected unique, nonempty account IDs")
    with submission.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        if next(reader) != ["account_id", "p_default"]:
            raise ValueError("Unexpected credit submission header")
        for expected, (account, value) in zip(ids, reader, strict=True):
            if expected != account:
                raise ValueError("Submission IDs differ from the organizer order")
            if not math.isfinite(float(value)) or not 0 <= float(value) <= 1:
                raise ValueError("Invalid default probability")
    if scorer:
        runpy.run_path(str(scorer))["read_submission_file"](submission, "credit", ids)
    return len(ids)


def score(source, output, scorer=None, credit_model=None):
    output.mkdir(parents=True, exist_ok=True)
    dest = output / "credit_submission.csv"
    with TemporaryDirectory(dir=output) as temp:
        scratch = Path(temp)
        data = prepare_data(source, scratch)
        predict_portfolio(data, scratch, credit_only=True, credit_model=credit_model)
        submission = scratch / dest.name
        count = verify(data, submission, scorer)
        submission.replace(dest)
    print(f"Verified {count:,} probabilities in organizer order. Saved {dest.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="New portfolio ZIP or extracted folder")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "work" / "new_portfolio")
    parser.add_argument("--scorer", type=Path, help="Path to the original kit's ds_scoring.py or .pyw")
    parser.add_argument("--credit-model", type=Path, help="Optional credit model artifact")
    args = parser.parse_args()
    score(args.source, args.out, args.scorer, args.credit_model)
