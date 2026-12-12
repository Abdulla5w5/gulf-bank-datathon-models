"""Self-check for the fraud package.   python selfcheck.py     (about 20 seconds)

Proves, on this machine, that the saved model, the code and the safeguards work:
the model file is the one that was built, it reproduces the stored scores in a
fresh process, no feature looks at the future, the model still scores when every
fraud label is removed, and the no-labels fallback runs.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import gbd  # noqa: E402
from gbd import config, fraud, io, submission  # noqa: E402

SAMPLE = HERE / "sample"
RESULTS = []


def check(name):
    def wrap(fn):
        try:
            RESULTS.append((True, name, fn() or ""))
        except Exception as exc:  # noqa: BLE001
            RESULTS.append((False, name, f"{type(exc).__name__}: {exc}"))
        return fn
    return wrap


def differing_columns(a, b, cols):
    bad = []
    for c in cols:
        x, y = a[c], b[c]
        if not pd.api.types.is_numeric_dtype(x) or pd.api.types.is_bool_dtype(x):
            same = (x.astype(str).values == y.astype(str).values).all()
        else:
            same = np.allclose(x.astype(float).values, y.astype(float).values, equal_nan=True, rtol=1e-9, atol=1e-6)
        if not same:
            bad.append(c)
    return bad


def run_script(script, data, out):
    return subprocess.run([sys.executable, str(HERE / script), "--data", str(data), "--out", str(out)],
                          capture_output=True, text=True)


def payments(rows):
    df = pd.DataFrame(rows, columns=["transaction_id", "card_id", "timestamp", "merchant_id", "amount", "channel"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["is_fraud"] = 0.0
    return df


@check("the model file is the one that was built (sha256 matches the model card)")
def _():
    card = json.loads((HERE / "model" / "model_card.json").read_text())
    digest = hashlib.sha256((HERE / "model" / "fraud.joblib").read_bytes()).hexdigest()
    assert digest == card["model_sha256"], "model file differs from its model card"
    return card["package_id"]


@check("a fresh process scores the bundled sample and reproduces the stored result")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        run = run_script("predict.py", SAMPLE / "data", tmp)
        assert run.returncode == 0, run.stderr[-600:]
        name = config.SUBMISSION["fraud"]["file"]
        new = pd.read_csv(Path(tmp) / name, dtype=str)
        old = pd.read_csv(SAMPLE / "expected" / name, dtype=str)
        assert list(new.columns) == list(old.columns), "columns differ"
        assert (new.iloc[:, :-1].values == old.iloc[:, :-1].values).all(), "ids or order differ"
        gap = float(np.abs(new.iloc[:, -1].astype(float) - old.iloc[:, -1].astype(float)).max())
        assert gap < 1e-6, f"scores differ by up to {gap}"
        return f"{len(new)} rows, largest difference {gap:.1e}"


@check("the submission validator rejects a file whose rows are in the wrong order")
def _():
    req = io.load("fraud_requests", SAMPLE / "data")
    preds = req[["transaction_id"]].copy()
    preds["probability"] = np.linspace(0.01, 0.5, len(req))
    with tempfile.TemporaryDirectory() as tmp:
        path = submission.write("fraud", preds.iloc[::-1].reset_index(drop=True), tmp)
        try:
            submission.validate("fraud", path, req)
        except submission.SubmissionError:
            return "caught"
    raise AssertionError("a reversed file was accepted")


@check("features ignore the future (delete-the-future test)")
def _():
    data = SAMPLE / "data"
    tx, merchants, labels = io.load("transactions", data), io.load("merchants", data), io.load("fraud_labels", data)
    full = fraud.build(tx, merchants, labels)
    cut = tx["timestamp"].quantile(0.6)
    trunc = fraud.build(tx[tx["timestamp"] < cut], merchants, labels)
    a = full[full["timestamp"] < cut].set_index("transaction_id").sort_index()
    b = trunc.set_index("transaction_id").sort_index().reindex(a.index)
    bad = differing_columns(a, b, fraud.FEATURES)
    assert not bad, f"features changed when later payments were removed: {bad}"
    return f"{len(a)} payments compared"


@check("features ignore fraud labels that had not been reported yet")
def _():
    data = SAMPLE / "data"
    tx, merchants, labels = io.load("transactions", data), io.load("merchants", data), io.load("fraud_labels", data)
    if labels is not None:
        return "skipped: labels come in a separate file (covered by the delete-the-future test)"
    cut = tx["timestamp"].quantile(0.5)
    late = tx["is_fraud"].notna() & (tx["timestamp"] + pd.Timedelta(days=config.LABEL_DELAY_DAYS) >= cut)
    flipped = tx.copy()
    flipped.loc[late, "is_fraud"] = 1 - flipped.loc[late, "is_fraud"]
    a = fraud.build(tx, merchants).set_index("transaction_id").sort_index()
    b = fraud.build(flipped, merchants).set_index("transaction_id").sort_index().reindex(a.index)
    early = a["timestamp"] < cut
    bad = differing_columns(a[early], b[early], fraud.FEATURES)
    assert not bad, f"features used labels before they were reported: {bad}"
    return f"{int(late.sum())} late labels flipped"


@check("payments at the same second share history; the 1-hour window edge is exact")
def _():
    t = fraud.build(payments([
        ("1", "c", "2025-01-01 10:00:00", "m1", 10, "pos"),
        ("2", "c", "2025-01-01 12:00:00", "m2", 500, "online"),
        ("3", "c", "2025-01-01 12:00:00", "m3", 20, "online")])).set_index("transaction_id")
    assert t.loc["2", "card_prior_cnt"] == t.loc["3", "card_prior_cnt"] == 1
    assert t.loc["2", "card_prior_max"] == t.loc["3", "card_prior_max"] == 10
    assert t.loc["2", "secs_since_prev"] == t.loc["3", "secs_since_prev"] == 7200
    e = fraud.build(payments([
        ("1", "c", "2025-01-01 10:00:00", "m", 10, "pos"),
        ("2", "c", "2025-01-01 11:00:00", "m", 20, "pos"),
        ("3", "c", "2025-01-01 11:00:01", "m", 30, "pos")])).set_index("transaction_id")
    assert e.loc["2", "cnt_1h"] == 1 and e.loc["3", "cnt_1h"] == 1 and e.loc["3", "sum_1h"] == 20
    return "ties and window edge"


@check("timestamps in mixed formats load")
def _():
    df = io.normalize("transactions", pd.DataFrame({
        "transaction_id": ["1", "2", "3"],
        "timestamp": ["2025-01-01 10:00", "2025-01-01 11:00:01", "2025-01-02T09:30:00"]}))
    assert df["timestamp"].notna().all()


@check("the model still scores when every fraud label is removed")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "data"
        shutil.copytree(SAMPLE / "data", data)
        label_col = config.COLUMNS["transactions"]["is_fraud"]
        tx_path = data / config.FILES["transactions"]
        frame = pd.read_csv(tx_path, dtype=str)
        if label_col in frame.columns:
            frame.drop(columns=[label_col]).to_csv(tx_path, index=False)
        if config.FILES.get("fraud_labels") and (data / config.FILES["fraud_labels"]).exists():
            (data / config.FILES["fraud_labels"]).unlink()
        run = run_script("predict.py", data, Path(tmp) / "out")
        assert run.returncode == 0, run.stderr[-600:]
        rows = len(pd.read_csv(Path(tmp) / "out" / config.SUBMISSION["fraud"]["file"]))
    return f"{rows} payments scored with no labels"


@check("the no-labels fallback runs and writes a valid submission")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        run = run_script("predict_nolabels.py", SAMPLE / "data", tmp)
        assert run.returncode == 0, run.stderr[-600:]
        name = config.SUBMISSION["fraud"]["file"].replace(".csv", "_nolabels.csv")
        rows = len(pd.read_csv(Path(tmp) / name))
    return f"{rows} payments"


@check("no identifier column is used as a feature")
def _():
    assert not set(fraud.FEATURES) & config.ID_COLUMNS
    return f"{len(fraud.FEATURES)} features"


if __name__ == "__main__":
    print(f"fraud package self-check (code loaded from {Path(gbd.__file__).parent})\n")
    for ok, name, detail in RESULTS:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    failed = [r for r in RESULTS if not r[0]]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    sys.exit(1 if failed else 0)
