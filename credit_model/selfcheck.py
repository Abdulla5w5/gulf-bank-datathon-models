"""Self-check for the credit package.   python selfcheck.py     (about 10 seconds)

Proves, on this machine, that the saved model, the code and the safeguards work:
the model file is the one that was built, it reproduces the stored scores in a
fresh process, the credit labels follow the rules, and no feature looks at the future.
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import gbd  # noqa: E402
from gbd import config, credit, io, submission  # noqa: E402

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


@check("the model file is the one that was built (sha256 matches the model card)")
def _():
    card = json.loads((HERE / "model" / "model_card.json").read_text())
    digest = hashlib.sha256((HERE / "model" / "credit.joblib").read_bytes()).hexdigest()
    assert digest == card["model_sha256"], "model file differs from its model card"
    return card["package_id"]


@check("a fresh process scores the bundled sample and reproduces the stored result")
def _():
    with tempfile.TemporaryDirectory() as tmp:
        run = subprocess.run([sys.executable, str(HERE / "predict.py"), "--data", str(SAMPLE / "data"), "--out", tmp],
                             capture_output=True, text=True)
        assert run.returncode == 0, run.stderr[-600:]
        name = config.SUBMISSION["credit"]["file"]
        new = pd.read_csv(Path(tmp) / name, dtype=str)
        old = pd.read_csv(SAMPLE / "expected" / name, dtype=str)
        assert list(new.columns) == list(old.columns), "columns differ"
        assert (new.iloc[:, :-1].values == old.iloc[:, :-1].values).all(), "ids or order differ"
        gap = float(np.abs(new.iloc[:, -1].astype(float) - old.iloc[:, -1].astype(float)).max())
        assert gap < 1e-6, f"scores differ by up to {gap}"
        return f"{len(new)} rows, largest difference {gap:.1e}"


@check("the submission validator rejects a file whose rows are in the wrong order")
def _():
    req = io.load("credit_requests", SAMPLE / "data")
    preds = req[["account_id", "month"]].copy()
    preds["probability"] = np.linspace(0.01, 0.5, len(req))
    with tempfile.TemporaryDirectory() as tmp:
        path = submission.write("credit", preds.iloc[::-1].reset_index(drop=True), tmp)
        try:
            submission.validate("credit", path, req)
        except submission.SubmissionError:
            return "caught"
    raise AssertionError("a reversed file was accepted")


@check("credit labels follow the rules on hand-made accounts")
def _():
    histories = {
        "A": [0, 0, 30, 60, 90, 0, 0, 0, 0, 0, 0, 0],      # defaults in month 4, then recovers
        "B": [0] * 10,                                      # stays current
        "C": [0, 0, 0],                                     # history ends early
        "D": [0, 0, 0, None, 0, 0, 0, 0, 0, 0],             # a month is missing
        "E": [0, 0, 90],                                    # one bad month is enough
        "F": [0] * 7 + [90] + [0] * 6,                      # the 90 comes in month 7
        "G": [30, 0, 0, 0, 0, 0, 0, 0],                     # early-late account
    }
    rows = [{"account_id": acc, "month": str(pd.Period("2024-01", "M") + i), "dpd": dpd,
             "balance": 100.0, "limit": 1000.0, "paid": 10.0, "due": 10.0}
            for acc, series in histories.items() for i, dpd in enumerate(series) if dpd is not None]
    p = credit.build(io.normalize("history", pd.DataFrame(rows)))

    def at(acc, i):
        r = p[(p["account_id"] == acc) & (p["month"] == pd.Period("2024-01", "M") + i)]
        assert len(r) == 1
        return r.iloc[0]

    assert at("A", 0)["label"] == 1, "a 90+ within 6 months must be a yes"
    assert not at("A", 4)["eligible"], "a snapshot already at 90+ must not be eligible"
    assert at("A", 5)["eligible"] and at("A", 5)["label"] == 0, "a recovered account is eligible again"
    assert at("B", 0)["label"] == 0 and at("B", 3)["label"] == 0, "six clean observed months is a no"
    assert pd.isna(at("B", 4)["label"]), "only five future months known: must be unknown"
    assert pd.isna(at("C", 0)["label"]), "an early-ending history must be unknown"
    assert pd.isna(at("D", 0)["label"]), "a gap in the window must block a no"
    assert at("E", 0)["label"] == 1, "one bad month is enough even with later months missing"
    assert at("F", 0)["label"] == 0 and at("F", 1)["label"] == 1, "month 7 must not count; month 6 must"
    assert at("G", 0)["eligible"], "a 30-days-late account must stay eligible"
    return "7 accounts, 11 rules"


@check("features ignore the future (delete-the-future test)")
def _():
    data = SAMPLE / "data"
    history, accounts, customers = io.load("history", data), io.load("accounts", data), io.load("customers", data)
    full = credit.build(history, accounts, customers)
    months = sorted(history["month"].unique())
    cut = months[len(months) // 2]
    trunc = credit.build(history[history["month"] <= cut], accounts, customers)
    keys = ["account_id", "month"]
    a = full[full["month"] <= cut].set_index(keys).sort_index()
    b = trunc.set_index(keys).sort_index().reindex(a.index)
    bad = differing_columns(a, b, credit.FEATURES + ["eligible"])
    assert not bad, f"features changed when later months were removed: {bad}"
    return f"{len(a)} rows compared, cut after {cut}"


@check("no identifier column is used as a feature")
def _():
    assert not set(credit.FEATURES) & config.ID_COLUMNS
    return f"{len(credit.FEATURES)} features"


if __name__ == "__main__":
    print(f"credit package self-check (code loaded from {Path(gbd.__file__).parent})\n")
    for ok, name, detail in RESULTS:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    failed = [r for r in RESULTS if not r[0]]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    sys.exit(1 if failed else 0)
