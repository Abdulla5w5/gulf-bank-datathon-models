"""Submission writer and validator. Run the validator before every upload."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


class SubmissionError(AssertionError):
    pass


def write(task, preds, out_dir=None):
    spec = config.SUBMISSION[task]
    out_dir = Path(out_dir or config.OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = preds[spec["id_cols"] + ["probability"]].rename(columns={"probability": spec["score_col"]})
    if "month" in df.columns:
        df["month"] = df["month"].astype(str)
    path = out_dir / spec["file"]
    df.to_csv(path, index=False)
    return path


def validate(task, sub_path, requests, sample_path=None, reference=None):
    """Raise SubmissionError on any problem; return a short summary if clean.

    reference: the model's own probabilities in request order (the "trusted
    export", P5). The file's scores must equal them, which catches a stale file
    or a review-queue priority submitted where a probability is expected.
    """
    spec = config.SUBMISSION[task]
    ids, score = spec["id_cols"], spec["score_col"]
    sub = pd.read_csv(sub_path, dtype={c: str for c in ids})
    req = requests[ids].copy()
    for c in ids:
        req[c] = req[c].astype(str)
    problems = []

    expected_cols = ids + [score]
    if sample_path:
        expected_cols = list(pd.read_csv(sample_path, nrows=0).columns)
    if list(sub.columns) != expected_cols:
        problems.append(f"columns {list(sub.columns)} != expected {expected_cols}")
    if len(sub) != len(req):
        problems.append(f"{len(sub)} rows, expected {len(req)}")
    if sub.duplicated(ids).any():
        problems.append(f"{int(sub.duplicated(ids).sum())} duplicate ids")
    if score in sub.columns:
        s = pd.to_numeric(sub[score], errors="coerce")
        if s.isna().any():
            problems.append(f"{int(s.isna().sum())} missing or non-numeric scores")
        if ((s < 0) | (s > 1)).any():
            problems.append("scores outside [0, 1]")
        if s.nunique() <= 1:
            problems.append("all scores identical")
    if all(c in sub.columns for c in ids) and len(sub) == len(req):
        if not (sub[ids].values == req[ids].values).all():
            same_set = set(map(tuple, sub[ids].values)) == set(map(tuple, req[ids].values))
            problems.append("ids in wrong order" if same_set else "ids differ from the request file")
    if reference is not None and score in sub.columns and len(sub) == len(req):
        ref = np.asarray(reference, float)
        got = pd.to_numeric(sub[score], errors="coerce").to_numpy(float)
        if not np.allclose(got, ref, rtol=0, atol=1e-9, equal_nan=False):
            problems.append("scores differ from the model's probabilities (stale file, or a priority "
                            "score where a probability is expected)")
    if problems:
        raise SubmissionError(f"{task} submission invalid: " + "; ".join(problems))
    return {"task": task, "rows": len(sub), "file": str(sub_path)}


# ---------------------------------------------------------------- manifest (P5)
def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(files, out_dir=None, extra=None):
    """Record the hash of every model and submission file one predict run wrote."""
    out_dir = Path(out_dir or config.OUT_DIR)
    manifest = {"files": {str(Path(f).relative_to(out_dir)): _sha256(f) for f in files}, **(extra or {})}
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2))
    return path


def verify_manifest(out_dir=None):
    """Before uploading: every file must still be the one the last predict run wrote,
    so the submissions and the saved models belong to the same run."""
    out_dir = Path(out_dir or config.OUT_DIR)
    path = out_dir / "manifest.json"
    if not path.exists():
        raise SubmissionError("no outputs/manifest.json: run `run.py predict` first")
    manifest = json.loads(path.read_text())
    bad = [name for name, digest in manifest["files"].items()
           if not (out_dir / name).exists() or _sha256(out_dir / name) != digest]
    if bad:
        raise SubmissionError(f"files changed or missing since the predict run: {bad}")
    return manifest
