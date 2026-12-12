"""Compare a first-default hazard model against the six-month credit classifier."""
import argparse
import json
import runpy
import sys
from pathlib import Path
from types import ModuleType

import joblib
import numpy as np
import pandas as pd

from credit_experiment import cohort_rows, reserved
from train import (CREDIT_CATS, CREDIT_FIRST_SNAP, CreditData, credit_rows, fit,
                   make_model, model_columns, predict, predict_hazard, to_matrix, training_months)


def load_kit(tools):
    for name in ("ds_scoring", "kit"):
        path = next((p for p in (tools / f"{name}.py", tools / f"{name}.pyw") if p.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"Missing {name}.py or {name}.pyw in {tools}")
        module = ModuleType(name)
        module.__dict__.update(runpy.run_path(str(path)))
        sys.modules[name] = module
    return sys.modules["kit"], sys.modules["ds_scoring"]


def fit_hazard(cd, cutoff, held=(), *, mature_only=False):
    """Use each observed follow-up month until first default or the training cutoff."""
    end = cd.t(cutoff)
    months = [s for s in cd.months[:end] if s >= CREDIT_FIRST_SNAP]
    if not months or cd.acc.customer_id.isna().any():
        raise ValueError("Hazard training requires monthly history and complete account ownership")
    consecutive = pd.date_range(months[0], cutoff, freq="ME").strftime("%Y-%m-%d").tolist()
    if consecutive != [*months, cutoff]:
        raise ValueError("Hazard training requires consecutive month-ends")
    if mature_only:
        months = training_months(cd.months, cutoff)
        if not months:
            raise ValueError("No snapshots with six observed follow-up months")
    included = ~cd.acc.customer_id.isin(held).to_numpy()
    groups = []
    for snapshot in months:
        t = cd.t(snapshot)
        active = cd.alive(t) & included
        rows = cd.features(t, cashflow=True).loc[active]
        future = cd.D[active, t + 1:min(t + 7, end + 1)] >= 90
        groups.append((rows, future))

    cols = model_columns(groups[0][0], "credit")
    levels = {
        c: sorted(set().union(*(rows[c].astype(str).unique() for rows, _ in groups)))
        for c in CREDIT_CATS
    }
    counts = sum(len(rows) * future.shape[1] for rows, future in groups)
    matrix = np.empty((counts, len(cols) + 1), dtype=np.float32)
    target = np.empty(counts, dtype=np.int8)
    offset = 0
    for rows, future in groups:
        values = to_matrix(rows, cols, CREDIT_CATS, levels).to_numpy(dtype=np.float32)
        at_risk = np.ones(len(rows), dtype=bool)
        for k, event in enumerate(future.T, start=1):
            stop = offset + at_risk.sum()
            matrix[offset:stop, :-1] = values[at_risk]
            matrix[offset:stop, -1] = k
            target[offset:stop] = event[at_risk]
            at_risk &= ~event
            offset = stop
    del groups
    model = make_model("credit", "sklearn").set_params(max_iter=140, min_samples_leaf=180)
    model.fit(matrix[:offset], target[:offset])
    return dict(model=model, cols=cols, cats=CREDIT_CATS, levels=levels)


def build_candidate(data, output):
    cd = CreditData(data)
    baseline_path = Path(__file__).parent / "handover" / "models" / "credit.joblib"
    if output.resolve() == baseline_path.resolve():
        raise ValueError("Choose a separate file for the experimental model")
    baseline = joblib.load(baseline_path)
    baseline["hazard"] = fit_hazard(cd, cd.months[-1])
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(baseline, output)


def compare(cd, data, tools, output, *, mature_only=False):
    kit, scorer = load_kit(tools)
    owners = cd.acc.customer_id
    if owners.isna().any():
        raise ValueError("Missing account owner")
    held = {owner for owner in owners.unique() if reserved(owner)}
    results = []
    stages = [("2025-11-30", False), ("2025-11-30", True), ("2025-05-31", True)]
    for cutoff, unseen in stages:
        train = credit_rows(cd, training_months(cd.months, cutoff), cashflow=True)
        valid = credit_rows(cd, [cutoff], cashflow=True)
        labels = kit.credit_labels(data, [cutoff]).set_index("account_id").loc[valid.account_id]
        np.testing.assert_array_equal(labels.default_6m, valid.default_6m)
        np.testing.assert_allclose(labels.exposure_kwd, valid.exposure_kwd)
        if unseen:
            train = cohort_rows(train, owners, held, include=False)
            valid = cohort_rows(valid, owners, held, include=True)
        truth = (scorer.Truth(scorer.CREDIT, valid.account_id.tolist(), valid.account_id.map(owners).tolist(),
                              valid.default_6m.tolist(), valid.exposure_kwd.tolist(), ["all"] * len(valid))
                 if unseen else kit.credit_validation(data))
        baseline = predict(fit("credit", train, "default_6m", CREDIT_CATS, "sklearn"), valid)
        del train
        hazard = predict_hazard(
            fit_hazard(cd, cutoff, held if unseen else (), mature_only=mature_only), valid
        )
        scores = {}
        for name, p in (("current", baseline), ("hazard", hazard), ("average", (hazard + baseline) / 2)):
            metrics = scorer.score_credit(truth, dict(zip(valid.account_id, p)), "all")
            scores[name] = {key: metrics[key] for key in ("score", "ap", "lce", "loss_ratio")}
        results.append(dict(snapshot=cutoff, unseen=unseen, mature_only=mature_only, accounts=len(valid),
                            defaults=int(valid.default_6m.sum()), scores=scores))
        output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(cutoff, unseen, scores, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    experiment = commands.add_parser("compare")
    for name in ("data", "tools", "output"):
        experiment.add_argument(name, type=Path)
    experiment.add_argument("--mature-only", action="store_true",
                            help="Use the kit's training snapshot limit for both models")
    candidate = commands.add_parser("build-candidate")
    candidate.add_argument("data", type=Path, help="Original labeled competition data directory")
    candidate.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "compare":
        compare(CreditData(args.data), args.data, args.tools, args.output, mature_only=args.mature_only)
    else:
        build_candidate(args.data, args.output)
