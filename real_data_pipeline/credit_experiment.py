"""Compare credit models on matured snapshots and a permanently reserved customer cohort."""
import argparse
import hashlib
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent / "handover"))
from train import CREDIT_CATS, CreditData, credit_rows, fit, predict, training_months


def reserved(customer):
    # Keep all products of a customer together; independent of input row order.
    return int.from_bytes(hashlib.sha256(customer.encode()).digest()[:4], "big") % 5 == 0


def cohort_rows(frame, customer_by_account, held, *, include):
    customer = frame.account_id.map(customer_by_account)
    if customer.isna().any():
        raise ValueError("missing account-to-customer link")
    return frame[customer.isin(held) == include]


def split_cohorts(train, valid, owners, held, stage):
    if stage == "official_window":
        return train, valid
    return (cohort_rows(train, owners, held, include=False),
            cohort_rows(valid, owners, held, include=stage == "unseen_customers"))


def score_difference(models, customer):
    # Paired resamples keep an owner's linked accounts and both predictions together.
    groups, unique = pd.factorize(customer)
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(300):
        draws = rng.integers(0, len(unique), size=len(unique))
        weights = np.bincount(draws, minlength=len(unique))[groups].tolist()
        differences.append(models["expanded"].metrics(weights)["score"]
                           - models["handover"].metrics(weights)["score"])
    return np.quantile(differences, [0.025, 0.975]).tolist()


def compare(data, scorer):
    official = runpy.run_path(str(scorer))["CreditEval"]
    cd = CreditData(data)
    owners = cd.acc.customer_id
    if owners.isna().any() or not owners.index.is_unique:
        raise ValueError("credit experiment requires a verified owner for each account")
    held = {c for c in owners.unique() if reserved(c)}
    stages = [("development", "2025-05-31"), ("official_window", "2025-11-30"),
              ("unseen_customers", "2025-11-30")]
    rows = credit_rows(cd, training_months(cd.months, stages[-1][1]))
    results = []
    for name, cutoff in stages:
        months = training_months(cd.months, cutoff)
        train = rows[rows.snapshot.isin(months)]
        valid = credit_rows(cd, [cutoff])
        train, valid = split_cohorts(train, valid, owners, held, name)
        extra = [c for c in train if c.startswith("early_")]
        y = valid.default_6m
        models = {}
        for variant in ("dpd_rule", "handover", "expanded"):
            if variant == "dpd_rule":
                p = np.where(valid.dpd > 0, valid.dpd / 90, 0.01)
            else:
                inputs = train.drop(columns=extra) if variant == "handover" else train
                bundle = fit("credit", inputs, "default_6m", CREDIT_CATS, "sklearn")
                p = predict(bundle, valid)
            models[variant] = official(p.tolist(), y.tolist(), valid.exposure_kwd.tolist())
            m = models[variant].metrics()
            result = {k: m[k] for k in ("score", "ap", "ap_skill", "lce", "loss_ratio", "prevalence")}
            result.update(stage=name, snapshot=cutoff, last_training_snapshot=months[-1],
                          variant=variant, training_rows=len(train), accounts=len(valid),
                          defaults=int(y.sum()), roc_auc=roc_auc_score(y, p), brier=brier_score_loss(y, p))
            results.append(result)
            print(json.dumps(result), flush=True)
        if name != "development":
            result["paired_score_gain_ci95"] = score_difference(models, valid.account_id.map(owners))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("scorer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = compare(args.data, args.scorer)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
