"""Payment behaviour for accounts that are current at the scoring date."""
import numpy as np
import pandas as pd
from roll import state, train_state


def fit_group_models(x, y, owners):
    """Train on four of five customer groups, keeping linked accounts together."""
    codes, customers = pd.factorize(owners, sort=True)
    if (codes < 0).any():
        raise ValueError("Missing customer")
    groups = np.random.default_rng(42).permutation(len(customers))[codes] % 5
    return [train_state(x[groups != k], y[groups != k]) for k in range(5)]


def early_features(cd, t):
    frame = state(cd, t)
    owner = pd.factorize(cd.cust_of)[0]
    cap = np.maximum(cd.limit, 1)
    for lag in range(3):
        j = t - lag
        balance = cd.B[:, j - 1]
        for name, x in {
            "spending": cd.SPEND[:, j] / cap,
            "prior_util": balance / cap,
            "paid_fraction": cd.PAID[:, j] / np.maximum(balance, 1),
            "missed_due": np.maximum(cd.DUE[:, j] - cd.PAID[:, j], 0) / cap,
        }.items():
            values = np.where(frame.card.to_numpy() == 1, x, np.nan)
            frame[f"{name}_{lag}"] = values
            frame[f"owner_{name}_{lag}"] = np.bincount(owner, np.nan_to_num(values))[owner]
    salary = np.maximum(frame.salary.to_numpy(), 1)
    for name, matrix in (("cash", cd.CASH), ("debit", cd.DS), ("activity", cd.DC)):
        hist = cd._cust_mat(matrix[:, :t + 1])
        usual = np.nanmean(hist[:, :-2], axis=1)
        frame[f"{name}_change"] = np.nanmean(hist[:, -2:], axis=1) / np.maximum(usual, .01)
        frame[f"{name}_now"] = hist[:, -1] / salary
    frame["other_distress"] = frame.other_roll_0 + frame.other_miss_0
    frame["low_count"] = (frame[[f"income_{j}" for j in range(4)]] < .8).sum(axis=1)
    return frame


def fit_current(cd, snapshots):
    samples = []
    for snapshot in snapshots:
        t = cd.t(snapshot)
        active = cd.D[:, t] == 0
        rows = early_features(cd, t).loc[active].copy()
        rows["target"] = cd.labels(t)[active]
        samples.append(rows)
    training = pd.concat(samples)
    target = training.pop("target")
    return fit_group_models(training, target, cd.acc.loc[training.index, "customer_id"])


def blend_current(models, cd, t, rows, baseline):
    current = rows.dpd.eq(0).to_numpy()
    if t < 4 or not current.any():
        return baseline
    features = early_features(cd, t).loc[rows.loc[current, "account_id"]]
    specialist = np.mean([model.predict_proba(features)[:, 1] for model in models], axis=0)
    result = baseline.copy()
    # Reduce the specialist's influence on low-risk, current accounts.
    weight = np.minimum(1, baseline[current] / .1) / 3
    result[current] += weight * (specialist - baseline[current])
    return result
