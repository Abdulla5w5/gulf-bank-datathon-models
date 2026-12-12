"""Payment-state features measured at the current month-end."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


def state(cd, t):
    if t < 4:
        raise ValueError("Payment transitions require five month-ends")
    salary = cd.cust.monthly_salary.to_numpy(float)
    salary = np.where(salary > 0, salary, np.nan)
    owner = pd.factorize(cd.cust_of)[0]
    if (owner < 0).any():
        raise ValueError("Missing owner")
    data = {}

    def other(values):
        return np.bincount(owner, weights=values)[owner] - values

    def monthly(source):
        return cd._cust_mat(source[:, :t + 1]) / salary[:, None]

    cash = monthly(cd.CASH)
    debit = monthly(cd.DS)
    deposit = monthly(cd.EB)
    income = monthly(cd.SAL)
    paid = cd.PAID[:, :t + 1]
    due = cd.DUE[:, :t + 1]
    ratio = paid / np.where(due > 0, due, np.nan)
    buckets = np.ceil(np.nan_to_num(cd.D[:, :t + 1]) / 30)
    for lag in range(4):
        j = t - lag
        late = buckets[:, j]
        missed = (paid[:, j] == 0) & (due[:, j] > 0)
        rolling = (late > buckets[:, j - 1]) & (late > 0)
        for key, value in {
            "stage": late, "paid": ratio[:, j], "roll": rolling,
            "other_stage": other(late), "other_roll": other(rolling),
            "other_miss": other(missed), "other_short": other(ratio[:, j] < 1),
            "income": income[:, j], "reserve": deposit[:, j],
            "cash_share": cash[:, j] / np.maximum(cash[:, j] + debit[:, j], .001),
            "reserve_delta": deposit[:, j] - deposit[:, j-1],
        }.items():
            data[f"{key}_{lag}"] = value
    data["unpaid_run"] = np.cumprod(paid[:, ::-1] == 0, axis=1).sum(axis=1)
    data["low_run"] = np.cumprod(income[:, ::-1] < .8, axis=1).sum(axis=1)
    data["prior_cures"] = ((buckets[:, :-1] > 0) & (buckets[:, 1:] == 0)).sum(axis=1)
    data["other_cures"] = other(data["prior_cures"])
    data["other_defaults"] = other((buckets >= 3).any(axis=1))
    data["late_rate"] = (buckets > 0).sum(axis=1) / np.maximum(np.isfinite(paid).sum(axis=1), 1)
    data["sibling_count"] = other(np.isfinite(paid[:, -1]))
    data["card"] = cd.acc["product"].eq("credit_card").to_numpy()
    data["load"] = due[:, -1] / salary
    data["all_load"] = data["load"] + other(np.nan_to_num(data["load"]))
    data["util"] = cd.B[:, t] / np.maximum(cd.limit, 1)
    data["util_change"] = (cd.B[:, t] - cd.B[:, t-3]) / np.maximum(cd.limit, 1)
    data["salary"] = salary
    data["private"] = cd.cust.employer_type.eq("Private").to_numpy()
    return pd.DataFrame(data, index=cd.ids).astype(float)


def train_state(x, y):
    return HistGradientBoostingClassifier(max_iter=135, learning_rate=.06, max_leaf_nodes=9,
                                          min_samples_leaf=60, l2_regularization=5,
                                          early_stopping=False, random_state=42).fit(x, y)


def fit_overdue(cd, snapshots):
    samples = []
    for snapshot in snapshots:
        t = cd.t(snapshot)
        active = cd.alive(t) & (cd.D[:, t] > 0)
        frame = state(cd, t).loc[active].copy()
        frame["target"] = cd.labels(t)[active]
        samples.append(frame)
    training = pd.concat(samples, ignore_index=True)
    target = training.pop("target")
    return train_state(training, target)


def blend_overdue(model, cd, t, rows, baseline):
    active = rows.dpd.between(0, 90, inclusive="neither").to_numpy()
    if t < 4 or not active.any():
        return baseline
    features = state(cd, t).loc[rows.loc[active, "account_id"]]
    result = baseline.copy()
    result[active] = (2 * baseline[active] + model.predict_proba(features)[:, 1]) / 3
    return result


def fit_timing(cd, first, cutoff, included=None, *, reachable=False):
    """Use observed months up to the first default or the cutoff, whichever comes first."""
    end = cd.t(cutoff)
    samples = []
    for t in range(cd.t(first), end):
        active = cd.alive(t) & (cd.D[:, t] > 0)
        if included is not None:
            active &= included
        features = state(cd, t).loc[active]
        for k in range(1, min(6, end - t) + 1):
            event = cd.D[:, t + k] >= 90
            selected = active
            if reachable:
                possible = cd.D[:, t] + 30 * k >= 90
                if np.any(active & ~possible & event):
                    raise ValueError("A default occurred earlier than the 30-day step model permits")
                selected = active & possible
            rows = features.loc[cd.ids[selected]].copy()
            rows["month"] = k
            rows["target"] = event[selected]
            samples.append(rows)
            active &= ~event
    training = pd.concat(samples, ignore_index=True)
    target = training.pop("target")
    return train_state(training, target)


def blend_timing(model, cd, t, rows, baseline, *, reachable=False):
    active = rows.dpd.between(0, 90, inclusive="neither").to_numpy()
    if t < 4 or not active.any():
        return baseline
    features = state(cd, t).loc[rows.loc[active, "account_id"]]
    survival = np.ones(len(features))
    dpd = rows.loc[active, "dpd"].to_numpy()
    for k in range(1, 7):
        hazard = model.predict_proba(features.assign(month=k))[:, 1]
        if reachable:
            hazard = np.where(dpd + 30 * k >= 90, hazard, 0)
        survival *= 1 - hazard
    result = baseline.copy()
    result[active] = (3 * baseline[active] + (1 - survival)) / 4
    return result
