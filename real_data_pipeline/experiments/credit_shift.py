"""Measure sustained departures from a customer's normal mix of spending and deposits."""
import numpy as np
import pandas as pd


def shifts(cd, t):
    # Compare recent months with the preceding history.
    salary = cd.cust.monthly_salary.to_numpy(float)[:, None]
    salary = np.where(salary > 0, salary, np.nan)
    def history(matrix):
        return cd._cust_mat(matrix[:, :t + 1])

    cash = history(cd.CASH) / salary
    debit = history(cd.DS) / salary
    count = history(cd.DC)
    deposit = history(cd.EB) / salary
    income = history(cd.SAL) / salary
    codes = pd.factorize(cd.cust_of)[0]
    if (codes < 0).any():
        raise ValueError("Missing account owner")
    paid = np.zeros((codes.max() + 1, t + 1))
    np.add.at(paid, codes, np.nan_to_num(cd.PAID[:, :t + 1]))
    change = np.diff(deposit, axis=1, prepend=np.nan)
    residual = change - income + debit + cash + paid[codes] / salary
    features = {}
    for length in (1, 3, 6):
        if t + 1 < length:
            continue
        shifts = []
        for name, series in (("cash", cash), ("debit", -debit), ("count", -np.log1p(count))):
            prior = series[:, :-length]
            recent = series[:, -length:]
            center = np.nanmean(prior, axis=1)
            delta = np.nanmean(recent, axis=1) - center
            shifts.append(delta)
            features[f"{name}_shift_{length}"] = delta
        features[f"joint_shift_{length}"] = shifts[0] / .04 + shifts[1] / .06 + shifts[2] / .2
        features[f"residual_{length}"] = np.nanmean(residual[:, -length:], axis=1)
        features[f"drain_{length}"] = np.nanmean(change[:, -length:], axis=1)
        features[f"shortfall_{length}"] = np.nanmean(np.maximum(0, .9 - income[:, -length:]), axis=1)
    return pd.DataFrame(features, index=cd.ids)
