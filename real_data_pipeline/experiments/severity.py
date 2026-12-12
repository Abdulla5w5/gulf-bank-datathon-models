"""Exploratory default rates by recent payment in the last delinquency stage."""
import numpy as np


def fit_rates(cd, snapshots, included=None):
    if included is None:
        included = np.ones(len(cd.ids), dtype=bool)
    events = np.zeros(2)
    counts = np.zeros(2)
    for snapshot in snapshots:
        t = cd.t(snapshot)
        selected = included & cd.alive(t) & (cd.D[:, t] > 60)
        paid = (cd.PAID[selected, t] > 0).astype(int)
        counts += np.bincount(paid, minlength=2)
        events += np.bincount(paid, weights=cd.labels(t)[selected], minlength=2)
    return np.divide(events, counts, out=np.full(2, np.nan), where=counts > 0)


def shrink(rates, dpd, paid, baseline):
    prior = rates[(paid > 0).astype(int)]
    selected = (dpd > 60) & (dpd < 90) & np.isfinite(paid) & np.isfinite(prior)
    return np.where(selected, (3 * baseline + prior) / 4, baseline)
