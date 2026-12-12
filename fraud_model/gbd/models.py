"""Model factory and shared helpers."""
import hashlib

import pandas as pd

from . import config

try:  # LightGBM needs `brew install libomp` on macOS
    import lightgbm as lgb
    HAS_LGBM = True
except Exception:  # noqa: BLE001
    HAS_LGBM = False


def make_classifier(kind="credit", backend="auto"):
    """Gradient boosting with conservative settings (robustness > leaderboard)."""
    # No random early stopping: a random validation split puts other months of
    # the same account/card on both sides and overfits (see docs/CHANGELOG.md, v2).
    if kind == "credit" and backend in ("auto", "sklearn"):
        # v4 (P1): the teammate's shallow scikit-learn settings. Same or better
        # Brier on all 4 benchmark datasets, and the only setup that did not lose
        # on real Home Credit data, where LightGBM's probabilities were worse
        # (docs/MERGE_PROPOSAL.md). Force LightGBM with backend="lightgbm".
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(
            max_iter=115, max_leaf_nodes=12, learning_rate=0.06, min_samples_leaf=60,
            l2_regularization=2.0, early_stopping=False,
            categorical_features="from_dtype", random_state=config.RANDOM_SEED)
    use_lgbm = HAS_LGBM if backend == "auto" else backend == "lightgbm"
    if use_lgbm:
        return lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=4, num_leaves=15,
            min_child_samples=400 if kind == "credit" else 100,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=3.0,
            random_state=config.RANDOM_SEED, verbose=-1)
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=150, max_depth=4,
        min_samples_leaf=400 if kind == "credit" else 100,
        l2_regularization=3.0, early_stopping=False,
        categorical_features="from_dtype", random_state=config.RANDOM_SEED)


def backend_name(model):
    return type(model).__name__


class CategoryEncoder:
    """Fix category lists at training time so scoring data encodes identically."""

    def __init__(self, cols):
        self.cols = cols
        self.cats = {}

    def fit(self, df):
        for c in self.cols:
            self.cats[c] = sorted(df[c].dropna().astype(str).unique().tolist())
        return self

    def transform(self, df):
        df = df.copy()
        for c in self.cols:
            df[c] = pd.Categorical(df[c].astype(str), categories=self.cats[c])
        return df


def is_holdout_customer(ids, share=None):
    """Stable pseudo-random split of customers that never enter training."""
    share = config.HOLDOUT_CUSTOMER_SHARE if share is None else share
    cut = int(share * 10000)
    return pd.Series([int(hashlib.md5(str(i).encode()).hexdigest()[:8], 16) % 10000 < cut
                      for i in ids], index=getattr(ids, "index", None))


def assert_no_id_features(features):
    bad = set(features) & config.ID_COLUMNS
    assert not bad, f"ID columns must never be features: {bad}"
