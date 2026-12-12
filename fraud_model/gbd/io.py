"""Load organizer files and rename columns to the canonical names in config."""
from pathlib import Path

import pandas as pd

from . import config


def load(name, data_dir=None):
    """Return a DataFrame with canonical column names, or None if not provided."""
    fname = config.FILES.get(name)
    if fname is None:
        return None
    path = Path(data_dir or config.DATA_DIR) / fname
    if not path.exists():
        return None
    mapping = config.COLUMNS[name]
    real_to_canon = {real: canon for canon, real in mapping.items()}
    id_real = [real for canon, real in mapping.items() if canon in config.ID_COLUMNS]
    df = pd.read_csv(path, dtype={c: str for c in id_real}, low_memory=False)
    df = df.rename(columns=real_to_canon)
    return normalize(name, df)


def normalize(name, df):
    """Apply canonical types. Also used by tests on in-memory frames."""
    df = df.copy()
    for c in config.ID_COLUMNS & set(df.columns):
        df[c] = df[c].astype(str)
    if "month" in df.columns:
        df["month"] = to_month(df["month"])
    for c in ("timestamp", "label_available_at"):
        if c in df.columns:
            # "mixed": tolerate rows with and without seconds/ISO 'T'/offsets (P7)
            df[c] = pd.to_datetime(df[c], format="mixed")
    if "channel" in df.columns:
        df["channel"] = df["channel"].astype(str).str.lower().str.strip()
    return df


def to_month(s):
    """Any month-like values -> pandas monthly Period."""
    if isinstance(s.dtype, pd.PeriodDtype):
        return s
    return pd.to_datetime(s.astype(str), format="mixed").dt.to_period("M")


def load_all(data_dir=None):
    return {name: load(name, data_dir) for name in config.FILES}
