"""Optimization subsets store only the dataset's id column; load_subset rebuilds their rows."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_subset(subset_path: str | Path, dataset: pd.DataFrame) -> pd.DataFrame:
    """The subset's rows, in its order, from `dataset`, the table it was drawn from. A file holding
    whole rows is returned as is."""
    subset = pd.read_csv(subset_path)
    if len(subset.columns) > 1:
        return subset
    id_col = subset.columns[0]
    rows = dataset.drop_duplicates(subset=id_col, keep="first")
    rows = rows.set_index(rows[id_col].astype(str), drop=False)
    keys = subset[id_col].astype(str)
    missing = sorted(set(keys) - set(rows.index))
    if missing:
        raise ValueError(f"{subset_path}: {len(missing)} ids are not in the dataset, e.g. {missing[:3]}")
    return rows.loc[keys].reset_index(drop=True)
