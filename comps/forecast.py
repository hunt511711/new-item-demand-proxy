"""Turn comps into a 26-week launch forecast, and the baselines it is judged against."""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 26
ELASTICITY = 1.2


def year_ago_units(sales: pd.DataFrame, item_ids, week_indexes: np.ndarray) -> np.ndarray:
    """Units for each item in the weeks exactly 52 weeks before week_indexes. Missing weeks count as 0."""
    piv = sales[sales.item_id.isin(item_ids)].pivot_table(index="item_id", columns="week_index", values="units", aggfunc="sum")
    piv = piv.reindex(index=list(item_ids), columns=week_indexes - 52).fillna(0)
    return piv.to_numpy()


def comp_baseline(new: pd.Series, comps: pd.DataFrame, sales: pd.DataFrame, launch: int) -> np.ndarray:
    """Similarity-weighted year-ago demand of the comps over the launch window, adjusted for price."""
    weeks = np.arange(launch, launch + HORIZON)
    units = year_ago_units(sales, comps.item_id, weeks)
    price_adj = (new.unit_price / comps.unit_price.to_numpy()) ** -ELASTICITY
    w = comps.similarity.to_numpy()
    return (units * price_adj[:, None] * w[:, None]).sum(axis=0) / w.sum()


def group_baseline(pool: pd.DataFrame, sales: pd.DataFrame, launch: int, mask: pd.Series) -> np.ndarray:
    """Average year-ago demand of every established item in a group (subcategory or category)."""
    ids = pool[mask].item_id
    return year_ago_units(sales, ids, np.arange(launch, launch + HORIZON)).mean(axis=0)


def launch_curve(actuals: np.ndarray, baselines: np.ndarray) -> np.ndarray:
    """Share of steady-state demand reached in each week since launch, from items already launched."""
    ratio = actuals.sum(axis=0) / np.maximum(baselines.sum(axis=0), 1e-9)
    return np.minimum(ratio / ratio[-8:].mean(), 1.0)
