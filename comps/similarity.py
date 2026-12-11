"""Score how alike two items are and pick the closest established items as comps."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TIER_RANK = {"Value": 0, "Standard": 1, "Premium": 2}


@dataclass(frozen=True)
class Weights:
    price: float = 1.2        # per unit of |log price ratio|
    tier: float = 0.6         # per tier step
    pack: float = 0.8         # per unit of |log pack ratio|
    attributes: float = 1.0   # times (1 - Jaccard overlap of attribute words)
    other_subcategory: float = 2.5


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def distance(new: pd.Series, cands: pd.DataFrame, w: Weights = Weights()) -> np.ndarray:
    words = set(new.attributes.split())
    d = (w.price * np.abs(np.log(cands.unit_price / new.unit_price))
         + w.tier * np.abs(cands.brand_tier.map(TIER_RANK) - TIER_RANK[new.brand_tier])
         + w.pack * np.abs(np.log(cands.pack_size / new.pack_size))
         + w.attributes * (1 - cands.attributes.map(lambda a: jaccard(words, set(a.split()))))
         + w.other_subcategory * (cands.subcategory != new.subcategory))
    return d.to_numpy()


def pick_comps(new: pd.Series, pool: pd.DataFrame, k: int = 5, w: Weights = Weights()) -> pd.DataFrame:
    """Return the k closest items in the same category, with a similarity score between 0 and 1."""
    cands = pool[pool.category == new.category]
    d = distance(new, cands, w)
    order = np.argsort(d)[:k]
    out = cands.iloc[order][["item_id", "subcategory", "brand_tier", "pack_size", "unit_price", "attributes"]].copy()
    out["distance"] = d[order]
    out["similarity"] = np.exp(-d[order])
    out["rank"] = np.arange(1, len(out) + 1)
    return out


def explain(new: pd.Series, comp: pd.Series) -> str:
    """One line a category manager can check: what matches and what differs."""
    parts = ["same subcategory" if comp.subcategory == new.subcategory else f"different subcategory ({comp.subcategory})"]
    shared = set(new.attributes.split()) & set(comp.attributes.split())
    if shared:
        parts.append("shares " + ", ".join(sorted(shared)))
    if comp.brand_tier != new.brand_tier:
        parts.append(f"{comp.brand_tier.lower()} tier")
    ratio = comp.unit_price / new.unit_price
    if abs(np.log(ratio)) > 0.1:
        parts.append(f"price {ratio:.0%} of new item")
    if comp.pack_size != new.pack_size:
        parts.append(f"{comp.pack_size}-pack")
    return "; ".join(parts)
