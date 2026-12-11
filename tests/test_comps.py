import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from comps.forecast import comp_baseline, launch_curve  # noqa: E402
from comps.similarity import explain, jaccard, pick_comps  # noqa: E402

POOL = pd.DataFrame({
    "item_id": ["A", "B", "C"], "category": ["Power Tools"] * 3, "subcategory": ["Drills", "Drills", "Saws"],
    "brand_tier": ["Standard", "Premium", "Standard"], "pack_size": [1, 1, 1], "unit_price": [90.0, 150.0, 90.0],
    "attributes": ["cordless 20V kit", "cordless brushless", "cordless 20V kit"]})
NEW = pd.Series({"item_id": "N", "category": "Power Tools", "subcategory": "Drills", "brand_tier": "Standard",
                 "pack_size": 1, "unit_price": 95.0, "attributes": "cordless 20V compact"})


def test_jaccard():
    assert jaccard({"a", "b"}, {"b", "c"}) == 1 / 3


def test_closest_comp_is_same_subcategory_and_tier():
    comps = pick_comps(NEW, POOL, k=3)
    assert comps.item_id.tolist()[0] == "A"
    assert comps.item_id.tolist()[-1] == "C"        # a saw ranks last despite identical attributes
    assert (np.diff(comps.similarity) <= 0).all()


def test_explain_mentions_what_differs():
    line = explain(NEW, POOL.iloc[1])
    assert "premium tier" in line and "price" in line


def test_comp_baseline_adjusts_for_price():
    sales = pd.DataFrame({"item_id": ["A"] * 2, "week_index": [0, 1], "units": [100, 100]})
    comps = POOL.iloc[[0]].assign(similarity=1.0)
    cheaper = NEW.copy(); cheaper["unit_price"] = 45.0
    base = comp_baseline(cheaper, comps, sales, launch=52)
    assert base[0] == 100 * 2 ** 1.2 and base[2] == 0   # half the price sells more; weeks without history count 0


def test_launch_curve_rises_to_one():
    actual = np.array([[1, 2, 3] + [4] * 9])
    base = np.full((1, 12), 4.0)
    c = launch_curve(actual, base)
    assert c[0] == 0.25 and c[-1] == 1.0 and (np.diff(c) >= 0).all()


def test_backtest_comps_beat_averages():
    s = pd.read_csv(ROOT / "output/backtest_scores.csv", index_col=0)
    assert s.loc["Comps (top 5)", "weekly_wape"] < s.loc["Subcategory average", "weekly_wape"] < s.loc["Category average", "weekly_wape"]


def test_every_upcoming_item_has_five_comps_and_26_weeks():
    comps = pd.read_csv(ROOT / "output/upcoming_comps.csv")
    fc = pd.read_csv(ROOT / "output/upcoming_forecast.csv")
    assert comps.groupby("new_item_id").size().eq(5).all()
    assert fc.groupby("item_id").size().eq(26).all() and (fc.forecast_units >= 0).all()
