"""Backtest comp-based forecasts on the 90 items launched in FY26, then forecast the 30 upcoming FY27 items.

    python analysis/run_backtest.py
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from comps.forecast import HORIZON, comp_baseline, group_baseline, launch_curve  # noqa: E402
from comps.similarity import explain, pick_comps  # noqa: E402

DATA, OUT, DOCS = ROOT / "data", ROOT / "output", ROOT / "docs"
FY25_START = date(2024, 6, 30)
FOLDS = 5


def week_index(d: str) -> int:
    return (date.fromisoformat(d) - FY25_START).days // 7


def main() -> None:
    OUT.mkdir(exist_ok=True)
    items = pd.read_csv(DATA / "items.csv", keep_default_na=False)
    sales = pd.read_csv(DATA / "weekly_sales.csv.gz")
    sales["week_index"] = sales.week_start.map(week_index)
    pool = items[items.status == "established"]
    launched = items[items.status == "launched_fy26"].reset_index(drop=True)

    # baselines (no launch curve yet) and actuals for every launched item
    rows = []
    for it in launched.itertuples(index=False):
        it = pd.Series(it._asdict())
        launch = week_index(it.launch_week_start)
        comps = pick_comps(it, pool)
        actual = sales[sales.item_id == it.item_id].set_index("week_index").units.reindex(
            range(launch, launch + HORIZON), fill_value=0).to_numpy()
        rows.append({"item": it, "actual": actual,
                     "Comps (top 5)": comp_baseline(it, comps, sales, launch),
                     "Subcategory average": group_baseline(pool, sales, launch, pool.subcategory == it.subcategory),
                     "Category average": group_baseline(pool, sales, launch, pool.category == it.category)})
    methods = ["Category average", "Subcategory average", "Comps (top 5)"]

    # 5-fold: each fold's launch curve is learned from the other folds' items
    fold = np.arange(len(rows)) % FOLDS
    results = []
    for f in range(FOLDS):
        train = [r for r, k in zip(rows, fold) if k != f]
        for m in methods:
            curve = launch_curve(np.array([r["actual"] for r in train]), np.array([r[m] for r in train]))
            for r, k in zip(rows, fold):
                if k == f:
                    fc = r[m] * curve
                    results.append({"item_id": r["item"].item_id, "subcategory": r["item"].subcategory, "method": m,
                                    "actual_26wk": int(r["actual"].sum()), "forecast_26wk": round(float(fc.sum()), 1),
                                    "abs_weekly_error": float(np.abs(fc - r["actual"]).sum())})
    res = pd.DataFrame(results)
    res["pct_error_26wk"] = (res.forecast_26wk - res.actual_26wk) / res.actual_26wk
    res.to_csv(OUT / "backtest_items.csv", index=False)
    score = res.groupby("method").agg(
        weekly_wape=("abs_weekly_error", lambda s: s.sum() / res.loc[s.index, "actual_26wk"].sum()),
        median_abs_error_26wk=("pct_error_26wk", lambda s: s.abs().median()),
        within_25pct=("pct_error_26wk", lambda s: (s.abs() <= 0.25).mean()),
        bias=("pct_error_26wk", "median")).reindex(methods)
    score.to_csv(OUT / "backtest_scores.csv")

    # forecast the upcoming items, with comps a category manager can check
    curve = launch_curve(np.array([r["actual"] for r in rows]), np.array([r["Comps (top 5)"] for r in rows]))
    pd.DataFrame({"week_since_launch": np.arange(1, HORIZON + 1), "share_of_run_rate": curve.round(3)}).to_csv(
        OUT / "launch_curve.csv", index=False)
    comp_rows, fc_rows = [], []
    last_week = int(sales.week_index.max())
    for it in items[items.status == "upcoming_fy27"].itertuples(index=False):
        it = pd.Series(it._asdict())
        launch = week_index(it.launch_week_start)
        # use the most recent full year of comp sales: shift the window back so it ends within history
        shift = 52 * int(np.ceil(max(0, launch + HORIZON - 1 - last_week) / 52))
        comps = pick_comps(it, pool)
        base = comp_baseline(it, comps, sales, launch - shift)
        fc = base * curve
        for c in comps.itertuples(index=False):
            c = pd.Series(c._asdict())
            comp_rows.append({"new_item_id": it.item_id, "new_item": it.description, "rank": c["rank"],
                              "comp_item_id": c.item_id, "similarity": round(c.similarity, 3), "why": explain(it, c)})
        for t in range(HORIZON):
            fc_rows.append({"item_id": it.item_id, "description": it.description, "launch_week_start": it.launch_week_start,
                            "week_since_launch": t + 1, "forecast_units": round(float(fc[t]), 1)})
    pd.DataFrame(comp_rows).to_csv(OUT / "upcoming_comps.csv", index=False)
    fcdf = pd.DataFrame(fc_rows)
    fcdf.to_csv(OUT / "upcoming_forecast.csv", index=False)
    initial = fcdf.groupby(["item_id", "description"]).forecast_units.sum().round(0).sort_values(ascending=False)

    fmt = score.copy()
    for c in fmt.columns:
        fmt[c] = fmt[c].map("{:.0%}".format)
    md = ["# New item forecast results (synthetic data)", "",
          f"Backtest on the {len(launched)} items launched in FY26 weeks 1-26, using 5-fold cross-validation for the launch curve. "
          "Every method uses the same launch curve logic; only the demand baseline differs.", "",
          fmt.to_markdown(), "",
          "- weekly_wape: total weekly miss over the first 26 weeks divided by total actual units.",
          "- median_abs_error_26wk: median absolute error of the 26-week total, the number used to size the first buy.",
          "- within_25pct: share of items whose 26-week total landed within 25% of actual.",
          "- bias: median signed error of the 26-week total (positive means over-forecast).", "",
          "## Upcoming FY27 items: 26-week forecast (top 10)", "", initial.head(10).reset_index().to_markdown(index=False, floatfmt=",.0f"), ""]
    (DOCS / "results.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
