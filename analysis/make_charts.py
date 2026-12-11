"""Charts for the README. Run after run_backtest.py."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, INK, INK2, GRID, GRAY = "#257de0", "#191919", "#666666", "#e6e6e6", "#9c9c9c"
ROOT = Path(__file__).resolve().parents[1]
OUT, IMG = ROOT / "output", ROOT / "images"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})


def accuracy_chart() -> None:
    s = pd.read_csv(OUT / "backtest_scores.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    y = np.arange(len(s))
    ax.barh(y, s.within_25pct * 100, color=[GRAY, GRAY, BLUE], height=0.5)
    for yi, v in zip(y, s.within_25pct):
        ax.text(v * 100 + 1, yi, f"{v:.0%}", va="center", color=INK)
    ax.set_yticks(y, s.index)
    ax.set_xlim(0, 70)
    ax.set_xlabel("Share of FY26 launches whose 26-week total landed within 25% of actual")
    ax.grid(axis="y", visible=False)
    ax.set_title("Comps get twice as many launches close as a category average", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(IMG / "backtest_accuracy.png", dpi=150)
    plt.close(fig)


def scatter_chart() -> None:
    r = pd.read_csv(OUT / "backtest_items.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, sharey=True)
    lim = (max(5, r[["actual_26wk", "forecast_26wk"]].min().min() * 0.8), r[["actual_26wk", "forecast_26wk"]].max().max() * 1.2)
    for ax, m, c in zip(axes, ["Category average", "Comps (top 5)"], [GRAY, BLUE]):
        d = r[r.method == m]
        ax.fill_between(lim, [lim[0] * 0.75, lim[1] * 0.75], [lim[0] * 1.25, lim[1] * 1.25], color=GRID, lw=0)
        ax.plot(lim, lim, color=INK2, lw=1)
        ax.scatter(d.actual_26wk, d.forecast_26wk, s=22, color=c, edgecolor="white", lw=0.6, zorder=3)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lim); ax.set_ylim(lim)
        fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")
        ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
        ax.set_xlabel("Actual units, first 26 weeks")
        ax.set_title(m, loc="left", color=INK)
    axes[0].set_ylabel("Forecast units, first 26 weeks")
    axes[1].text(lim[0] * 1.2, lim[1] / 1.6, "shaded band: within 25%", color=INK2)
    fig.tight_layout()
    fig.savefig(IMG / "forecast_vs_actual.png", dpi=150)
    plt.close(fig)


def curve_chart() -> None:
    c = pd.read_csv(OUT / "launch_curve.csv")
    fig, ax = plt.subplots(figsize=(7.5, 3))
    ax.plot(c.week_since_launch, c.share_of_run_rate * 100, color=BLUE, lw=2)
    wk = int(c.loc[c.share_of_run_rate >= 0.9, "week_since_launch"].min())
    ax.axvline(wk, color=GRAY, lw=1, ls="--")
    ax.text(wk + 0.4, 20, f"90% by week {wk}", color=INK2)
    ax.set_ylim(0, 110)
    ax.set_xlabel("Weeks since launch")
    ax.set_ylabel("% of run-rate demand")
    ax.set_title("New items take about three months to reach their run rate", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(IMG / "launch_curve.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    IMG.mkdir(exist_ok=True)
    accuracy_chart(); scatter_chart(); curve_chart()
    print("charts written")
