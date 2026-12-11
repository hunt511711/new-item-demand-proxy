"""Generate a hardware assortment with two years of weekly sales, recent launches and upcoming new items.

Every number is synthetic and seeded.

    python generator/generate_data.py
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 4242
OUT = Path(__file__).resolve().parents[1] / "data"
FY25_START = date(2024, 6, 30)
WEEKS = 104  # FY25 and FY26
TIERS = {"Value": (0.75, 1.30), "Standard": (1.00, 1.00), "Premium": (1.45, 0.62)}  # price mult, volume mult

# category: subcategory: (base weekly units, base price, season, tokens, pack sizes)
CATALOG = {
    "Power Tools": {
        "Drills": (14, 89, "flat", ["cordless", "20V", "LED-light", "brushless", "kit", "compact", "hammer"], [1]),
        "Saws": (8, 129, "flat", ["circular", "cordless", "laser-guide", "blade-included", "compact"], [1]),
        "Batteries": (22, 59, "flat", ["20V", "fast-charge", "4Ah", "twin", "charger", "fuel-gauge"], [1, 2]),
    },
    "Hand Tools": {
        "Hammers": (18, 19, "flat", ["claw", "framing", "fiberglass", "anti-vibe", "16oz", "rip"], [1]),
        "Wrenches": (16, 24, "flat", ["adjustable", "combination", "set", "metric", "wide-jaw", "ratcheting"], [1]),
        "Tape Measures": (26, 14, "flat", ["25ft", "nylon-coated", "magnetic", "wide", "locking"], [1, 2]),
    },
    "Paint": {
        "Interior Paint": (30, 38, "spring", ["eggshell", "one-coat", "gallon", "white", "primer", "low-VOC"], [1]),
        "Brushes": (34, 11, "spring", ["angled", "2in", "no-shed", "synthetic", "trim"], [1, 3]),
        "Caulk": (40, 6, "spring", ["silicone", "paintable", "white", "mold-resistant", "kitchen", "bath"], [1, 4, 12]),
    },
    "Lawn & Garden": {
        "Hoses": (20, 34, "spring", ["50ft", "lead-free", "kink-free", "heavy-duty", "expandable"], [1]),
        "Fertilizer": (28, 26, "spring", ["lawn", "organic", "slow-release", "5000sqft", "weed-and-feed"], [1]),
        "Pruners": (14, 22, "spring", ["bypass", "titanium", "loppers", "ergonomic"], [1]),
    },
    "Plumbing": {
        "Faucets": (9, 119, "flat", ["kitchen", "touchless", "pull-down", "chrome", "spot-resist", "single-handle"], [1]),
        "Fittings": (45, 5, "flat", ["PVC", "1/2in", "elbow", "push-fit", "lead-free"], [1, 10, 25]),
        "Toilet Repair": (24, 16, "flat", ["flapper", "fill-valve", "universal", "kit", "wax-ring"], [1]),
    },
    "Electrical": {
        "Bulbs": (55, 9, "winter", ["LED", "A19", "energy-saver", "daylight", "long-life", "dimmable", "60W"], [1, 4, 8]),
        "Extension Cords": (21, 18, "winter", ["outdoor", "lighted", "25ft", "heavy-duty", "3-outlet"], [1]),
        "Switches": (25, 7, "flat", ["dimmer", "smart", "decorator", "3-way", "white"], [1, 10]),
    },
    "Seasonal": {
        "Ice Melt": (40, 17, "winter", ["pet-safe", "calcium", "fast-acting", "20lb", "concrete-safe"], [1]),
        "Snow Shovels": (16, 29, "winter", ["ergonomic", "steel-edge", "poly", "24in", "pusher"], [1]),
        "Fans": (12, 49, "summer", ["box", "quiet", "oscillating", "20in", "remote"], [1]),
    },
}


SINGULAR = {"Drills": "Drill", "Saws": "Saw", "Batteries": "Battery", "Hammers": "Hammer", "Wrenches": "Wrench",
            "Tape Measures": "Tape Measure", "Brushes": "Paint Brush", "Hoses": "Garden Hose", "Pruners": "Pruner",
            "Faucets": "Faucet", "Fittings": "Pipe Fitting", "Toilet Repair": "Toilet Repair Part", "Bulbs": "Light Bulb",
            "Extension Cords": "Extension Cord", "Switches": "Light Switch", "Snow Shovels": "Snow Shovel", "Fans": "Fan"}


def season_curve(kind: str, fiscal_week: np.ndarray) -> np.ndarray:
    w = (fiscal_week - 1) % 52 + 1
    if kind == "spring":
        return 0.75 + 0.9 * np.exp(-((w - 44) / 7) ** 2)
    if kind == "winter":
        return 0.55 + 1.3 * np.exp(-((w - 28) / 6) ** 2)
    if kind == "summer":
        return 0.45 + 1.4 * np.exp(-((w - 4) / 6) ** 2) + 1.4 * np.exp(-((w - 56) / 6) ** 2)
    return np.ones_like(w, dtype=float)


def main() -> None:
    rng = np.random.default_rng(SEED)
    OUT.mkdir(exist_ok=True)
    token_effect = {(c, s, t): float(np.exp(rng.normal(0, 0.18)))
                    for c, subs in CATALOG.items() for s, v in subs.items() for t in v[3]}
    rows, n = [], 0
    for status, count in [("established", 1100), ("launched_fy26", 90), ("upcoming_fy27", 30)]:
        for _ in range(count):
            n += 1
            cat = rng.choice(list(CATALOG))
            sub = rng.choice(list(CATALOG[cat]))
            base_units, base_price, season, tokens, packs = CATALOG[cat][sub]
            tier = rng.choice(list(TIERS), p=[0.3, 0.45, 0.25])
            chosen = list(rng.choice(tokens, size=int(rng.integers(2, 4)), replace=False))
            pack = int(rng.choice(packs))
            price = round(base_price * TIERS[tier][0] * pack ** 0.8 * float(np.exp(rng.normal(0, 0.15))), 2)
            effect = np.prod([token_effect[(cat, sub, t)] for t in chosen])
            units = (base_units * TIERS[tier][1] * effect * (price / (base_price * TIERS[tier][0] * pack ** 0.8)) ** -1.2
                     / pack ** 0.6 * float(np.exp(rng.normal(0, 0.30))))
            if status == "established":
                launch = -int(rng.integers(30, 400))
            elif status == "launched_fy26":
                launch = 52 + int(rng.integers(0, 26))   # FY26 weeks 1-26
            else:
                launch = 104 + int(rng.integers(8, 30))
            label = SINGULAR.get(sub, sub)
            rows.append({"item_id": f"N{n:05d}" if status != "established" else f"E{n:05d}", "status": status,
                         "category": cat, "subcategory": sub, "brand_tier": tier, "pack_size": pack,
                         "unit_price": price, "attributes": " ".join(chosen), "season_profile": season,
                         "description": f"{tier} {' '.join(chosen)} {label}" + (f" {pack}-pack" if pack > 1 else ""),
                         "launch_week_index": launch, "true_units": units})
    items = pd.DataFrame(rows)

    weeks = np.arange(WEEKS)
    sales = []
    for it in items[items.status != "upcoming_fy27"].itertuples():
        t = weeks - it.launch_week_index
        ramp = np.where(t < 0, 0.0, 1 - np.exp(-(t + 1) / 4.0))
        lam = it.true_units * season_curve(it.season_profile, weeks + 1) * ramp
        units = rng.poisson(lam)
        live = t >= 0
        for w in weeks[live]:
            sales.append((it.item_id, w, int(units[w])))
    s = pd.DataFrame(sales, columns=["item_id", "week_index", "units"])
    s["week_start"] = [(FY25_START + timedelta(weeks=int(w))).isoformat() for w in s.week_index]
    s["fiscal_year"] = np.where(s.week_index < 52, 2025, 2026)
    s["fiscal_week"] = s.week_index % 52 + 1
    s[["item_id", "week_start", "fiscal_year", "fiscal_week", "units"]].to_csv(OUT / "weekly_sales.csv.gz", index=False, compression="gzip")

    first = FY25_START
    items["launch_week_start"] = [(first + timedelta(weeks=int(w))).isoformat() if w >= 0 else "" for w in items.launch_week_index]
    items.drop(columns=["true_units", "launch_week_index"]).to_csv(OUT / "items.csv", index=False)
    print(items.status.value_counts().to_dict(), f"{len(s):,} weekly sales rows")


if __name__ == "__main__":
    main()
