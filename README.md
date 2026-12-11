# New Item Demand Proxy

Forecast the first 26 weeks of a new item that has no sales history by finding the existing items most like it, and prove the method on last year's launches before anyone sizes a first buy with it. Everything runs on seeded synthetic data.

![Forecast vs actual](images/forecast_vs_actual.png)

## The problem

Buyers launch new items every season and have to commit to a first order before a single unit sells. The usual shortcut is "a new drill sells like an average drill", which misses by a wide margin in both directions. The question is whether a set of matched "comp" items gives a better starting forecast, and by how much.

## Approach

1. **Synthetic assortment** (`generator/generate_data.py`). 1,100 established hardware items across 7 categories and 21 subcategories, with brand tier, pack size, price and attribute words (for example "cordless 20V brushless"). Two years of weekly sales (FY25 and FY26) with seasonality by subcategory. Demand depends on those attributes plus item-level noise that no method can see.
   - 90 items launched in the first half of FY26: the backtest set.
   - 30 items launching in FY27: the items to forecast.
2. **Comp matching** (`comps/similarity.py`). For each new item, score every established item in the same category on:
   - price gap (log ratio), brand tier gap, pack size gap;
   - overlap of attribute words (Jaccard);
   - a penalty for a different subcategory.
   The five closest become its comps, each with a plain-language reason a category manager can check ("same subcategory; shares cordless, 20V; price 89% of new item").
3. **Forecast** (`comps/forecast.py`). Similarity-weighted year-ago sales of the comps over the launch weeks, adjusted for price with an elasticity of −1.2, times a **launch curve** learned from past launches (new items do not sell at their run rate on day one).
4. **Backtest** (`analysis/run_backtest.py`). Forecast each of the 90 FY26 launches as if it were new and compare with what it actually sold. The launch curve is learned with 5-fold cross-validation, so no item's own sales shape its forecast. Two baselines use the same curve: subcategory average and category average.

## Results

![Backtest accuracy](images/backtest_accuracy.png)

| Method | Weekly WAPE | Median error, 26-week total | Within 25% | Median bias |
|---|---:|---:|---:|---:|
| Category average | 56% | 48% | 27% | +8% |
| Subcategory average | 44% | 34% | 32% | +7% |
| **Comps (top 5)** | **35%** | **24%** | **52%** | **+3%** |

- Comps cut the median error on the 26-week total in half against a category average (48% to 24%), and land **52% of launches within 25%** of actual against 27%.
- The 26-week total is the number that sizes the first buy, so this is the error that turns into excess stock or early stockouts.
- New items reach 90% of their run rate by about week 13:

![Launch curve](images/launch_curve.png)

### Output for the 30 upcoming items

- `output/upcoming_comps.csv`: five comps per new item with similarity and the reason for each match.
- `output/upcoming_forecast.csv`: 26 weekly forecasts per new item.

Example, a premium garden hose launching in FY27:

| Rank | Comp | Similarity | Why |
|---:|---|---:|---|
| 1 | E00956 | 0.87 | same subcategory; shares expandable, heavy-duty, kink-free; price 89% of new item |
| 2 | E00967 | 0.51 | same subcategory; shares heavy-duty, kink-free; price 116% of new item |
| 3 | E01056 | 0.50 | same subcategory; shares expandable, heavy-duty; price 117% of new item |

Full numbers are in [docs/results.md](docs/results.md).

## Run it

```bash
pip install -r requirements.txt
python generator/generate_data.py   # data/
python analysis/run_backtest.py     # output/ and docs/results.md
python analysis/make_charts.py      # images/
pytest
```

## Repository layout

```
generator/   synthetic items and weekly sales (seed 4242)
comps/       similarity scoring, comp selection, forecast and launch curve
analysis/    backtest, upcoming-item forecast, charts
data/        items and weekly sales (gzipped CSV)
output/      backtest by item, scores, launch curve, comps and forecasts for upcoming items
docs/        results
tests/       unit tests
```

## Notes

- All items and sales are synthetic. Item ids, attributes and descriptions are made up.
- The similarity weights are set by hand. With more launches they could be tuned on the backtest, and attributes such as size or color could be added.
- The forecast does not know about promotions, store count at launch or cannibalization of the items being replaced. Those are the next things a buyer would want adjusted.

## License

MIT
