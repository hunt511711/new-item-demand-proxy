# New item forecast results (synthetic data)

Backtest on the 90 items launched in FY26 weeks 1-26, using 5-fold cross-validation for the launch curve. Every method uses the same launch curve logic; only the demand baseline differs.

| method              | weekly_wape   | median_abs_error_26wk   | within_25pct   | bias   |
|:--------------------|:--------------|:------------------------|:---------------|:-------|
| Category average    | 56%           | 48%                     | 27%            | 8%     |
| Subcategory average | 44%           | 34%                     | 32%            | 7%     |
| Comps (top 5)       | 35%           | 24%                     | 52%            | 3%     |

- weekly_wape: total weekly miss over the first 26 weeks divided by total actual units.
- median_abs_error_26wk: median absolute error of the 26-week total, the number used to size the first buy.
- within_25pct: share of items whose 26-week total landed within 25% of actual.
- bias: median signed error of the 26-week total (positive means over-forecast).

## Upcoming FY27 items: 26-week forecast (top 10)

| item_id   | description                                         |   forecast_units |
|:----------|:----------------------------------------------------|-----------------:|
| N01194    | Standard energy-saver dimmable A19 Light Bulb       |            1,338 |
| N01206    | Value low-VOC eggshell one-coat Interior Paint      |            1,204 |
| N01201    | Standard daylight LED Light Bulb                    |            1,065 |
| N01203    | Standard weed-and-feed 5000sqft Fertilizer          |              866 |
| N01205    | Premium angled trim no-shed Paint Brush             |              804 |
| N01209    | Standard 60W energy-saver Light Bulb 4-pack         |              675 |
| N01219    | Standard poly pusher 24in Snow Shovel               |              671 |
| N01197    | Standard concrete-safe fast-acting calcium Ice Melt |              644 |
| N01192    | Value gallon eggshell Interior Paint                |              627 |
| N01210    | Standard no-shed synthetic 2in Paint Brush 3-pack   |              545 |
