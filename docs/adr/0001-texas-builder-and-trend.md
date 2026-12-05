# ADR-0001: Texas builder and down-ballot trend

Status: accepted. Date: 2026-12-05.

## Context

The Texas data package (`data/tx/`) is GeoParquet plus long vote tables keyed on `id` (CNTYVTD). Mosaic reads only shapefiles (`gpd.read_file` on a `.shp`). It keys its graph and Polsby-Popper caches on the SHA-256 of the `.shp` and `.dbf`. It takes up to five elections as (Democratic, Republican) column pairs, and it has no trend logic: partisan scoring uses the vote counts in those pairs plus the user's swing sigma.

## Decision

A build script, `tools/build_tx.py`, turns the parquet package into a standard Mosaic shapefile. We chose this over a native GeoParquet loader in Mosaic core or a trend computed inside the GUI. The script leaves Mosaic and its caches untouched and keeps upstream merges clean. Nothing under `src/mosaic/` changes.

The trend is down-ballot relative lean with county-shrunk slopes, damped by a backtest. It is emitted as synthetic election pairs at chosen statewide environments.

- **Index races.** These are statewide races below lieutenant governor: comptroller, land commissioner, agriculture commissioner, railroad commissioner, and every Supreme Court and Court of Criminal Appeals seat. Railroad commissioner is excluded in 2026. President, US Senate, governor, lieutenant governor and attorney general are excluded throughout, because of known candidate effects.
- **Race lean.** For each unit, year and race, the lean is `logit(s) - logit(S)`, with 0.5 added to D and R before computing `s`.
- **Year lean.** A vote-weighted mean of the race leans (or their median). Unit-years with fewer than 10 two-party votes per race are skipped. Each year is recentred to 0 statewide.
- **Slopes.** Each unit's slope comes from a weighted least-squares fit in cycles and needs 3 or more usable years. Slopes are shrunk toward a county prior: the county's pooled slope, with tau2 by DerSimonian-Laird. Counties with fewer than 5 eligible units use a statewide prior. Units with fewer than 3 years take the prior.
- **Projection and environment.** `Lhat = L2026 + delta * b* * (T - 2026) / 2`. The intercept is solved so the turnout-weighted statewide share equals each requested environment.
- **Choosing delta.** delta is set by the backtest below: the value with the lowest mean RMSE over holdouts A and B, or 0 if none beats 0.

## Backtest

Turnout-weighted RMSE of predicted vs observed unit two-party share of the down-ballot index, in points. Holdout A fits on 2018-2022 and predicts 2024. Holdout B fits on 2018-2020 and predicts 2022.

| delta | slope | A: all races | A: top 20 counties | A: common kinds | B: all races | B: top 20 counties | mean of A and B |
|---|---|---|---|---|---|---|---|
| 0 | shrunk | 3.316 | 3.451 | 3.345 | 3.164 | 3.087 | 3.240 |
| 0.25 | shrunk | 3.182 | 3.264 | 3.211 | 3.164 | 3.087 | 3.173 |
| 0.5 | shrunk | 3.109 | 3.136 | 3.137 | 3.164 | 3.087 | 3.136 |
| 0.75 | shrunk | 3.099 | 3.075 | 3.127 | 3.164 | 3.087 | 3.131 |
| 1 | shrunk | 3.154 | 3.086 | 3.184 | 3.164 | 3.087 | 3.159 |
| 1 | unshrunk | 3.383 | 3.274 | 3.419 | 3.164 | 3.087 | 3.274 |

Chosen delta: **0.75**. delta = 0.75 has the lowest mean RMSE over holdouts A and B (3.131 points vs 3.240 at 0).

Holdout B cannot tell the deltas apart. With two fitted years, no unit has the 3 years a slope needs, and no county has the 5 eligible units its own prior needs. Every unit therefore takes the statewide prior, which is about 0 after recentring, so every delta predicts the same thing. In practice the choice rests on holdout A. The method was not changed to give holdout B more weight.

## Consequences and limits

- **Short record.** There are only five down-ballot years, and the last is an unusually Democratic environment. Relative lean removes the statewide shift but not differential swing, which is the signal being projected.
- **Shared crosswalk.** The 2018-2026 down-ballot results reached these units through a crosswalk. Native results exist only for top-of-ticket races, which the index excludes, so all of the trend's inputs share one error profile.
- **Freestone County.** It has no 2026 results. Its units take the line or county fallback for their base lean (recorded in the sidecar), and their turnout is the 2024 president vote alone.
- **Generated output.** The shapefile is generated and not committed. Two builds are byte-identical, so Mosaic's caches stay valid.

## Revisit

- 2012-2016 down-ballot, if a source appears.
- A native loader, if shapefile loading becomes the bottleneck.
- Turnout-composition weighting, once the roster model is validated.
