# Texas data package

9,712 theoelections `precincts_2024` units, EPSG:3083. Join every table on `id` (CNTYVTD, character).

- `precincts.parquet`: GeoParquet geometry (`id`, `row`), coordinates rounded to 1 cm
- `units.parquet`: county, total population, VAP by race (white, Black, Hispanic, Asian)
- `votes.parquet`: long results, `id, year, race, party, votes, source`; 2012-2026, statewide top-of-ticket, down-ballot 2018-2026, legislative
- `districts.parquet`: state House, state Senate and US House district per unit, 2012-2024
- `xwalk_tlc26_to_p24.parquet`: 2020-block housing-unit weights from TLC 2026 precincts to these units
- `manifest.json`: sources, sizes, md5 checksums

`source` in votes: `theo_p24` native; `tlc26_xwalk_hu` and `theo26_xwalk_hu` moved from TLC 2026 precincts by the crosswalk. Freestone County is missing from 2026.
