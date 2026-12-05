<p align="center">
  <img src="assets/mosaic_header.png" alt="Mosaic" width="1000">
</p>

<p align="center">
  <em>Redistricting for Python</em>
</p>

<p align="center">
  <a href="https://matt-mohn.github.io/mosaic_python/"><strong>Website</strong></a> &middot;
  <a href="https://matt-mohn.github.io/mosaic_python/help.html">Docs</a> &middot;
  <a href="LICENSE">License</a>
</p>

---

```bash
pip install git+https://github.com/matt-mohn/mosaic_python
mosaic
```

Prefer a one-click launcher? See [Getting started](https://matt-mohn.github.io/mosaic_python/help.html#getting-started).

Python 3.10+ on Windows, macOS, or Linux. Sample North Carolina shapefiles included.


## Texas (this fork)

`data/tx/` holds the Texas data package (9,712 precinct units, 2012-2026 results). `tools/build_tx.py` turns it into a Mosaic shapefile:

```bash
uv sync
uv run python tools/build_tx.py
```

This writes `shapefiles/Texas_built.shp` (with its `.shx`, `.dbf`, `.prj` and `.cpg`) and `shapefiles/Texas_built.json`, which records the settings, the fit, the backtest and the statewide checks. These files are generated, not committed: rebuild them after a pull. A build is byte-identical to the last one with the same options, so Mosaic's cached graph stays valid. `uv run python tools/build_tx.py --help` lists the options: elections, target year, environments, damping, turnout, index races, and mean or median.

Columns:

| Column | What it is |
|---|---|
| `id` | CNTYVTD unit key (text) |
| `POP` | 2020 total population |
| `COUNTY`, `FIPS` | County name and FIPS code |
| `VAP`, `VAP_WHT`, `VAP_BLK`, `VAP_HSP`, `VAP_ASN` | Voting-age population, total and by race |
| `D_24PRES`/`R_24PRES`, `D_24SEN`, `D_26SEN`, `D_26GOV` | Real races, 2024 president, 2024 and 2026 Senate, 2026 governor (D and R pairs) |
| `D_DB26`/`R_DB26` | 2026 down-ballot index: D and R summed over the index races, divided by their number |
| `D_T28_46`/`R_T28_46`, `D_T28_50`/`R_T28_50` | Trend elections: projected to 2028 at a 46% and a 50% statewide Democratic share |
| `LEAN26` | 2026 down-ballot lean, in points at a 50/50 environment (display only) |
| `SLOPE` | Shrunk trend, in points per two-year cycle (display only) |

In Mosaic's setup dialog, pick `POP`, `id` and `COUNTY`, then up to five of the D/R pairs. The method and its backtest are in [docs/adr/0001-texas-builder-and-trend.md](docs/adr/0001-texas-builder-and-trend.md).

---

MIT &mdash; ReCom derived from the [MGGG Redistricting Lab](https://mggg.org/). A Python port of [Mosaic for R](https://github.com/matt-mohn/Mosaic).
