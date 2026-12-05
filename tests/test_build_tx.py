"""Texas builder (tools/build_tx.py) and its trend (tools/tx_trend.py).

The acceptance criteria of docs/adr/0001-texas-builder-and-trend.md. The
full build runs once per module (about 5 s) into a temporary folder, and a
second time for the byte-identical check.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "tx"
sys.path.insert(0, str(ROOT / "tools"))

pytestmark = pytest.mark.skipif(not (DATA / "manifest.json").exists(),
                                reason="data/tx is not present")

import build_tx as B  # noqa: E402
import tx_trend as T  # noqa: E402

N_UNITS = 9712
TOTAL_POP = 29_145_505


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    import geopandas as gpd
    out = tmp_path_factory.mktemp("tx") / "Texas_built"
    side = B.build(B.parse_args(["--out", str(out)]))
    gdf = gpd.read_file(str(out) + ".shp")
    return out, side, gdf


@pytest.fixture(scope="module")
def inputs():
    precincts, units, votes = B.load()
    table = B.race_table(votes, units["id"].to_numpy())
    return precincts, units, votes, table


# ── The file ─────────────────────────────────────────────────────────────────

def test_rows_crs_geometry_and_ids(built, inputs):
    _out, _side, gdf = built
    precincts, units, _v, _t = inputs
    assert len(gdf) == N_UNITS
    assert gdf.crs.to_epsg() == 3083
    assert gdf.geometry.is_valid.all()
    assert gdf["id"].is_unique
    # Same ids, as strings, in precincts.parquet's row order.
    assert gdf["id"].tolist() == precincts["id"].tolist() == units["id"].tolist()
    assert sum(len(i) != 7 for i in gdf["id"]) == 223


def test_columns_fit_a_shapefile(built):
    _out, _side, gdf = built
    names = [c for c in gdf.columns if c != "geometry"]
    assert names[:9] == ["id", "POP", "COUNTY", "FIPS", "VAP", "VAP_WHT",
                         "VAP_BLK", "VAP_HSP", "VAP_ASN"]
    for want in ("D_24PRES", "R_24PRES", "D_24SEN", "D_26SEN", "D_26GOV",
                 "D_DB26", "R_DB26", "D_T28_46", "R_T28_46", "D_T28_50",
                 "LEAN26", "SLOPE"):
        assert want in names
    assert all(len(n) <= 10 for n in names)


def test_population_total(built):
    assert int(built[2]["POP"].sum()) == TOTAL_POP


def test_real_elections_keep_the_votes_tables_totals(built, inputs):
    _out, side, gdf = built
    *_rest, table = inputs
    for key in B.DEFAULT_ELECTIONS:
        year, race = key.split(":")
        if race == "index":
            continue
        dn, rn = B.election_columns(key)
        d, r = table[(int(year), race)]
        assert int(gdf[dn].sum()) == int(np.floor(d.sum() + 0.5)), key
        assert int(gdf[rn].sum()) == int(np.floor(r.sum() + 0.5)), key
    assert int(gdf["D_24PRES"].sum()) == 4_835_134
    assert int(gdf["R_24PRES"].sum()) == 6_393_403
    for col, share in (("26SEN", 56.21), ("26GOV", 53.71)):
        assert round(side["statewide"][col]["share"], 2) == share


def test_trend_elections_hit_their_environment(built):
    _out, side, gdf = built
    for name, t in side["trend"].items():
        assert abs(t["share_before_rounding"] - t["env"]) < 1e-6
        d, r = gdf[name].sum(), gdf["R" + name[1:]].sum()
        assert abs(100 * d / (d + r) - 100 * t["env"]) < 0.01


def test_units_without_votes_survive_with_zero(built, inputs):
    _out, _side, gdf = built
    *_r, votes, _t = inputs
    # No two-party votes in any partisan race: zero-population or water. The
    # handoff counts 252; the package has 248 with no votes at all and 253
    # with no D or R votes (the difference cast only third-party or primary
    # votes).
    partisan = votes[votes["party"].isin(["d", "r"]) & (votes["votes"] > 0)
                     & ~votes["race"].isin(B.NOT_PARTISAN)]
    silent = ~gdf["id"].isin(set(partisan["id"]))
    assert silent.sum() == 253
    assert (~gdf["id"].isin(set(votes["id"]))).sum() == 248
    vote_cols = [c for c in gdf.columns if c[:2] in ("D_", "R_")]
    assert (gdf.loc[silent, vote_cols] == 0).all().all()


def test_the_sidecar_records_the_build(built):
    _out, side, _gdf = built
    assert side["delta"] in B.DELTAS
    assert len(side["backtest"]) == 6 * 3      # A, A common kinds, B
    assert set(side["inputs_md5"]) == {
        "districts.parquet", "precincts.parquet", "units.parquet",
        "votes.parquet", "xwalk_tlc26_to_p24.parquet"}
    for year in ("2018", "2020", "2022", "2024", "2026"):
        assert len(side["index_races"][year]) >= 6
    assert "railroad_1" not in side["index_races"]["2026"]
    assert side["fit"]["units_with_own_slope"] > 9000


def test_the_build_is_byte_identical(built, tmp_path):
    out, _side, _gdf = built
    again = tmp_path / "Texas_built"
    B.build(B.parse_args(["--out", str(again)]))
    for ext in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
        assert Path(str(out) + ext).read_bytes() == Path(str(again) + ext).read_bytes(), ext


def test_mosaic_loads_it(built):
    from mosaic.io import load_shapefile
    from mosaic.io.inspect import inspect_shapefile
    out, _side, _gdf = built
    gdf = load_shapefile(str(out) + ".shp")
    assert len(gdf) == N_UNITS
    ins = inspect_shapefile(str(out) + ".shp")
    assert ins.load_error is None
    assert ins.geometry_null == ins.geometry_wrong_type == ins.geometry_zero_area == 0
    assert ins.hint_pop_col == "POP"
    assert ins.hint_id_col == "id"
    assert ins.hint_county_col == "COUNTY"


def test_a_manifest_mismatch_fails_the_build(tmp_path):
    data = tmp_path / "tx"
    shutil.copytree(DATA, data)
    manifest = json.loads((data / "manifest.json").read_text())
    manifest["files"]["units.parquet"]["md5"] = "0" * 32
    (data / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(B.BuildError, match="units.parquet"):
        B.verify_manifest(data)
    assert B.main(["--data", str(data), "--out", str(tmp_path / "x")]) == 1
    assert not (tmp_path / "x.shp").exists()


# ── The trend ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def trend_fit(inputs):
    _p, units, _v, table = inputs
    idx = B.index_races(table)
    return B.fit(table, idx, B.TREND_YEARS, units["fips"].to_numpy(), "mean")


def test_every_years_statewide_lean_is_zero(trend_fit):
    f = trend_fit
    w = np.where(f["usable"], f["n"], 0.0)
    for j in range(len(f["years"])):
        mean = (np.nan_to_num(f["lean"][:, j]) * w[:, j]).sum() / w[:, j].sum()
        assert abs(mean) < 1e-12


def test_shrinkage_stays_between_the_slope_and_its_prior(trend_fit):
    f = trend_fit
    own = np.isfinite(f["b"])
    bound = np.maximum(np.abs(np.where(own, f["b"], 0)), np.abs(f["prior"]))
    assert (np.abs(f["b_star"]) <= bound + 1e-12).all()
    few = f["k"] < T.MIN_YEARS
    assert few.any()
    assert np.array_equal(f["b_star"][few], f["prior"][few])


@pytest.mark.parametrize("combine", ["mean", "median"])
def test_year_lean_combines(combine):
    d = [np.array([60.0, 40.0, 0.0]), np.array([55.0, 45.0, 0.0])]
    r = [np.array([40.0, 60.0, 0.0]), np.array([45.0, 55.0, 0.0])]
    lean, n = T.year_lean(list(zip(d, r)), combine)
    assert lean[0] > 0 > lean[1]
    assert np.isnan(lean[2]) and n[2] == 0
    assert n[0] == 100


def test_environment_shift_is_exact():
    rng = np.random.default_rng(0)
    lhat = rng.normal(0, 1, 500)
    t = rng.integers(0, 2000, 500).astype(float)
    for e in (0.3, 0.46, 0.5, 0.71):
        p, _c = T.environment_shares(lhat, t, e)
        assert abs((p * t).sum() / t.sum() - e) < 1e-9


def test_largest_remainder_keeps_the_total():
    rng = np.random.default_rng(1)
    v = rng.random(1000) * 50
    out = T.largest_remainder(v)
    assert out.sum() == int(np.floor(v.sum() + 0.5))
    assert (np.abs(out - v) < 1).all()
    assert T.largest_remainder(np.array([0.5, 0.5, 0.0]), 1).tolist() == [1, 0, 0]


def test_index_patterns():
    table = {(2024, "railroad_1"): 0, (2026, "railroad_1"): 0,
             (2026, "cca_3"): 0, (2026, "governor"): 0}
    assert B.index_races(table) == {2024: ["railroad_1"], 2026: ["cca_3"]}
    assert B.index_races(table, ["2026:*", "-governor"]) == {
        2026: ["cca_3", "railroad_1"]}


def test_column_names():
    assert B.election_columns("2024:president") == ("D_24PRES", "R_24PRES")
    assert B.election_columns("2026:index") == ("D_DB26", "R_DB26")
    assert B.election_columns("2024:cca_presiding") == ("D_24CCAP", "R_24CCAP")
    assert B.election_columns("2020:supreme_court_chief") == ("D_20SCC", "R_20SCC")
    assert B.env_label(0.46) == "46" and B.env_label(0.465) == "465"


def test_units_frame_is_well_formed(inputs):
    _p, units, _v, _t = inputs
    assert isinstance(units, pd.DataFrame)
    assert units["pop"].sum() == TOTAL_POP
