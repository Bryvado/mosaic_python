"""Build a Mosaic shapefile for Texas from the data/tx parquet package.

    uv run python tools/build_tx.py [options]

Writes shapefiles/Texas_built.{shp,shx,dbf,prj,cpg} and Texas_built.json
(settings, index races, fit statistics, the backtest, the chosen delta, input
checksums, the git commit and the statewide share of every emitted pair).

A pure function of data/tx/ and the options: no network, and two runs give
byte-identical .shp and .dbf, so Mosaic's graph cache stays valid. The trend
method is in tools/tx_trend.py; see docs/adr/0001-texas-builder-and-trend.md.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tx_trend as T  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "tx"
OUT = ROOT / "shapefiles" / "Texas_built"

BASE_YEAR = 2026
TREND_YEARS = (2018, 2020, 2022, 2024, 2026)
DEFAULT_ELECTIONS = ("2024:president", "2024:us_senate", "2026:us_senate",
                     "2026:governor", "2026:index")
# Statewide races below lieutenant governor. Excluded: president, us_senate,
# governor, lt_governor, attorney_general (Paxton 2018/2022), and railroad_1 in
# 2026 (Bo French ran behind the ticket).
DEFAULT_INDEX = ("comptroller", "land_commissioner", "ag_commissioner",
                 "railroad_1", "supreme_court_*", "cca_*", "-2026:railroad_1")
# Holdout A's sensitivity row: the race kinds 2024 has (courts, railroad).
COMMON_KINDS = ("railroad_1", "supreme_court_*", "cca_*")
NOT_PARTISAN = {"p_primary", "ev"}
DELTAS = (0.0, 0.25, 0.5, 0.75, 1.0)
# Holdouts: (name, fit years, target year).
HOLDOUTS = (("A", (2018, 2020, 2022), 2024), ("B", (2018, 2020), 2022))
DBF_DATE = bytes([126, 1, 1])        # 2026-01-01: fixed, so the .dbf is stable

RACE_ABBR = {
    "president": "PRES", "us_senate": "SEN", "governor": "GOV",
    "lt_governor": "LTG", "attorney_general": "AG", "comptroller": "COMP",
    "land_commissioner": "LAND", "ag_commissioner": "AGC", "railroad_1": "RR1",
    "us_house": "USH", "state_house": "STH", "state_senate": "STS",
}


class BuildError(RuntimeError):
    pass


# ── Inputs ───────────────────────────────────────────────────────────────────

def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_manifest(data: Path = DATA) -> dict:
    """md5 of every file the manifest lists; raises BuildError on a mismatch."""
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    sums = {}
    for name, entry in manifest["files"].items():
        got = md5(data / name)
        if got != entry["md5"]:
            raise BuildError(f"{name}: md5 {got} does not match the manifest's "
                             f"{entry['md5']}. The data package is not the one "
                             "the manifest describes; refusing to build.")
        sums[name] = got
    return sums


def load(data: Path = DATA):
    import geopandas as gpd
    precincts = gpd.read_parquet(data / "precincts.parquet")
    units = pd.read_parquet(data / "units.parquet")
    votes = pd.read_parquet(data / "votes.parquet")
    if not (precincts["id"].to_numpy() == units["id"].to_numpy()).all():
        raise BuildError("units.parquet and precincts.parquet ids differ in order")
    return precincts, units, votes


def race_table(votes: pd.DataFrame, ids) -> dict:
    """{(year, race): (D, R)} float arrays in unit order; absence is zero."""
    pos = pd.Index(ids).get_indexer(votes["id"])
    if (pos < 0).any():
        raise BuildError("votes.parquet has ids not in units.parquet")
    v = votes.assign(pos=pos)
    v = v[v["party"].isin(["d", "r"]) & ~v["race"].isin(NOT_PARTISAN)]
    out = {}
    n = len(ids)
    for (year, race), g in v.groupby(["year", "race"], sort=True):
        d = np.zeros(n)
        r = np.zeros(n)
        gd = g[g["party"] == "d"]
        gr = g[g["party"] == "r"]
        np.add.at(d, gd["pos"].to_numpy(), gd["votes"].to_numpy())
        np.add.at(r, gr["pos"].to_numpy(), gr["votes"].to_numpy())
        out[(int(year), str(race))] = (d, r)
    return out


def index_races(table: dict, patterns=DEFAULT_INDEX) -> dict:
    """{year: [race, ...]} chosen by ``patterns``: race names or globs,
    "YEAR:race" to limit one to a year, "-[YEAR:]race" to exclude."""
    keep, drop = [], []
    for p in patterns:
        (drop if p.startswith("-") else keep).append(p.lstrip("-"))

    def hit(year, race, pats):
        for p in pats:
            y, _, r = p.rpartition(":")
            if (not y or int(y) == year) and fnmatch.fnmatchcase(race, r):
                return True
        return False

    out: dict = {}
    for year, race in sorted(table):
        if hit(year, race, keep) and not hit(year, race, drop):
            out.setdefault(year, []).append(race)
    return out


# ── Trend ────────────────────────────────────────────────────────────────────

def fit(table, idx, years, county, combine):
    """Leans for ``years`` and the shrunk slopes, with x = 0 at the last year."""
    years = [y for y in years if idx.get(y)]
    leans, n, usable = T.lean_matrix(
        [(y, [table[(y, r)] for r in idx[y]]) for y in years], combine)
    x = (np.array(years, dtype=float) - years[-1]) / 2.0
    s = T.shrink(leans, n, usable, x, county)
    base, how = T.base_lean(leans, n, usable, x, s["b_star"], county)
    return {"years": years, "lean": leans, "n": n, "usable": usable, "x": x,
            "base": base, "how": how, **s}


def index_votes(table, idx, year):
    """Summed D and R over a year's index races divided by their count."""
    races = idx[year]
    d = sum(table[(year, r)][0] for r in races) / len(races)
    r_ = sum(table[(year, r)][1] for r in races) / len(races)
    return d, r_


def backtest(table, idx, county, combine, big_counties) -> list[dict]:
    """RMSE (points, turnout-weighted) of predicted vs observed unit share."""
    rows = []
    for name, fit_years, target in HOLDOUTS:
        variants = [("all", idx)]
        if name == "A":
            variants.append(("common kinds", index_races(table, COMMON_KINDS)))
        for label, ix in variants:
            f = fit(table, ix, fit_years, county, combine)
            d, r = index_votes(table, ix, target)
            t = d + r
            obs = (d + 0.5) / (t + 1.0)
            state = d.sum() / t.sum()
            ok = t >= T.MIN_VOTES
            cycles = (target - f["years"][-1]) / 2.0
            cases = [(delta, "shrunk", f["b_star"]) for delta in DELTAS]
            raw = np.where(np.isfinite(f["b"]), f["b"], f["prior"])
            cases.append((1.0, "unshrunk", raw))
            for delta, kind, slope in cases:
                lhat = T.project(f["base"], slope, delta, cycles)
                pred, _ = T.environment_shares(lhat, t, state)
                err = (pred - obs) * 100.0
                rows.append({
                    "holdout": name, "races": label, "fit_years": list(fit_years),
                    "target": target, "delta": delta, "slope": kind,
                    "rmse": _rmse(err, t, ok),
                    "rmse_top20": _rmse(err, t, ok & big_counties),
                })
    return rows


def _rmse(err, w, mask):
    w = np.where(mask, w, 0.0)
    return float(np.sqrt((w * err * err).sum() / w.sum()))


def choose_delta(rows) -> tuple[float, str]:
    score = {}
    for delta in DELTAS:
        a = [r["rmse"] for r in rows if r["delta"] == delta and r["slope"] == "shrunk"
             and r["races"] == "all"]
        score[delta] = float(np.mean(a))
    best = min(DELTAS, key=lambda d: (score[d], d))
    if score[best] >= score[0.0]:
        return 0.0, ("no damping beat delta = 0 (last cycle's lean) on the "
                     "mean of holdouts A and B; delta = 0 chosen")
    return best, (f"delta = {best} has the lowest mean RMSE over holdouts A "
                  f"and B ({score[best]:.3f} points vs {score[0.0]:.3f} at 0)")


# ── Columns ──────────────────────────────────────────────────────────────────

def race_code(race: str) -> str:
    if race in RACE_ABBR:
        return RACE_ABBR[race]
    if race.startswith("supreme_court_"):
        seat = race.rsplit("_", 1)[1]
        return "SC" + ("C" if seat == "chief" else seat)
    if race.startswith("cca_"):
        seat = race.rsplit("_", 1)[1]
        return "CCA" + ("P" if seat == "presiding" else seat)
    return race[:5].upper()


def election_columns(key: str):
    year, race = key.split(":")
    yy = f"{int(year) % 100:02d}"
    if race == "index":
        return f"D_DB{yy}", f"R_DB{yy}"
    code = race_code(race)
    return f"D_{yy}{code}", f"R_{yy}{code}"


def env_label(e: float) -> str:
    s = f"{e * 100:g}".replace(".", "")
    return s


def turnout(table, county_has_2026, mode: str):
    p24 = sum(table[(2024, "president")])
    s26 = sum(table[(2026, "us_senate")])
    if mode == "2024":
        return p24, "2024 president"
    if mode == "2026":
        return s26, "2026 us_senate"
    # A county with no 2026 results (Freestone) takes 2024 alone rather than
    # half of it.
    avg = np.where(county_has_2026, (p24 + s26) / 2.0, p24)
    return avg, "mean of 2024 president and 2026 us_senate two-party votes"


# ── Build ────────────────────────────────────────────────────────────────────

def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--elections", nargs="+", default=list(DEFAULT_ELECTIONS),
                   help='year:race keys, or year:index for the down-ballot index')
    p.add_argument("--target-year", type=int, default=2028)
    p.add_argument("--env", type=float, nargs="+", default=[0.46, 0.50])
    p.add_argument("--damping", default="auto")
    p.add_argument("--turnout", choices=("avg", "2024", "2026"), default="avg")
    p.add_argument("--index-races", nargs="+", default=list(DEFAULT_INDEX))
    p.add_argument("--combine", choices=("mean", "median"), default="mean")
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    if args.damping != "auto":
        d = float(args.damping)
        if not 0.0 <= d <= 1.0:
            p.error("--damping must be auto or a number in [0, 1]")
    for e in args.env:
        if not 0.0 < e < 1.0:
            p.error("--env shares must be between 0 and 1")
    return args


def build(args) -> dict:
    sums = verify_manifest(args.data)
    precincts, units, votes = load(args.data)
    ids = units["id"].to_numpy()
    county = units["fips"].to_numpy()
    table = race_table(votes, ids)
    idx = index_races(table, args.index_races)
    log = []
    for y in TREND_YEARS:
        if not idx.get(y):
            raise BuildError(f"no index races in {y} with {args.index_races}")

    # The fit for the projection.
    f = fit(table, idx, TREND_YEARS, county, args.combine)

    pops = units.groupby("fips")["pop"].sum().sort_values(ascending=False)
    big = np.isin(county, pops.index[:20].to_numpy())
    rows = backtest(table, idx, county, args.combine, big)
    if args.damping == "auto":
        delta, why = choose_delta(rows)
    else:
        delta, why = float(args.damping), "set with --damping"
    log.append(why)

    has26 = pd.Series(sum(table[(2026, "us_senate")]) > 0).groupby(county).transform("any")
    turn, turn_note = turnout(table, has26.to_numpy(), args.turnout)
    cycles = (args.target_year - BASE_YEAR) / 2.0
    lhat = T.project(f["base"], f["b_star"], delta, cycles)

    # Columns, kept fractional until the write.
    cols: dict = {}
    for key in args.elections:
        year, race = key.split(":")
        year = int(year)
        if race == "index":
            if year not in idx:
                raise BuildError(f"{key}: no index races that year")
            d, r = index_votes(table, idx, year)
        else:
            if (year, race) not in table:
                raise BuildError(f"{key}: no such year-race in votes.parquet")
            d, r = table[(year, race)]
        dn, rn = election_columns(key)
        cols[dn], cols[rn] = d, r
    trend = {}
    for e in args.env:
        p, c = T.environment_shares(lhat, turn, e)
        dn = f"D_T{args.target_year % 100:02d}_{env_label(e)}"
        rn = "R" + dn[1:]
        cols[dn], cols[rn] = p * turn, (1.0 - p) * turn
        exact = float((p * turn).sum() / turn.sum())
        trend[dn] = {"env": e, "intercept": c, "share_before_rounding": exact}

    out = precincts[["id", "geometry"]].copy()
    out["POP"] = T.largest_remainder(units["pop"].to_numpy())
    out["COUNTY"] = units["county"].to_numpy()
    out["FIPS"] = units["fips"].to_numpy()
    for name, src in (("VAP", "vap"), ("VAP_WHT", "vap_white"),
                      ("VAP_BLK", "vap_black"), ("VAP_HSP", "vap_hisp"),
                      ("VAP_ASN", "vap_asian")):
        out[name] = T.largest_remainder(units[src].to_numpy())
    for name, v in cols.items():
        out[name] = T.largest_remainder(v)
    # Display only: points at a 50/50 statewide environment.
    out["LEAN26"] = np.round(100.0 * (T.invlogit(f["base"]) - 0.5), 2)
    out["SLOPE"] = np.round(25.0 * f["b_star"], 2)
    for name in out.columns:
        if name != "geometry" and len(name) > 10:
            raise BuildError(f"column {name} is longer than 10 characters")

    write_shapefile(out, args.out)

    statewide = {}
    for name in cols:
        if name.startswith("D_"):
            dname, rname = name, "R" + name[1:]
            d_tot, r_tot = int(out[dname].sum()), int(out[rname].sum())
            statewide[dname[2:]] = {"D": d_tot, "R": r_tot,
                                    "share": 100.0 * d_tot / (d_tot + r_tot)}
    sidecar = {
        "settings": {**{k: (str(v) if isinstance(v, Path) else v)
                        for k, v in vars(args).items()},
                     "delta": delta, "base_year": BASE_YEAR,
                     "turnout": turn_note},
        "index_races": {str(y): r for y, r in idx.items()},
        "fit": fit_stats(f, county),
        "backtest": rows,
        "delta": delta,
        "delta_reason": why,
        "trend": trend,
        "statewide": statewide,
        "constants": {"min_votes": T.MIN_VOTES, "min_years": T.MIN_YEARS,
                      "min_county_units": T.MIN_COUNTY_UNITS,
                      "tau2_floor": T.TAU2_FLOOR, "se_floor": T.SE_FLOOR},
        "deviations": DEVIATIONS,
        "inputs_md5": sums,
        "git_commit": git_commit(),
        "log": log,
    }
    Path(str(args.out) + ".json").write_text(
        json.dumps(sidecar, indent=2, sort_keys=False, default=float) + "\n",
        encoding="utf-8")
    return sidecar


DEVIATIONS = [
    "Turnout 'avg': a county with no 2026 results (Freestone) uses 2024 "
    "president alone instead of half of it.",
    "Slope standard error: residual variance from the vote-weighted WLS with "
    "max(k - 2, 1) degrees of freedom, floored at SE_FLOOR logit per cycle.",
    "LEAN26 and SLOPE are shown in points at a 50/50 statewide environment: "
    "100 (invlogit(L) - 0.5) and 25 b* (the logistic slope at 50%).",
    "Backtest sensitivity row for holdout A uses the race kinds 2024 has "
    "(railroad_1, supreme_court_*, cca_*) in every year: no single seat is on "
    "the ballot in all of 2018-2024.",
    "The base lean of a unit with no usable base-year data and fewer than two "
    "usable years is its county's vote-weighted mean; with no county data, 0.",
]


def fit_stats(f, county) -> dict:
    b = f["b"]
    how = f["how"]
    return {
        "years": f["years"],
        "units_with_own_slope": int(np.isfinite(b).sum()),
        "units_on_prior": int((~np.isfinite(b)).sum()),
        "units_with_county_prior": int(f["own_prior"].sum()),
        "base_lean_source": {"observed": int((how == 0).sum()),
                             "unit_line": int((how == 1).sum()),
                             "county_mean": int((how == 2).sum()),
                             "zero": int((how == 3).sum())},
        "slope_points_per_cycle": {
            "raw_sd": float(np.nanstd(25 * b)),
            "shrunk_sd": float(np.std(25 * f["b_star"])),
        },
        "usable_unit_years": {str(y): int(u) for y, u in
                              zip(f["years"], f["usable"].sum(axis=0))},
    }


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                              capture_output=True, text=True, check=True
                              ).stdout.strip()
    except Exception:
        return None


def write_shapefile(gdf, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(str(out) + ".shp", driver="ESRI Shapefile", encoding="UTF-8",
                engine="pyogrio")
    # The .dbf header carries the date it was written; pin it so two builds
    # are byte-identical and Mosaic's cache fingerprint does not change.
    dbf = Path(str(out) + ".dbf")
    with open(dbf, "r+b") as fh:
        fh.seek(1)
        fh.write(DBF_DATE)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        side = build(args)
    except BuildError as exc:
        print(f"build_tx: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {args.out}.shp ({len(side['statewide'])} elections).")
    print(f"delta = {side['delta']}: {side['delta_reason']}")
    for name, s in side["statewide"].items():
        print(f"  {name:10s} D {s['D']:>10,d}  R {s['R']:>10,d}  {s['share']:.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
