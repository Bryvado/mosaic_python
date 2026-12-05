"""Down-ballot trend for Texas units: pure functions, no I/O.

The method (ADR-0001):

1. Race lean   L[u,y,r] = logit(s[u,y,r]) - logit(S[y,r]), with 0.5 added to
   D and R before the unit share s, and S the statewide two-party share.
2. Year lean   L[u,y]: vote-weighted mean of the race leans over the year's
   index races ("mean"), or their per-unit median ("median"). Weight
   n[u,y] = mean two-party votes per index race; unit-years with n < 10 are
   not used.
3. Each year is recentred so its n-weighted statewide lean is exactly 0.
4. Slope b[u]: weighted least squares of L on (year - base) / 2 (cycles),
   weights n. Needs at least 3 usable years.
5. Shrinkage: prior = the county's pooled slope, tau2 by DerSimonian-Laird
   over the county's unit slopes (a statewide prior for counties with fewer
   than 5 eligible units); b* = (tau2 b + se2 prior) / (tau2 + se2).
6. Base lean: the observed base-year lean, else the unit's line at the base
   year (shrunk slope through its weighted mean), else its county's mean.
7. Projection  Lhat = L_base + delta b* (T - base) / 2.
8. Environment: the intercept c with turnout-weighted mean of
   invlogit(Lhat + c) equal to E; p = invlogit(Lhat + c).

Leans and slopes are in logit units; slopes per cycle (two years).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

MIN_VOTES = 10.0            # n[u,y] below this: the unit-year is not used
MIN_YEARS = 3               # usable years a unit needs for its own slope
MIN_COUNTY_UNITS = 5        # eligible units a county needs for its own prior
TAU2_FLOOR = 1e-4           # logit^2 per cycle^2: the smallest prior variance
SE_FLOOR = 0.02             # logit per cycle: the smallest slope standard error


def logit(p):
    p = np.asarray(p, dtype=np.float64)
    return np.log(p) - np.log1p(-p)


def invlogit(x):
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * (1.0 + np.tanh(0.5 * x))


# ── Leans ────────────────────────────────────────────────────────────────────

def race_lean(d, r):
    """L[u] for one race: unit logit share (0.5 added to D and R) minus the
    statewide logit share."""
    d = np.asarray(d, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    s = (d + 0.5) / (d + r + 1.0)
    big_s = d.sum() / (d.sum() + r.sum())
    return logit(s) - logit(big_s)


def year_lean(races, combine: str = "mean"):
    """(L, n) for one year from its index races, a list of (D, R) arrays.

    L is the vote-weighted mean of the race leans, or with ``combine=
    "median"`` their per-unit median over the races the unit voted in; n is
    the mean two-party votes per race. L is NaN where the unit cast no
    two-party votes in any race."""
    if not races:
        raise ValueError("a year needs at least one index race")
    leans = np.array([race_lean(d, r) for d, r in races])        # (R, U)
    votes = np.array([np.asarray(d, float) + np.asarray(r, float)
                      for d, r in races])
    n = votes.mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        if combine == "mean":
            lean = (leans * votes).sum(axis=0) / votes.sum(axis=0)
        elif combine == "median":
            masked = np.where(votes > 0, leans, np.nan)
            lean = np.full(leans.shape[1], np.nan)
            some = (votes > 0).any(axis=0)
            lean[some] = np.nanmedian(masked[:, some], axis=0)
        else:
            raise ValueError(f"unknown combine {combine!r}")
    return lean, n


def recentre(lean, n, usable):
    """Shift a year's leans so their n-weighted mean over usable units is 0."""
    w = np.where(usable, n, 0.0)
    shift = (np.nan_to_num(lean) * w).sum() / w.sum()
    return lean - shift, shift


def lean_matrix(years_races, combine="mean"):
    """(L, n, usable) as (units, years) arrays from [(year, [(D, R), ...])].
    Each year is recentred to 0 over its usable units."""
    cols_l, cols_n, cols_u = [], [], []
    for _year, races in years_races:
        lean, n = year_lean(races, combine)
        usable = (n >= MIN_VOTES) & np.isfinite(lean)
        lean, _ = recentre(lean, n, usable)
        cols_l.append(np.where(usable, lean, np.nan))
        cols_n.append(n)
        cols_u.append(usable)
    return np.column_stack(cols_l), np.column_stack(cols_n), np.column_stack(cols_u)


# ── Slopes ───────────────────────────────────────────────────────────────────

def wls_slopes(lean, n, usable, x):
    """Per-unit WLS of lean on x with weights n.

    Returns (b, se, k): slope, its standard error (floored at SE_FLOOR) and
    the number of usable years. b and se are NaN below MIN_YEARS."""
    w = np.where(usable, n, 0.0)
    y = np.where(usable, lean, 0.0)
    x = np.broadcast_to(np.asarray(x, dtype=np.float64), lean.shape)
    k = usable.sum(axis=1)
    sw = w.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        xbar = (w * x).sum(axis=1) / sw
        ybar = (w * y).sum(axis=1) / sw
        dx = x - xbar[:, None]
        sxx = (w * dx * dx).sum(axis=1)
        b = (w * dx * (y - ybar[:, None])).sum(axis=1) / sxx
        resid = np.where(usable, y - ybar[:, None] - b[:, None] * dx, 0.0)
        # Weights are vote counts, so they set relative precision only: the
        # residual variance is scaled by the mean weight.
        sigma2 = (w * resid * resid).sum(axis=1) / np.maximum(k - 2, 1)
        se = np.sqrt(sigma2 / sxx)
    ok = (k >= MIN_YEARS) & (sxx > 0)
    b = np.where(ok, b, np.nan)
    se = np.where(ok, np.maximum(se, SE_FLOOR), np.nan)
    return b, se, k


def pooled_slope(lean, n, usable, x):
    """One WLS slope over every usable unit-year given (a county, or all)."""
    w = np.where(usable, n, 0.0).ravel()
    if w.sum() <= 0:
        return 0.0
    x = np.broadcast_to(np.asarray(x, float), lean.shape).ravel()
    y = np.where(usable, lean, 0.0).ravel()
    xbar = (w * x).sum() / w.sum()
    ybar = (w * y).sum() / w.sum()
    sxx = (w * (x - xbar) ** 2).sum()
    if sxx <= 0:
        return 0.0
    return float((w * (x - xbar) * (y - ybar)).sum() / sxx)


def dersimonian_laird(b, se):
    """Between-unit variance tau2 of slopes b with standard errors se,
    floored at TAU2_FLOOR."""
    b = np.asarray(b, float)
    v = np.asarray(se, float) ** 2
    if len(b) < 2:
        return TAU2_FLOOR
    w = 1.0 / v
    bbar = (w * b).sum() / w.sum()
    q = (w * (b - bbar) ** 2).sum()
    c = w.sum() - (w * w).sum() / w.sum()
    if c <= 0:
        return TAU2_FLOOR
    return max(TAU2_FLOOR, float((q - (len(b) - 1)) / c))


def shrink(lean, n, usable, x, county):
    """Empirical-Bayes slopes.

    Returns a dict of per-unit arrays: b (raw, NaN below MIN_YEARS), se,
    k, prior, tau2, b_star, and per-unit flags: own_prior (county prior, not
    the statewide one). Units without their own slope take the prior."""
    county = np.asarray(county)
    b, se, k = wls_slopes(lean, n, usable, x)
    eligible = np.isfinite(b)
    state_prior = pooled_slope(lean, n, usable, x)
    state_tau2 = dersimonian_laird(b[eligible], se[eligible])
    prior = np.full(len(b), state_prior)
    tau2 = np.full(len(b), state_tau2)
    own = np.zeros(len(b), dtype=bool)
    for c in np.unique(county):
        mine = county == c
        e = mine & eligible
        if e.sum() >= MIN_COUNTY_UNITS:
            prior[mine] = pooled_slope(lean[mine], n[mine], usable[mine],
                                       np.broadcast_to(x, lean.shape)[mine])
            tau2[mine] = dersimonian_laird(b[e], se[e])
            own[mine] = True
    with np.errstate(invalid="ignore"):
        post = (tau2 * b + se ** 2 * prior) / (tau2 + se ** 2)
    b_star = np.where(eligible, post, prior)
    return {"b": b, "se": se, "k": k, "prior": prior, "tau2": tau2,
            "b_star": b_star, "own_prior": own}


# ── Base lean, projection, environment ───────────────────────────────────────

def base_lean(lean, n, usable, x, b_star, county):
    """(L_base, how) at the last column (x = 0 there by construction).

    how: 0 observed, 1 the unit's line (shrunk slope through its weighted
    mean, needs 2 usable years), 2 its county's n-weighted mean, 3 zero (no
    county data either)."""
    x = np.broadcast_to(np.asarray(x, float), lean.shape)
    last = usable[:, -1]
    out = np.where(last, lean[:, -1], np.nan)
    how = np.where(last, 0, -1)
    w = np.where(usable, n, 0.0)
    k = usable.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ybar = (w * np.where(usable, lean, 0)).sum(axis=1) / w.sum(axis=1)
        xbar = (w * x).sum(axis=1) / w.sum(axis=1)
    line = ybar + b_star * (x[:, -1] - xbar)
    use_line = ~last & (k >= 2)
    out[use_line] = line[use_line]
    how[use_line] = 1
    county = np.asarray(county)
    known = how >= 0
    wlast = np.where(known, np.maximum(n[:, -1], 1.0), 0.0)
    for c in np.unique(county[~known]):
        mine = county == c
        src = mine & known
        todo = mine & ~known
        if wlast[src].sum() > 0:
            out[todo] = (out[src] * wlast[src]).sum() / wlast[src].sum()
            how[todo] = 2
        else:
            out[todo] = 0.0
            how[todo] = 3
    return out, how


def project(l_base, b_star, delta: float, cycles: float):
    return l_base + float(delta) * b_star * float(cycles)


def environment_shift(lhat, turnout, target: float) -> float:
    """c with sum(t * invlogit(lhat + c)) / sum(t) == target."""
    t = np.asarray(turnout, float)
    tot = t.sum()

    def gap(c):
        return float((t * invlogit(lhat + c)).sum() / tot) - target

    return brentq(gap, -30.0, 30.0, xtol=1e-14, rtol=1e-15, maxiter=500)


def environment_shares(lhat, turnout, target: float):
    c = environment_shift(lhat, turnout, target)
    return invlogit(lhat + c), c


# ── Integers ─────────────────────────────────────────────────────────────────

def largest_remainder(values, total=None) -> np.ndarray:
    """Round non-negative values to integers summing to ``total`` (default
    the rounded sum), giving the leftover units to the largest fractional
    parts; ties go to the earlier row, so the result is deterministic."""
    v = np.asarray(values, dtype=np.float64)
    if total is None:
        total = int(np.floor(v.sum() + 0.5))
    base = np.floor(v)
    left = int(total - base.sum())
    out = base.astype(np.int64)
    if left > 0:
        frac = v - base
        order = np.lexsort((np.arange(len(v)), -frac))
        out[order[:left]] += 1
    elif left < 0:
        frac = v - base
        cand = np.flatnonzero(out > 0)
        order = cand[np.lexsort((cand, frac[cand]))]
        out[order[:-left]] -= 1
    return out
