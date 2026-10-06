"""Does the share price move toward the fair value on the next trading day?

The question is answered on daily data with a real-time fair value:

* The model chosen on the weekly data is estimated on the daily table with an expanding window,
  re-estimated every ``refit_every`` days (data up to that day only); between re-estimations the
  Kalman filter runs forward with fixed parameters. The deviation of day t is the log close of t
  minus the filtered fair value of t, both known at the Tokyo close of t (no look-ahead).
* The outcome is the change of the log close from t to the next trading day(s). The deviation can
  also shrink because the fair value moves (oil, USD/JPY), so the price change is used, not the
  change of the deviation.

Summaries: the share of days on which the price moved toward the fair value, by deviation size
(the strength levels are quintiles of |deviation|, separately below and above the fair value),
with Wilson intervals; a 2x2 table; the regression of the next-day change on the deviation with
Newey-West standard errors; the average cumulative change over 1..max_h days for large deviations;
and a rolling one-year share.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from .config import FREQ_DEFAULTS, LOG_PRICE
from .data.dataset import X_COLS, build_dataset, trim_to_anchors
from .model import ModelSpec, filter_model, fit_model

log = logging.getLogger(__name__)

N_LEVELS = 5  # strength levels per side (quintiles of |deviation|)
MAX_H = 20  # longest horizon of the cumulative path (trading days)
ROLL_WINDOW = 245  # about one year of trading days
ROLL_STEP = 5  # rolling share is reported every 5 trading days


def realtime_deviation(
    table: pd.DataFrame, spec: ModelSpec, min_train: int, refit_every: int, x_cols=X_COLS
) -> pd.DataFrame:
    """Out-of-sample fair value and deviation (log) of every day after the first estimation window."""
    n = len(table)
    if n < min_train + 20:
        raise ValueError(f"日次データ {n} 日が学習期間 {min_train} 日に対して不足しています")
    points = list(range(min_train - 1, n, refit_every))
    frames = []
    prev = None
    for i, tk in enumerate(points):
        stop = points[i + 1] if i + 1 < len(points) else n
        fitted = fit_model(table.iloc[: tk + 1], spec, x_cols=x_cols, start_params=prev, n_starts=2)
        prev = fitted.params.to_numpy()
        ev = filter_model(table.iloc[:stop], spec, prev, x_cols=x_cols, x_center=fitted.x_center, x_cov=fitted.x_cov)
        fv = ev.fair_value(smoothed=False).iloc[tk:stop]
        frames.append(fv[["log_fair_value", "deviation_log"]])
    out = pd.concat(frames)
    out[LOG_PRICE] = table[LOG_PRICE].reindex(out.index)
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval of a binomial proportion."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return float(centre - half), float(centre + half)


def _hac_slope(x: np.ndarray, y: np.ndarray, lags: int) -> dict:
    """OLS of y on x with Newey-West standard errors."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 30:
        return {"n": int(len(x)), "a": None, "b": None, "se": None, "t": None, "p": None}
    res = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": max(int(lags), 1)})
    return {
        "n": int(len(x)),
        "a": float(res.params[0]),
        "b": float(res.params[1]),
        "se": float(res.bse[1]),
        "t": float(res.tvalues[1]),
        "p": float(res.pvalues[1]),
    }


def level_edges(dev: np.ndarray, n_levels: int = N_LEVELS) -> np.ndarray:
    """Quantiles of |deviation| that split each side into ``n_levels`` strength levels."""
    a = np.abs(dev[np.isfinite(dev)])
    return np.quantile(a, np.linspace(0, 1, n_levels + 1)[1:-1])


def summarize(frame: pd.DataFrame, *, max_h: int = MAX_H, n_levels: int = N_LEVELS) -> dict:
    """Statistics of the next-day (and up to ``max_h`` days) price change given the deviation."""
    y = frame[LOG_PRICE].to_numpy(dtype=float)
    d = frame["deviation_log"].to_numpy(dtype=float)
    dates = frame.index
    n = len(y)
    fwd = {h: np.full(n, np.nan) for h in range(1, max_h + 1)}
    for h in fwd:
        fwd[h][: n - h] = y[h:] - y[: n - h]
    r1 = fwd[1]
    use = np.isfinite(d) & np.isfinite(r1)
    d1, r = d[use], r1[use]
    moved = r != 0
    toward = (r * d1) < 0  # down when above the fair value, up when below

    edges = level_edges(d1, n_levels)
    level = np.searchsorted(edges, np.abs(d1), side="right")  # 0 (smallest) .. n_levels-1
    bins = []
    for side, mask_side in (("below", d1 < 0), ("above", d1 > 0)):
        order = range(n_levels - 1, -1, -1) if side == "below" else range(n_levels)
        for lv in order:
            m = mask_side & (level == lv)
            mm = m & moved
            k, nn = int((toward & mm).sum()), int(mm.sum())
            lo, hi = wilson(k, nn)
            bins.append(
                {
                    "side": side,
                    "level": int(lv + 1),
                    "n": int(m.sum()),
                    "n_moved": nn,
                    "dev_lo": float(100 * (np.exp(d1[m].min()) - 1)) if m.any() else None,
                    "dev_hi": float(100 * (np.exp(d1[m].max()) - 1)) if m.any() else None,
                    "dev_mean": float(100 * (np.exp(d1[m].mean()) - 1)) if m.any() else None,
                    "toward": k / nn if nn else None,
                    "toward_lo": lo if nn else None,
                    "toward_hi": hi if nn else None,
                    "up": float((r[m] > 0).mean()) if m.any() else None,
                    "ret_mean": float(100 * r[m].mean()) if m.any() else None,
                }
            )

    below, above = d1 < 0, d1 > 0
    up, down = r > 0, r < 0
    table = {
        "below_up": int((below & up).sum()),
        "below_down": int((below & down).sum()),
        "below_flat": int((below & ~moved).sum()),
        "above_up": int((above & up).sum()),
        "above_down": int((above & down).sum()),
        "above_flat": int((above & ~moved).sum()),
    }
    counts = np.array([[table["below_up"], table["below_down"]], [table["above_up"], table["above_down"]]])
    chi_p = float(stats.chi2_contingency(counts, correction=False)[1]) if (counts.sum(axis=0) > 0).all() and (counts.sum(axis=1) > 0).all() else None
    k_all, n_all = int((toward & moved).sum()), int(moved.sum())

    # cumulative change over 1..max_h days for the largest deviations (top strength level of each side)
    paths = {"h": list(range(1, max_h + 1)), "below": [], "above": [], "all": [], "below_toward": [], "above_toward": []}
    ok_d = np.isfinite(d)
    strong_full = np.zeros(n, dtype=bool)
    strong_full[ok_d] = np.searchsorted(edges, np.abs(d[ok_d]), side="right") == n_levels - 1
    for h in paths["h"]:
        rh = fwd[h]
        okh = ok_d & np.isfinite(rh)
        for key, m in (("below", okh & strong_full & (d < 0)), ("above", okh & strong_full & (d > 0))):
            paths[key].append(float(100 * rh[m].mean()) if m.any() else None)
            mv = m & (rh != 0)
            paths[f"{key}_toward"].append(float(((rh[mv] * d[mv]) < 0).mean()) if mv.any() else None)
        paths["all"].append(float(100 * rh[okh].mean()) if okh.any() else None)

    slopes = []
    for h in (1, 5, max_h):
        res = _hac_slope(d, fwd[h], lags=max(h, 5))
        res["h"] = h
        slopes.append(res)

    # rolling one-year share of moves toward the fair value
    hit = np.where(use, np.where(r1 * d < 0, 1.0, np.where(r1 * d > 0, 0.0, np.nan)), np.nan)
    hit_s = pd.Series(hit, index=dates)
    roll_share = hit_s.rolling(ROLL_WINDOW, min_periods=int(0.8 * ROLL_WINDOW)).mean()
    roll_n = hit_s.notna().rolling(ROLL_WINDOW).sum()
    pick = np.arange(n - 1, -1, -ROLL_STEP)[::-1]
    roll = {
        "date": [str(dates[i].date()) for i in pick],
        "share": [None if not np.isfinite(roll_share.iloc[i]) else float(roll_share.iloc[i]) for i in pick],
        "n": [int(roll_n.iloc[i]) if np.isfinite(roll_n.iloc[i]) else 0 for i in pick],
    }

    return {
        "range": [str(dates[use][0].date()), str(dates[use][-1].date())],
        "n": int(use.sum()),
        "n_moved": n_all,
        "edges_pct": [float(100 * (np.exp(e) - 1)) for e in edges],
        "base_up": float(up.mean()),
        "base_down": float(down.mean()),
        "toward": k_all / n_all if n_all else None,
        "toward_ci": list(wilson(k_all, n_all)),
        "binom_p": float(stats.binomtest(k_all, n_all, 0.5).pvalue) if n_all else None,
        "bins": bins,
        "table": table,
        "chi2_p": chi_p,
        "slopes": slopes,
        "paths": paths,
        "rolling": roll,
        "points": {"dev": 100 * (np.exp(d1) - 1), "ret": 100 * (np.exp(r) - 1)},
        "last": {
            "date": str(dates[-1].date()),
            "dev_pct": float(100 * (np.exp(d[-1]) - 1)) if np.isfinite(d[-1]) else None,
            "level": int(np.searchsorted(edges, abs(d[-1]), side="right") + 1) if np.isfinite(d[-1]) else None,
        },
    }


def daily_table(raw, start=None, end=None, anchor: str = "none", first_day=None) -> pd.DataFrame:
    """Daily modelling table starting no earlier than ``first_day`` (the first day of the weekly table)."""
    has_fins = raw.fins is not None and len(raw.fins) > 0
    table = build_dataset(raw.prices, raw.oil, raw.usdjpy, raw.fins if has_fins else None, freq="D", start=start, end=end)
    table = trim_to_anchors(table, [anchor])
    if first_day is not None:
        table = table[table.index >= pd.Timestamp(first_day)]
    return table


def run_reversion(raw, spec: ModelSpec, *, start=None, end=None, first_day=None, min_train=None, refit_every=None) -> dict:
    """Daily real-time deviation of ``spec`` and the summaries of :func:`summarize`."""
    d = FREQ_DEFAULTS["D"]
    table = daily_table(raw, start=start, end=end, anchor=spec.anchor, first_day=first_day)
    if min_train is None:
        min_train = min(d.min_train, max(120, int(0.4 * len(table))))
    refit_every = int(refit_every or d.refit_every)
    log.info("日次の乖離修正の検証: %s, %d 日 (学習 %d 日, %d 日ごとに再推定)", spec.name, len(table), min_train, refit_every)
    frame = realtime_deviation(table, spec, int(min_train), refit_every)
    out = summarize(frame)
    out.update({"model": spec.name, "min_train": int(min_train), "refit_every": refit_every, "daily_range": [str(table.index[0].date()), str(table.index[-1].date())]})
    return out
