"""Out-of-sample evaluation with an expanding window and periodic re-estimation.

Two prediction tasks are evaluated on the same origins for every model:

* ``nowcast``: price at t from information up to t-1 plus the oil / FX values known before
  the Tokyo close of t (and the anchor in force at t). This measures how well the fair-value
  model explains the price from oil and FX.
* ``forecast``: price at o+h from information up to o only; oil and FX are unknown and treated
  as random walks. Any gain over the random walk comes from the mean reversion of the deviation.

Parameters are re-estimated every ``refit_every`` periods using data up to that point only;
between re-estimations the Kalman filter runs forward with fixed parameters.
Baselines: random walk (``rw``) and, for the nowcast, the random walk plus an OLS regression of
log-price changes on log oil / FX changes (``rw+ols``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .config import LOG_PRICE
from .data.dataset import X_COLS
from .model import ModelSpec, filter_model, fit_model, model_arrays, observation_moments, propagate

log = logging.getLogger(__name__)

BASELINES = ("rw", "rw+ols")


@dataclass(frozen=True)
class BacktestConfig:
    min_train: int
    refit_every: int
    horizons: tuple[int, ...]


def refit_points(n: int, min_train: int, refit_every: int) -> list[int]:
    """Indices of the last training observation of each estimation window."""
    if min_train < 20:
        raise ValueError("min_train must be at least 20")
    if n - 1 <= min_train - 1:
        raise ValueError(f"観測数 {n} が学習期間 {min_train} に対して不足しています")
    return list(range(min_train - 1, n - 1, refit_every))


def _record(rows, model, kind, h, origin_idx, target_idx, dates, y_true, mean, var):
    rows.append(
        {
            "model": model,
            "kind": kind,
            "h": h,
            "origin": dates[origin_idx],
            "target": dates[target_idx],
            "y_true": y_true,
            "mean": mean,
            "var": var,
        }
    )


def backtest_model(table: pd.DataFrame, spec: ModelSpec, cfg: BacktestConfig, x_cols=X_COLS) -> pd.DataFrame:
    """Out-of-sample predictions of one state-space model."""
    n = len(table)
    dates = table.index
    log_price = table[LOG_PRICE].to_numpy(dtype=float)
    _, _, anchor, valid = model_arrays(table, spec.anchor, x_cols)
    points = refit_points(n, cfg.min_train, cfg.refit_every)
    rows: list[dict] = []
    prev_params = None
    for i, tk in enumerate(points):
        t_next = points[i + 1] if i + 1 < len(points) else n - 1
        fitted = fit_model(table.iloc[: tk + 1], spec, x_cols=x_cols, start_params=prev_params, n_starts=2)
        prev_params = fitted.params.to_numpy()
        ev = filter_model(
            table.iloc[: t_next + 1],
            spec,
            prev_params,
            x_cols=x_cols,
            x_center=fitted.x_center,
            x_cov=fitted.x_cov,
        )
        res = ev.result
        fc, fc_var = res.forecasts[0], res.forecasts_error_cov[0, 0]
        for t in range(tk + 1, t_next + 1):
            if valid[t]:
                _record(rows, spec.name, "nowcast", 1, t - 1, t, dates, log_price[t], fc[t], fc_var[t])

        T, Q = ev.matrices()
        k = ev.model.k_states
        kx = len(x_cols)
        for o in range(tk, t_next):
            if not valid[o]:
                continue
            m0, P0 = res.filtered_state[:, o], res.filtered_state_cov[:, :, o]
            z = np.zeros(k)
            z[0] = 1.0
            z[1 : 1 + kx] = ev.X[o] - ev.x_center
            if spec.ar:
                z[-1] = 1.0
            for h in cfg.horizons:
                if o + h >= n:
                    continue
                m, P = propagate(m0, P0, T, Q, h)
                z_cov = np.zeros((k, k))
                z_cov[1 : 1 + kx, 1 : 1 + kx] = h * ev.x_cov
                mean, var = observation_moments(m, P, z, z_cov, anchor[o], ev.obs_var)
                _record(rows, spec.name, "forecast", h, o, o + h, dates, log_price[o + h], mean, var)
    return pd.DataFrame(rows)


def backtest_baselines(table: pd.DataFrame, cfg: BacktestConfig, x_cols=X_COLS) -> pd.DataFrame:
    """Random walk and random walk + OLS on driver changes, re-estimated on the same schedule."""
    n = len(table)
    dates = table.index
    y = table[LOG_PRICE].to_numpy(dtype=float)
    X = table[list(x_cols)].to_numpy(dtype=float)
    points = refit_points(n, cfg.min_train, cfg.refit_every)
    rows: list[dict] = []
    for i, tk in enumerate(points):
        t_next = points[i + 1] if i + 1 < len(points) else n - 1
        dy = np.diff(y[: tk + 1])
        dX = np.diff(X[: tk + 1], axis=0)
        ok = np.isfinite(dy) & np.all(np.isfinite(dX), axis=1)
        dy, dX = dy[ok], dX[ok]
        var_rw = float(np.var(dy))
        coef, *_ = np.linalg.lstsq(dX, dy, rcond=None)
        resid = dy - dX @ coef
        var_ols = float(resid @ resid / max(len(dy) - dX.shape[1], 1))
        for t in range(tk + 1, t_next + 1):
            _record(rows, "rw", "nowcast", 1, t - 1, t, dates, y[t], y[t - 1], var_rw)
            _record(rows, "rw+ols", "nowcast", 1, t - 1, t, dates, y[t], y[t - 1] + (X[t] - X[t - 1]) @ coef, var_ols)
        for o in range(tk, t_next):
            for h in cfg.horizons:
                if o + h < n:
                    _record(rows, "rw", "forecast", h, o, o + h, dates, y[o + h], y[o], h * var_rw)
    return pd.DataFrame(rows)


def run_backtests(
    table: pd.DataFrame, specs: list[ModelSpec], cfg: BacktestConfig, x_cols=X_COLS
) -> pd.DataFrame:
    frames = [backtest_baselines(table, cfg, x_cols)]
    for spec in specs:
        log.info("バックテスト: %s", spec.name)
        frames.append(backtest_model(table, spec, cfg, x_cols))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------------------------
def common_sample(preds: pd.DataFrame) -> pd.DataFrame:
    """Keep the (h, origin, target) cases predicted by every model of a task, so scores are comparable."""
    kept = []
    for _, group in preds.groupby("kind"):
        n_models = group["model"].nunique()
        counts = group.groupby(["h", "origin", "target"])["model"].transform("nunique")
        kept.append(group[counts == n_models])
    return pd.concat(kept) if kept else preds.iloc[0:0]


def diebold_mariano(e_bench: np.ndarray, e_model: np.ndarray, h: int = 1) -> tuple[float, float]:
    """Diebold-Mariano test (squared error) with the Harvey-Leybourne-Newbold correction.

    Returns (statistic, two-sided p-value); a positive statistic means the model beats the benchmark.
    """
    d = np.asarray(e_bench, dtype=float) ** 2 - np.asarray(e_model, dtype=float) ** 2
    n = len(d)
    if n < 10:
        return float("nan"), float("nan")
    dc = d - d.mean()
    lrv = np.mean(dc**2)
    for lag in range(1, h):
        lrv += 2 * (1 - lag / h) * np.mean(dc[lag:] * dc[:-lag])
    if lrv <= 0:
        return float("nan"), float("nan")
    dm = d.mean() / np.sqrt(lrv / n)
    correction = np.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, 1e-12))
    stat = dm * correction
    return float(stat), float(2 * stats.t.sf(abs(stat), df=n - 1))


def score(preds: pd.DataFrame) -> pd.DataFrame:
    """Accuracy of each model on the common sample: RMSE / MAE in log points, mean log predictive
    density, 90% interval coverage, RMSE relative to the random walk and the DM test against it."""
    data = common_sample(preds.dropna(subset=["y_true", "mean", "var"]))
    data = data.assign(err=data["y_true"] - data["mean"], sd=np.sqrt(data["var"].clip(lower=1e-12)))
    records = []
    for (kind, h), group in data.groupby(["kind", "h"]):
        bench = group[group["model"] == "rw"].set_index(["origin", "target"])["err"]
        rmse_bench = float(np.sqrt(np.mean(bench**2))) if len(bench) else np.nan
        for model, g in group.groupby("model"):
            err, sd = g["err"].to_numpy(), g["sd"].to_numpy()
            lps = np.mean(stats.norm.logpdf(err, scale=sd))
            rmse = float(np.sqrt(np.mean(err**2)))
            dm_stat, dm_p = (np.nan, np.nan)
            if model != "rw" and len(bench):
                aligned = bench.reindex(g.set_index(["origin", "target"]).index).to_numpy()
                dm_stat, dm_p = diebold_mariano(aligned, err, int(h))
            records.append(
                {
                    "kind": kind,
                    "h": int(h),
                    "model": model,
                    "n": len(g),
                    "rmse": rmse,
                    "mae": float(np.mean(np.abs(err))),
                    "bias": float(np.mean(err)),
                    "lps": float(lps),
                    "cover90": float(np.mean(np.abs(err) <= 1.645 * sd)),
                    "rmse_vs_rw": rmse / rmse_bench if rmse_bench else np.nan,
                    "dm_stat": dm_stat,
                    "dm_pvalue": dm_p,
                }
            )
    return pd.DataFrame(records).sort_values(["kind", "h", "lps"], ascending=[False, True, False]).reset_index(drop=True)


SELECT_CRITERIA = ("nowcast_lps", "nowcast_rmse", "forecast_lps", "forecast_rmse")


def select_model(metrics: pd.DataFrame, by: str = "nowcast_lps", candidates=None) -> str:
    """Best state-space model by the chosen out-of-sample criterion (baselines are excluded).

    ``candidates`` restricts the choice, e.g. to models whose fair value is identified.
    """
    if by not in SELECT_CRITERIA:
        raise ValueError(f"select-by must be one of {SELECT_CRITERIA}")
    kind, measure = by.split("_")
    m = metrics[(metrics["kind"] == kind) & ~metrics["model"].isin(BASELINES)]
    if candidates:
        m = m[m["model"].isin(list(candidates))]
    if m.empty:
        raise ValueError("no state-space model has out-of-sample predictions")
    if measure == "lps":
        agg = m.groupby("model")["lps"].mean()
        return str(agg.idxmax())
    agg = m.groupby("model")["rmse_vs_rw"].mean()
    return str(agg.idxmin())
