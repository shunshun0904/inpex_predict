"""Data of the dashboard page: one compact JSON document (``dashboard_data.json``).

The page ``dashboard/index.html`` reads this document from its database and draws the charts
and the scenario calculator from it. The calculator repeats :func:`model.predictive_table` for
the oil / USD/JPY levels the viewer enters, so the document carries the last state and the
matrices of the selected model and of the long-run model.

The document contains the share price series (J-Quants data): keep it private.
"""

from __future__ import annotations

import json
import logging
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import FREQ_DEFAULTS
from .model import FittedModel, half_life_interval
from .pipeline import RunResult
from .report import OIL_NAMES, _longrun_model, _period_offset, model_label, valuation_by_year

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
FILE_NAME = "dashboard_data.json"
# a database document holds at most 256 KiB
MAX_BYTES = 256 * 1024


def _num(value, digits: int | None = None):
    """Float (rounded to ``digits``), or None for missing values (JSON has no NaN)."""
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return value if digits is None else round(value, digits)


def _nums(values, digits: int | None = None) -> list:
    return [_num(v, digits) for v in np.asarray(values, dtype=float)]


def _run_info() -> dict | None:
    """The GitHub Actions run that produced the data (None outside Actions)."""
    run_id = os.environ.get("GITHUB_RUN_ID")
    if not run_id:
        return None
    return {
        "id": run_id,
        "number": int(os.environ.get("GITHUB_RUN_NUMBER") or 0),
        "event": os.environ.get("GITHUB_EVENT_NAME", ""),
        "sha": os.environ.get("GITHUB_SHA", "")[:7],
    }


def scenario_block(fitted: FittedModel) -> dict:
    """Last filtered state and matrices (row-major) for :func:`model.predictive_table` in the page."""
    m0, P0 = fitted.last_state()
    T, Q = fitted.matrices()
    return {
        "k": int(len(m0)),
        "m": _nums(m0),
        "P": _nums(np.ravel(P0)),
        "T": _nums(np.ravel(T)),
        "Q": _nums(np.ravel(Q)),
        "xc": _nums(fitted.x_center),
        "xcov": _nums(np.ravel(fitted.x_cov)),
        "a": _num(fitted.anchor[-1]),
        "obs_var": _num(fitted.obs_var),
        "ar": bool(fitted.spec.ar),
        "x_last": _nums(fitted.X[-1]),
    }


def model_block(name: str, fitted: FittedModel) -> dict:
    last = fitted.states(smoothed=False).iloc[-1]
    block = {
        "label": model_label(name),
        "anchor": fitted.spec.anchor,
        "tvp": bool(fitted.spec.tvp),
        "level": fitted.spec.level,
        "ar": bool(fitted.spec.ar),
        "identified": bool(fitted.fair_value_identified),
        "has_deviation": bool(fitted.has_deviation),
        "phi": _num(fitted.phi, 4) if fitted.has_deviation else None,
        "half_life": _num(fitted.half_life, 2) if fitted.has_deviation else None,
        "deviation_sd": _num(fitted.deviation_sd, 5),
        "loglik": _num(fitted.llf, 2),
        "aic": _num(fitted.aic, 2),
        "beta_oil": _num(last["beta_oil"], 4),
        "beta_fx": _num(last["beta_usdjpy"], 4),
        "converged": bool(fitted.converged),
    }
    if fitted.fair_value_identified:
        fv = fitted.fair_value(smoothed=False).iloc[-1]
        block["latest"] = {
            "fv": _num(fv["fair_value"], 1),
            "lo": _num(fv["fair_value_lo90"], 1),
            "hi": _num(fv["fair_value_hi90"], 1),
            "dev_pct": _num(fv["deviation_pct"], 2),
        }
    return block


def forecast_block(fitted: FittedModel, freq: str, max_h: int) -> dict:
    fan = fitted.forecast(list(range(0, max_h + 1)))
    last = fitted.table.index[-1]
    return {
        "h": [int(h) for h in fan["h"]],
        "date": [str((last + _period_offset(freq, int(h))).date()) for h in fan["h"]],
        "fv": _nums(fan["fair_value"], 1),
        "med": _nums(fan["expected"], 1),
        "lo50": _nums(fan["expected_lo50"], 1),
        "hi50": _nums(fan["expected_hi50"], 1),
        "lo90": _nums(fan["expected_lo90"], 1),
        "hi90": _nums(fan["expected_hi90"], 1),
    }


def series_block(result: RunResult, longrun: str | None) -> dict:
    best = result.best
    table = result.table
    fv = best.fair_value(smoothed=False)
    smoothed = best.states(smoothed=True)
    realtime = best.states(smoothed=False)
    series = {
        "date": [str(d.date()) for d in table.index],
        "price": _nums(fv["price"], 1),
        "oil": _nums(np.exp(best.X[:, 0]), 2),
        "usdjpy": _nums(np.exp(best.X[:, 1]), 3),
        "fv": _nums(fv["fair_value"], 1),
        "fv_lo": _nums(fv["fair_value_lo90"], 1),
        "fv_hi": _nums(fv["fair_value_hi90"], 1),
        "b_oil": _nums(smoothed["beta_oil"], 4),
        "b_oil_sd": _nums(smoothed["beta_oil_sd"], 4),
        "b_fx": _nums(smoothed["beta_usdjpy"], 4),
        "b_fx_sd": _nums(smoothed["beta_usdjpy_sd"], 4),
        "b_oil_rt": _nums(realtime["beta_oil"], 4),
        "b_fx_rt": _nums(realtime["beta_usdjpy"], 4),
    }
    for key, col in (("bps", "bps"), ("eps", "fwd_eps")):
        if col in table:
            series[key] = _nums(table[col], 2)
    if longrun:
        lr = result.fitted[longrun].fair_value(smoothed=False)
        series["lr_fv"] = _nums(lr["fair_value"], 1)
        series["lr_lo"] = _nums(lr["fair_value_lo90"], 1)
        series["lr_hi"] = _nums(lr["fair_value_hi90"], 1)
    return series


def reversion_block(rev: dict) -> dict | None:
    """Daily check of the move toward the fair value (:mod:`reversion`), rounded for the page."""
    if not rev:
        return None
    pts = rev["points"]
    return {
        "model": rev["model"],
        "range": rev["range"],
        "n": rev["n"],
        "n_moved": rev["n_moved"],
        "min_train": rev["min_train"],
        "refit_every": rev["refit_every"],
        "edges_pct": _nums(rev["edges_pct"], 2),
        "base_up": _num(rev["base_up"], 4),
        "base_down": _num(rev["base_down"], 4),
        "toward": _num(rev["toward"], 4),
        "toward_ci": _nums(rev["toward_ci"], 4),
        "binom_p": _num(rev["binom_p"], 4),
        "chi2_p": _num(rev["chi2_p"], 4),
        "table": dict(rev["table"]),
        "bins": [
            {
                "side": b["side"],
                "level": b["level"],
                "n": b["n"],
                "n_moved": b["n_moved"],
                "dev_lo": _num(b["dev_lo"], 2),
                "dev_hi": _num(b["dev_hi"], 2),
                "dev_mean": _num(b["dev_mean"], 2),
                "toward": _num(b["toward"], 4),
                "toward_lo": _num(b["toward_lo"], 4),
                "toward_hi": _num(b["toward_hi"], 4),
                "up": _num(b["up"], 4),
                "ret_mean": _num(b["ret_mean"], 3),
            }
            for b in rev["bins"]
        ],
        "slopes": [
            {k: (v if k in ("n", "h") else _num(v, 6)) for k, v in row.items()} for row in rev["slopes"]
        ],
        "paths": {
            k: ([int(h) for h in v] if k == "h" else (_nums(v, 4 if k.endswith("toward") else 3)))
            for k, v in rev["paths"].items()
        },
        "rolling": {
            "date": list(rev["rolling"]["date"]),
            "share": _nums(rev["rolling"]["share"], 4),
            "n": [int(v) for v in rev["rolling"]["n"]],
        },
        "points": {"dev": _nums(pts["dev"], 2), "ret": _nums(pts["ret"], 2)},
        "last": {
            "date": rev["last"]["date"],
            "dev_pct": _num(rev["last"]["dev_pct"], 2),
            "level": rev["last"]["level"],
        },
    }


def dashboard_data(result: RunResult) -> dict:
    """The dashboard document (JSON serialisable, no NaN)."""
    best = result.best
    freq = result.freq
    fd = FREQ_DEFAULTS[freq]
    oil_key = result.meta.get("oil", "brent")
    longrun = _longrun_model(result)
    shown = [result.selected] + ([longrun] if longrun else [])

    models = {name: model_block(name, f) for name, f in result.fitted.items()}
    for name in shown:
        models[name]["scenario"] = scenario_block(result.fitted[name])
    if best.has_deviation and len(result.phi_profile):
        low, high, low_open, high_open = half_life_interval(result.phi_profile)
        models[result.selected]["half_life_ci"] = {
            "low": _num(low, 2),
            "high": _num(high, 2),
            "low_open": bool(low_open),
            "high_open": bool(high_open),
        }

    max_h = max(result.cfg.horizons)
    metrics = [
        {
            "kind": r.kind,
            "h": int(r.h),
            "model": r.model,
            "n": int(r.n),
            "rmse": _num(r.rmse, 5),
            "rmse_vs_rw": _num(r.rmse_vs_rw, 4),
            "lps": _num(r.lps, 4),
            "cover90": _num(r.cover90, 4),
            "dm_p": _num(r.dm_pvalue, 4),
        }
        for r in result.metrics.itertuples()
    ]
    valuation = [
        {
            "year": int(r.year),
            "n": int(r.periods),
            "pbr_med": _num(r.pbr_median, 3),
            "pbr_min": _num(r.pbr_min, 3),
            "pbr_max": _num(r.pbr_max, 3),
            "per_med": _num(r.per_median, 2),
            "per_min": _num(r.per_min, 2),
            "per_max": _num(r.per_max, 2),
            "per_missing": int(r.per_missing),
        }
        for r in valuation_by_year(result.table).itertuples()
    ]
    market = {
        k: (_num(v, 4) if isinstance(v, (int, float)) else v) for k, v in (result.meta.get("market_last") or {}).items()
    }
    return {
        "schema": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run": _run_info(),
        "synthetic": bool(result.meta.get("synthetic")),
        "code": str(result.meta.get("code", "1605")),
        "freq": freq,
        "unit": fd.unit_ja,
        "freq_label": fd.label_ja,
        "oil_key": oil_key,
        "oil_name": OIL_NAMES.get(oil_key, oil_key),
        "sources": dict(result.meta.get("sources") or {}),
        "market_last": market,
        "range": [str(result.table.index[0].date()), str(result.table.index[-1].date())],
        "n": int(len(result.table)),
        "selected": result.selected,
        "select_by": result.select_by,
        "longrun": longrun,
        "excluded": list(result.excluded),
        "horizons": [int(h) for h in result.cfg.horizons],
        "backtest": {"min_train": int(result.cfg.min_train), "refit_every": int(result.cfg.refit_every)},
        "models": models,
        "series": series_block(result, longrun),
        "forecast": {name: forecast_block(result.fitted[name], freq, max_h) for name in shown},
        "metrics": metrics,
        "valuation": valuation,
        "reversion": reversion_block(result.reversion),
    }


def write_dashboard_data(result: RunResult, out_dir: str | Path) -> Path:
    path = Path(out_dir) / FILE_NAME
    text = json.dumps(dashboard_data(result), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    size = len(text.encode("utf-8"))
    if size > MAX_BYTES:
        log.warning("%s は %d バイトで、ダッシュボードの上限 (%d) を超えています", FILE_NAME, size, MAX_BYTES)
    path.write_text(text, encoding="utf-8")
    return path
