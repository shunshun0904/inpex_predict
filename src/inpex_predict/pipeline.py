"""End-to-end run: dataset -> out-of-sample comparison -> full-sample fit of every model."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .backtest import BacktestConfig, run_backtests, score, select_model
from .config import FREQ_DEFAULTS
from .data.dataset import build_dataset, trim_to_anchors
from .data.fundamentals import disclosure_table
from .data.store import RawData
from .model import FittedModel, ModelSpec, fit_model, profile_phi
from .reversion import run_reversion

log = logging.getLogger(__name__)


@dataclass
class RunResult:
    table: pd.DataFrame
    freq: str
    specs: list[ModelSpec]
    cfg: BacktestConfig
    preds: pd.DataFrame
    metrics: pd.DataFrame
    selected: str
    select_by: str
    fitted: dict[str, FittedModel]
    phi_profile: pd.DataFrame = field(default_factory=pd.DataFrame)
    excluded: list[str] = field(default_factory=list)
    fundamentals: pd.DataFrame = field(default_factory=pd.DataFrame)
    meta: dict = field(default_factory=dict)
    reversion: dict = field(default_factory=dict)  # daily check of the move toward the fair value

    @property
    def best(self) -> FittedModel:
        return self.fitted[self.selected]


def build_specs(
    anchors, beta: str = "both", level: str = "both", ar: bool = True, noise: bool = False
) -> list[ModelSpec]:
    tvp_options = {"both": (True, False), "tvp": (True,), "static": (False,)}[beta]
    level_options = {"both": ("rw", "const"), "rw": ("rw",), "const": ("const",)}[level]
    return [
        ModelSpec(anchor=a, tvp=t, level=lv, ar=ar, noise=noise)
        for a in anchors
        for lv in level_options
        for t in tvp_options
    ]


def backtest_config(freq: str, n_obs: int, horizons=None, min_train=None, refit_every=None) -> BacktestConfig:
    d = FREQ_DEFAULTS[freq]
    if min_train is None:
        # default window, shortened for short histories so that at least ~40% is out of sample
        min_train = min(d.min_train, max(40, int(0.6 * n_obs)))
    return BacktestConfig(
        min_train=int(min_train),
        refit_every=int(refit_every or d.refit_every),
        horizons=tuple(int(h) for h in (horizons or d.horizons)),
    )


def run_pipeline(
    raw: RawData,
    *,
    freq: str = "W",
    anchors=("none", "bps", "eps"),
    beta: str = "both",
    level: str = "both",
    ar: bool = True,
    noise: bool = False,
    horizons=None,
    min_train: int | None = None,
    refit_every: int | None = None,
    select_by: str = "nowcast_lps",
    start: str | None = None,
    end: str | None = None,
    reversion: bool = True,
) -> RunResult:
    anchors = list(anchors)
    has_fins = raw.fins is not None and len(raw.fins) > 0
    if not has_fins and any(a != "none" for a in anchors):
        log.warning("財務データがないため、アンカーなしモデルのみ推定します")
        anchors = ["none"]
    table = build_dataset(raw.prices, raw.oil, raw.usdjpy, raw.fins if has_fins else None, freq=freq, start=start, end=end)
    usable = []
    for a in anchors:
        try:
            trim_to_anchors(table, [a])
            usable.append(a)
        except ValueError as err:
            log.warning("%s", err)
    anchors = usable or ["none"]
    table = trim_to_anchors(table, anchors)
    log.info("データ: %s〜%s, %d 期間 (%s)", table.index[0].date(), table.index[-1].date(), len(table), freq)

    specs = build_specs(anchors, beta=beta, level=level, ar=ar, noise=noise)
    cfg = backtest_config(freq, len(table), horizons, min_train, refit_every)
    preds = run_backtests(table, specs, cfg)
    metrics = score(preds)

    fitted = {}
    for spec in specs:
        fitted[spec.name] = fit_model(table, spec, n_starts=4)
        if not fitted[spec.name].converged:
            log.warning("%s: 最尤推定が収束判定を満たしていません", spec.name)
    identified = [name for name, f in fitted.items() if f.fair_value_identified]
    excluded = [name for name in fitted if name not in identified]
    if excluded:
        log.warning("乖離が平均回帰しないため理論株価を識別できないモデルを選択から除外: %s", ", ".join(excluded))
    selected = select_model(metrics, select_by, candidates=identified or None)
    log.info("選択モデル: %s (%s)", selected, select_by)
    phi_profile = profile_phi(fitted[selected])
    rev = {}
    if reversion:
        try:
            rev = run_reversion(raw, fitted[selected].spec, start=start, end=end, first_day=table.index[0])
        except (ValueError, RuntimeError) as err:
            log.warning("日次の乖離修正の検証を省略しました: %s", err)
    return RunResult(
        table=table,
        freq=freq,
        specs=specs,
        cfg=cfg,
        preds=preds,
        metrics=metrics,
        selected=selected,
        select_by=select_by,
        fitted=fitted,
        phi_profile=phi_profile,
        excluded=excluded,
        fundamentals=disclosure_table(raw.fins) if has_fins else pd.DataFrame(),
        meta=dict(raw.meta or {}, market_last=market_last(raw)),
        reversion=rev,
    )


def market_last(raw: RawData) -> dict:
    """Latest oil and USD/JPY observations (New York dated) of the raw series."""
    out = {}
    for key, series in (("oil", raw.oil), ("usdjpy", raw.usdjpy)):
        s = series.dropna()
        if len(s):
            out[key] = float(s.iloc[-1])
            out[f"{key}_date"] = str(pd.Timestamp(s.index[-1]).date())
    return out


def default_grid(last_value: float, rel_step: float, n_side: int = 2, unit: float = 5.0) -> list[float]:
    """Evenly spaced grid centred on the last value, rounded to ``unit``."""
    step = max(unit, unit * round(last_value * rel_step / unit))
    center = unit * round(last_value / unit)
    values = [center + k * step for k in range(-n_side, n_side + 1)]
    return [float(v) for v in values if v > 0]


def scenario_grids(fitted: FittedModel, oil_grid=None, fx_grid=None):
    last_oil, last_fx = np.exp(fitted.X[-1])
    oil_grid = list(oil_grid) if oil_grid else default_grid(last_oil, 0.15)
    fx_grid = list(fx_grid) if fx_grid else default_grid(last_fx, 0.05)
    return oil_grid, fx_grid
