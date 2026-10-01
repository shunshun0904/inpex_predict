"""Build the modelling table: one row per Tokyo trading period.

Timing rule (no look-ahead): the Tokyo close of day t (15:30 JST) is matched with the
latest New York observation dated strictly before t. New York closes and the FRED noon
rates of calendar day t-1 are published before the Tokyo close of day t, those of day t
only after it.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..config import BPS, FWD_EPS, LOG_PRICE, OIL, PRICE, USDJPY
from .fundamentals import point_in_time_fundamentals

log = logging.getLogger(__name__)

X_COLS = ("log_oil", "log_usdjpy")
ANCHOR_COLS = {"bps": "anchor_bps", "eps": "anchor_eps"}


def _as_ns(index) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(index).astype("datetime64[ns]")


# EIA publishes its daily spot prices once a week, so just before a release the latest oil price is
# 8-9 days old. Allowing 10 days keeps the latest Tokyo close in the data (with the last published price).
MAX_STALE_DAYS = 10


def align_ny_to_tokyo(
    tokyo_days: pd.DatetimeIndex, ny_series: pd.Series, max_stale_days: int = MAX_STALE_DAYS
) -> pd.Series:
    """Value of a New York-dated daily series known at the Tokyo close of each day."""
    days = _as_ns(tokyo_days)
    right = pd.DataFrame({"ny_date": _as_ns(ny_series.index), "value": ny_series.to_numpy(dtype=float)})
    right = right.dropna().sort_values("ny_date")
    left = pd.DataFrame({"day": days})
    merged = pd.merge_asof(
        left, right, left_on="day", right_on="ny_date", direction="backward", allow_exact_matches=False
    )
    stale = (merged["day"] - merged["ny_date"]).dt.days > max_stale_days
    values = merged["value"].where(~stale)
    return pd.Series(values.to_numpy(dtype=float), index=days, name=ny_series.name)


def last_trading_day_per_period(index: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """Last trading day of each week (Mon-Fri) or month. ``freq`` is 'D', 'W' or 'M'."""
    index = pd.DatetimeIndex(index)
    if freq == "D":
        return index
    rule = {"W": "W-FRI", "M": "M"}[freq]
    periods = index.to_period(rule)
    last = pd.Series(index, index=index).groupby(periods).max()
    return pd.DatetimeIndex(last.to_numpy())


def _safe_log(values: pd.Series, label: str) -> pd.Series:
    bad = values.notna() & (values <= 0)
    if bad.any():
        log.warning("%s に 0 以下の値が %d 件あるため欠損として扱います", label, int(bad.sum()))
    return np.log(values.where(values > 0))


def build_dataset(
    prices: pd.DataFrame,
    oil: pd.Series,
    usdjpy: pd.Series,
    fins: pd.DataFrame | None = None,
    *,
    freq: str = "W",
    max_stale_days: int = MAX_STALE_DAYS,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Model table indexed by the last Tokyo trading day of each period.

    Parameters
    ----------
    prices : DataFrame with columns ``Date`` and ``AdjC`` (``C`` is used when ``AdjC`` is
        missing) and optionally ``AdjFactor`` (J-Quants ``/equities/bars/daily``).
    oil, usdjpy : New York-dated daily series (USD/bbl, JPY per USD).
    fins : J-Quants ``/fins/summary`` rows, optional.
    """
    if freq not in ("D", "W", "M"):
        raise ValueError("freq must be 'D', 'W' or 'M'")
    px = prices.copy()
    px["Date"] = pd.to_datetime(px["Date"])
    close = pd.to_numeric(px.get("AdjC"), errors="coerce") if "AdjC" in px else None
    raw_close = pd.to_numeric(px["C"], errors="coerce") if "C" in px else None
    if close is None:
        close = raw_close
    elif raw_close is not None:
        close = close.fillna(raw_close)
    px = px.assign(close=close).dropna(subset=["close"]).sort_values("Date").drop_duplicates("Date", keep="last")
    days = _as_ns(px["Date"])
    if len(days) == 0:
        raise ValueError("株価データがありません")

    daily = pd.DataFrame(index=days)
    daily[PRICE] = px["close"].to_numpy(dtype=float)
    daily[OIL] = align_ny_to_tokyo(days, oil, max_stale_days).to_numpy()
    daily[USDJPY] = align_ny_to_tokyo(days, usdjpy, max_stale_days).to_numpy()

    adj = None
    if "AdjFactor" in px:
        adj = pd.Series(pd.to_numeric(px["AdjFactor"], errors="coerce").to_numpy(dtype=float), index=days)
    if fins is not None and len(fins) > 0:
        fund = point_in_time_fundamentals(fins, days, adj)
        daily[BPS] = fund[BPS].to_numpy()
        daily[FWD_EPS] = fund[FWD_EPS].to_numpy()
    else:
        daily[BPS] = np.nan
        daily[FWD_EPS] = np.nan

    if start is not None:
        daily = daily[daily.index >= pd.Timestamp(start)]
    if end is not None:
        daily = daily[daily.index <= pd.Timestamp(end)]

    # each period is represented by its last trading day that has a price, oil and USD/JPY
    complete = (daily[[PRICE, OIL, USDJPY]] > 0).all(axis=1)
    table = daily.loc[last_trading_day_per_period(daily.index[complete.to_numpy()], freq)].copy()
    table.index.name = "date"
    table[LOG_PRICE] = _safe_log(table[PRICE], "株価")
    table["log_oil"] = _safe_log(table[OIL], "原油価格")
    table["log_usdjpy"] = _safe_log(table[USDJPY], "ドル円")
    table[ANCHOR_COLS["bps"]] = _safe_log(table[BPS], "BPS")
    eps = table[FWD_EPS]
    table[ANCHOR_COLS["eps"]] = np.log(eps.where(eps > 0))  # loss forecasts: no PER anchor

    table = table.dropna(subset=[LOG_PRICE, *X_COLS])
    return table


def trim_to_anchors(table: pd.DataFrame, anchors) -> pd.DataFrame:
    """Drop leading rows before every requested anchor has been observed once."""
    starts = []
    for anchor in anchors:
        col = ANCHOR_COLS.get(anchor)
        if col is None:
            continue
        first = table[col].first_valid_index()
        if first is None:
            raise ValueError(f"アンカー '{anchor}' に必要な財務データがありません")
        starts.append(first)
    if not starts:
        return table
    return table[table.index >= max(starts)]
