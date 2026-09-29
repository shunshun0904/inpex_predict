"""Per-share fundamentals from J-Quants ``/fins/summary`` as point-in-time daily series.

* BPS: the reported ``BPS`` when present (annual reports); otherwise
  total assets x equity ratio / (issued shares - treasury shares), which is what
  quarterly reports allow.
* Forward EPS: the company forecast for the fiscal year in progress. Full-year reports
  carry the new year's forecast in ``NxFEPS``; quarterly reports and forecast revisions
  carry it in ``FEPS`` (``NxFEPS`` is also used whenever ``FEPS`` is empty).

A disclosure is used from the first trading day strictly after its disclosure date, so no
information reaches the model before the market could trade on it. Per-share values are
converted to the share basis of the split-adjusted price (``AdjC``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import BPS, FWD_EPS


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").astype(float)


def _text(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series("", index=df.index)
    return df[col].fillna("").astype(str)


def disclosure_values(fins: pd.DataFrame) -> pd.DataFrame:
    """BPS and forward EPS of each disclosure on the share basis of its disclosure date."""
    df = fins.reset_index(drop=True)
    period_type = _text(df, "CurPerType").str.strip()

    bps_reported = _num(df, "BPS")
    equity_ratio = _num(df, "EqAR")
    equity_ratio = equity_ratio.where(equity_ratio <= 1.5, equity_ratio / 100.0)  # accept percent or ratio
    shares = _num(df, "ShOutFY") - _num(df, "TrShFY").fillna(0.0)
    bps_derived = _num(df, "TA") * equity_ratio / shares.where(shares > 0)
    bps = bps_reported.where(bps_reported > 0, bps_derived)

    feps = _num(df, "FEPS")
    next_feps = _num(df, "NxFEPS")
    use_next = ((period_type == "FY") & next_feps.notna()) | (feps.isna() & next_feps.notna())
    fwd_eps = next_feps.where(use_next, feps)

    out = pd.DataFrame(
        {
            "disc_date": pd.to_datetime(df["DiscDate"]),
            "disc_time": _text(df, "DiscTime"),
            BPS: bps.where(bps > 0),
            FWD_EPS: fwd_eps,
        }
    )
    return out.sort_values(["disc_date", "disc_time"], kind="stable")


def split_factor_from(trading_days: pd.DatetimeIndex, adj_factor: pd.Series | None) -> pd.Series:
    """For each trading day d: product of the split factors recorded on trading days s >= d.

    ``AdjFactor`` is recorded on the ex-date of a split, so a per-share number published
    before day d (on the pre-split basis of that time) is put on the basis of the
    split-adjusted price series by multiplying it with this factor.
    """
    days = pd.DatetimeIndex(trading_days)
    if adj_factor is None:
        return pd.Series(1.0, index=days)
    factors = adj_factor.reindex(days).astype(float).fillna(1.0)
    factors = factors.where(factors > 0, 1.0)
    inclusive = factors.iloc[::-1].cumprod().iloc[::-1]
    return pd.Series(inclusive.to_numpy(), index=days)


def point_in_time_fundamentals(
    fins: pd.DataFrame,
    trading_days: pd.DatetimeIndex,
    adj_factor: pd.Series | None = None,
) -> pd.DataFrame:
    """Daily (trading-day) BPS and forward EPS known before each day's close."""
    days = pd.DatetimeIndex(trading_days).sort_values()
    empty = pd.DataFrame({BPS: np.nan, FWD_EPS: np.nan}, index=days)
    if fins is None or len(fins) == 0 or len(days) == 0:
        return empty

    values = disclosure_values(fins).reset_index(drop=True)
    # first trading day strictly after the disclosure date
    pos = days.searchsorted(values["disc_date"].to_numpy(), side="right")
    values = values.assign(pos=pos)
    values = values[values["pos"] < len(days)].copy()
    if values.empty:
        return empty

    # per-share values -> basis of the split-adjusted price: splits effective after the disclosure date
    to_adjusted = split_factor_from(days, adj_factor).to_numpy()[values["pos"].to_numpy()]
    values[BPS] = values[BPS] * to_adjusted
    values[FWD_EPS] = values[FWD_EPS] * to_adjusted

    out = empty.copy()
    for col in (BPS, FWD_EPS):
        known = values.dropna(subset=[col]).groupby("pos")[col].last()
        series = pd.Series(np.nan, index=np.arange(len(days)), dtype=float)
        series.loc[known.index.to_numpy()] = known.to_numpy()
        out[col] = series.ffill().to_numpy()
    return out


DIAGNOSTIC_COLUMNS = (
    "DiscDate", "DiscTime", "DocType", "CurPerType", "CurFYSt", "CurFYEn",
    "EPS", "FEPS", "NxFEPS", "BPS", "TA", "EqAR", "ShOutFY", "TrShFY",
)


def disclosure_table(fins: pd.DataFrame) -> pd.DataFrame:
    """Raw disclosure fields next to the derived BPS / forward EPS (before split adjustment)."""
    if fins is None or len(fins) == 0:
        return pd.DataFrame()
    df = fins.reset_index(drop=True)
    derived = disclosure_values(df)  # sorted by disclosure date and time, index = row of df
    raw = df.loc[derived.index, [c for c in DIAGNOSTIC_COLUMNS if c in df.columns]].copy()
    raw["DiscDate"] = pd.to_datetime(raw["DiscDate"]).dt.strftime("%Y-%m-%d")
    raw["bps_used"] = derived[BPS].to_numpy()
    raw["fwd_eps_used"] = derived[FWD_EPS].to_numpy()
    return raw.reset_index(drop=True)
