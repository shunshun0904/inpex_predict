"""Crude oil and USD/JPY daily series.

The default source is FRED (Federal Reserve Bank of St. Louis), which serves CSV files
without an API key. The series are New York dated and are published with a lag
(the EIA crude spot prices and the H.10 exchange rates are updated weekly), so the
latest week or two may be missing. Any other source can be used by writing a CSV
with two columns (date, value).
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import requests

from ..config import FRED_SERIES

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def fetch_fred(series_id: str, *, session: requests.Session | None = None, timeout: float = 60.0) -> pd.Series:
    """Download a whole FRED series as a float Series indexed by date."""
    sess = session or requests.Session()
    resp = sess.get(
        FRED_CSV_URL, params={"id": series_id}, headers={"User-Agent": "inpex-predict/0.1"}, timeout=timeout
    )
    resp.raise_for_status()
    return parse_series_csv(resp.text, name=series_id)


def fetch_market(oil: str = "brent", *, session: requests.Session | None = None) -> tuple[pd.Series, pd.Series]:
    """Return (oil price in USD/bbl, USD/JPY) daily series from FRED."""
    if oil not in ("brent", "wti"):
        raise ValueError(f"oil must be 'brent' or 'wti', got {oil!r}")
    oil_series = fetch_fred(FRED_SERIES[oil], session=session).rename("oil")
    fx_series = fetch_fred(FRED_SERIES["usdjpy"], session=session).rename("usdjpy")
    return oil_series, fx_series


def parse_series_csv(text: str, name: str | None = None) -> pd.Series:
    """Parse a two-column CSV (date, value). FRED writes missing values as '.'."""
    df = pd.read_csv(io.StringIO(text), na_values=["."])
    if df.shape[1] < 2:
        raise ValueError("CSV must have at least two columns: date, value")
    dates = pd.to_datetime(df.iloc[:, 0], errors="coerce")
    values = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    series = pd.Series(values.to_numpy(dtype=float), index=pd.DatetimeIndex(dates), name=name or str(df.columns[1]))
    series = series[series.index.notna()].dropna().sort_index()
    return series[~series.index.duplicated(keep="last")]


def read_series_csv(path: str | Path, name: str | None = None) -> pd.Series:
    return parse_series_csv(Path(path).read_text(encoding="utf-8"), name=name)


def write_series_csv(series: pd.Series, path: str | Path) -> None:
    out = pd.DataFrame({"date": series.index.strftime("%Y-%m-%d"), "value": series.to_numpy()})
    out.to_csv(path, index=False)
