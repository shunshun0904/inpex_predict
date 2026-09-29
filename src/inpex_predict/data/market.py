"""Crude oil and USD/JPY daily series.

Sources are tried in this order until one answers:

1. FRED API (``api.stlouisfed.org``), when the environment variable ``FRED_API_KEY`` is set.
2. FRED CSV download (``fredgraph.csv``), no key needed. It is known not to answer requests
   from some cloud hosts, so it gets a short timeout and is skipped on GitHub Actions.
3. Keyless official fallbacks:
   * crude oil: EIA spot price history (``RBRTEd.xls`` for Brent, ``RWTCd.xls`` for WTI);
   * USD/JPY: ECB euro reference rates, USD/JPY = (JPY per EUR) / (USD per EUR).

FRED and EIA series are New York dated; ECB reference rates are set at 14:10 CET. All of them
are published after the Tokyo close of the same calendar day, which the dataset alignment
respects. The EIA / FRED crude prices and the FRED exchange rates are updated weekly, so the
latest week or two may be missing. Any other source can be used by writing a CSV with two
columns (date, value).
"""

from __future__ import annotations

import io
import logging
import os
import warnings
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

from ..config import FRED_SERIES

log = logging.getLogger(__name__)

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations"
FRED_API_KEY_ENV = "FRED_API_KEY"
EIA_XLS_URL = "https://www.eia.gov/dnav/pet/hist_xls/{code}d.xls"
EIA_CODES = {"brent": "RBRTE", "wti": "RWTC"}
ECB_URL = "https://data-api.ecb.europa.eu/service/data/EXR/D.USD+JPY.EUR.SP00.A"
HEADERS = {"User-Agent": "inpex-predict/0.1"}
MIN_OBSERVATIONS = 250


@dataclass
class MarketData:
    oil: pd.Series
    usdjpy: pd.Series
    sources: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------
# parsers
# ---------------------------------------------------------------------------------------------
def _clean(dates, values, name: str) -> pd.Series:
    series = pd.Series(
        pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float),
        index=pd.DatetimeIndex(pd.to_datetime(pd.Series(dates), errors="coerce")),
        name=name,
    )
    series = series[series.index.notna()].dropna().sort_index()
    return series[~series.index.duplicated(keep="last")]


def parse_series_csv(text: str, name: str | None = None) -> pd.Series:
    """Parse a two-column CSV (date, value). FRED writes missing values as '.'."""
    df = pd.read_csv(io.StringIO(text), na_values=["."])
    if df.shape[1] < 2:
        raise ValueError("CSV must have at least two columns: date, value")
    return _clean(df.iloc[:, 0], df.iloc[:, 1], name or str(df.columns[1]))


def parse_fred_api_json(payload: dict, name: str) -> pd.Series:
    observations = payload.get("observations", [])
    return _clean([o.get("date") for o in observations], [o.get("value") for o in observations], name)


def series_from_sheet(sheet: pd.DataFrame, name: str) -> pd.Series:
    """Rows of a spreadsheet whose first cell is a date and second cell a number (EIA layout)."""
    first = sheet.iloc[:, 0]
    is_date = first.map(lambda v: isinstance(v, (datetime, date)))
    if is_date.sum() > 0:
        dates = pd.to_datetime(first.where(is_date), errors="coerce")
    else:  # dates stored as text
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dates = pd.to_datetime(first.astype(str), errors="coerce")
    return _clean(dates, sheet.iloc[:, 1], name)


def parse_eia_xls(content: bytes, name: str) -> pd.Series:
    sheet = pd.read_excel(io.BytesIO(content), sheet_name="Data 1", header=None)
    return series_from_sheet(sheet, name)


def parse_ecb_usdjpy(text: str) -> pd.Series:
    """USD/JPY from the ECB CSV of JPY per EUR and USD per EUR."""
    df = pd.read_csv(io.StringIO(text))
    currency = df["CURRENCY"] if "CURRENCY" in df else df["KEY"].str.split(".").str[2]
    wide = pd.DataFrame(
        {
            "date": pd.to_datetime(df["TIME_PERIOD"], errors="coerce"),
            "currency": currency,
            "value": pd.to_numeric(df["OBS_VALUE"], errors="coerce"),
        }
    ).pivot_table(index="date", columns="currency", values="value", aggfunc="last")
    if not {"JPY", "USD"} <= set(wide.columns):
        raise ValueError("ECB response lacks JPY or USD reference rates")
    usdjpy = wide["JPY"] / wide["USD"]
    return _clean(usdjpy.index, usdjpy.to_numpy(), "usdjpy")


# ---------------------------------------------------------------------------------------------
# downloads
# ---------------------------------------------------------------------------------------------
def fetch_fred(series_id: str, *, session: requests.Session | None = None, timeout=(10, 20)) -> pd.Series:
    """Whole FRED series from the CSV download (no key)."""
    sess = session or requests.Session()
    resp = sess.get(FRED_CSV_URL, params={"id": series_id}, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    return parse_series_csv(resp.text, name=series_id)


def fetch_fred_api(series_id: str, api_key: str, *, session: requests.Session | None = None, timeout=30) -> pd.Series:
    """Whole FRED series from the official API (free key from fredaccount.stlouisfed.org)."""
    sess = session or requests.Session()
    params = {"series_id": series_id, "api_key": api_key, "file_type": "json"}
    try:
        resp = sess.get(FRED_API_URL, params=params, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
    except requests.RequestException as err:  # the URL of the error message contains the key
        raise RuntimeError(str(err).replace(api_key, "***")) from None
    return parse_fred_api_json(resp.json(), series_id)


def fetch_eia_spot(oil: str, *, session: requests.Session | None = None, timeout=60) -> pd.Series:
    sess = session or requests.Session()
    resp = sess.get(EIA_XLS_URL.format(code=EIA_CODES[oil]), headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    return parse_eia_xls(resp.content, name=EIA_CODES[oil])


def fetch_ecb_usdjpy(*, session: requests.Session | None = None, timeout=60, start: str = "2008-01-01") -> pd.Series:
    sess = session or requests.Session()
    params = {"format": "csvdata", "startPeriod": start}
    resp = sess.get(ECB_URL, params=params, headers=HEADERS, timeout=timeout)
    resp.raise_for_status()
    return parse_ecb_usdjpy(resp.text)


def _first_available(label: str, attempts: list[tuple[str, Callable[[], pd.Series]]]) -> tuple[pd.Series, str]:
    errors = []
    for source, fetch in attempts:
        try:
            series = fetch()
        except Exception as err:  # noqa: BLE001 - any failure moves on to the next source
            log.warning("%s: %s から取得できませんでした (%s)", label, source, err)
            errors.append(f"{source}: {err}")
            continue
        if len(series) < MIN_OBSERVATIONS:
            errors.append(f"{source}: {len(series)} 件しかありません")
            continue
        log.info("%s: %s から取得しました (%d 件, 最終日 %s)", label, source, len(series), series.index[-1].date())
        return series, source
    raise RuntimeError(f"{label} を取得できませんでした: " + " / ".join(errors))


def fetch_market(oil: str = "brent", *, session: requests.Session | None = None) -> MarketData:
    """Oil price (USD/bbl) and USD/JPY daily series from the first source that answers."""
    if oil not in ("brent", "wti"):
        raise ValueError(f"oil must be 'brent' or 'wti', got {oil!r}")
    sess = session or requests.Session()
    key = os.environ.get(FRED_API_KEY_ENV, "")
    oil_id, fx_id = FRED_SERIES[oil], FRED_SERIES["usdjpy"]

    oil_attempts = []
    fx_attempts = []
    if key:
        oil_attempts.append((f"FRED API {oil_id}", lambda: fetch_fred_api(oil_id, key, session=sess)))
        fx_attempts.append((f"FRED API {fx_id}", lambda: fetch_fred_api(fx_id, key, session=sess)))
    if os.environ.get("GITHUB_ACTIONS") == "true":
        log.info("GitHub Actions 上では FRED の CSV 配布（応答しないことが多い）を使いません")
    else:
        oil_attempts.append((f"FRED {oil_id}", lambda: fetch_fred(oil_id, session=sess)))
        fx_attempts.append((f"FRED {fx_id}", lambda: fetch_fred(fx_id, session=sess)))
    oil_attempts.append((f"EIA {EIA_CODES[oil]}d.xls", lambda: fetch_eia_spot(oil, session=sess)))
    fx_attempts.append(("ECB euro reference rates (JPY/EUR ÷ USD/EUR)", lambda: fetch_ecb_usdjpy(session=sess)))

    oil_series, oil_source = _first_available("原油", oil_attempts)
    fx_series, fx_source = _first_available("ドル円", fx_attempts)
    return MarketData(
        oil=oil_series.rename("oil"),
        usdjpy=fx_series.rename("usdjpy"),
        sources={"oil": oil_source, "usdjpy": fx_source},
    )


def read_series_csv(path: str | Path, name: str | None = None) -> pd.Series:
    return parse_series_csv(Path(path).read_text(encoding="utf-8"), name=name)


def write_series_csv(series: pd.Series, path: str | Path) -> None:
    out = pd.DataFrame({"date": series.index.strftime("%Y-%m-%d"), "value": series.to_numpy()})
    out.to_csv(path, index=False)
