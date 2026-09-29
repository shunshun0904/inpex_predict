"""Local CSV store for downloaded data.

Files in the data directory (any of them can be replaced by your own data in the same format):

* ``prices.csv``        J-Quants daily bars: Date, Code, C, AdjC, AdjFactor, Vo
* ``fins_summary.csv``  J-Quants /fins/summary rows (V2 field names)
* ``oil.csv``           date, value (crude oil, USD/bbl, New York dated)
* ``usdjpy.csv``        date, value (JPY per USD, New York dated)
* ``meta.json``         what was downloaded and when
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from ..config import INPEX_CODE
from .jquants import JQuantsClient
from .market import fetch_market, read_series_csv, write_series_csv

log = logging.getLogger(__name__)

PRICES_FILE = "prices.csv"
FINS_FILE = "fins_summary.csv"
OIL_FILE = "oil.csv"
FX_FILE = "usdjpy.csv"
META_FILE = "meta.json"


@dataclass
class RawData:
    prices: pd.DataFrame
    fins: pd.DataFrame | None
    oil: pd.Series
    usdjpy: pd.Series
    meta: dict


def fetch_all(
    data_dir: str | Path,
    *,
    code: str = INPEX_CODE,
    start: date | None = None,
    end: date | None = None,
    oil: str = "brent",
    client: JQuantsClient | None = None,
) -> RawData:
    """Download prices and fundamentals (J-Quants) and oil / FX (FRED) into ``data_dir``."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    client = client or JQuantsClient()
    end = end or date.today()

    log.info("J-Quants: 株価を取得しています (code=%s)", code)
    prices = client.daily_bars(code, start, end) if start else client.daily_bars_auto(code, end)
    if prices.empty:
        raise RuntimeError("J-Quants から株価が取得できませんでした")
    log.info("J-Quants: 財務情報サマリーを取得しています")
    fins = client.fin_summary(code)
    log.info("原油 (%s) とドル円を取得しています", oil)
    market = fetch_market(oil)
    oil_series, fx_series = market.oil, market.usdjpy

    prices.assign(Date=prices["Date"].dt.strftime("%Y-%m-%d")).to_csv(data_dir / PRICES_FILE, index=False)
    fins_out = fins.copy()
    if "DiscDate" in fins_out and len(fins_out):
        fins_out["DiscDate"] = pd.to_datetime(fins_out["DiscDate"]).dt.strftime("%Y-%m-%d")
    fins_out.to_csv(data_dir / FINS_FILE, index=False)
    write_series_csv(oil_series, data_dir / OIL_FILE)
    write_series_csv(fx_series, data_dir / FX_FILE)
    meta = {
        "code": code,
        "oil": oil,
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
        "sources": {
            "prices": "J-Quants API V2 /equities/bars/daily",
            "fins": "J-Quants API V2 /fins/summary",
            "oil": market.sources["oil"],
            "usdjpy": market.sources["usdjpy"],
        },
    }
    (data_dir / META_FILE).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return RawData(prices=prices, fins=fins, oil=oil_series, usdjpy=fx_series, meta=meta)


def load_all(data_dir: str | Path) -> RawData:
    data_dir = Path(data_dir)
    missing = [f for f in (PRICES_FILE, OIL_FILE, FX_FILE) if not (data_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"{data_dir} に {', '.join(missing)} がありません。先に `inpex-predict fetch` を実行してください。"
        )
    prices = pd.read_csv(data_dir / PRICES_FILE)
    prices["Date"] = pd.to_datetime(prices["Date"])
    fins = None
    if (data_dir / FINS_FILE).exists():
        fins = pd.read_csv(data_dir / FINS_FILE, dtype={"DiscTime": str, "Code": str})
        if len(fins):
            fins["DiscDate"] = pd.to_datetime(fins["DiscDate"])
    meta = {}
    if (data_dir / META_FILE).exists():
        meta = json.loads((data_dir / META_FILE).read_text(encoding="utf-8"))
    return RawData(
        prices=prices,
        fins=fins,
        oil=read_series_csv(data_dir / OIL_FILE, name="oil"),
        usdjpy=read_series_csv(data_dir / FX_FILE, name="usdjpy"),
        meta=meta,
    )


def save_raw(raw: RawData, data_dir: str | Path) -> None:
    """Write RawData in the store format (used by the synthetic demo)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    raw.prices.assign(Date=pd.to_datetime(raw.prices["Date"]).dt.strftime("%Y-%m-%d")).to_csv(
        data_dir / PRICES_FILE, index=False
    )
    if raw.fins is not None:
        fins_out = raw.fins.copy()
        fins_out["DiscDate"] = pd.to_datetime(fins_out["DiscDate"]).dt.strftime("%Y-%m-%d")
        fins_out.to_csv(data_dir / FINS_FILE, index=False)
    write_series_csv(raw.oil, data_dir / OIL_FILE)
    write_series_csv(raw.usdjpy, data_dir / FX_FILE)
    (data_dir / META_FILE).write_text(json.dumps(raw.meta, ensure_ascii=False, indent=2), encoding="utf-8")
