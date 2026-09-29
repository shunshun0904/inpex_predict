"""Minimal client for J-Quants API V2 (API-key authentication).

V1 (token authentication) was discontinued on 2026-06-01. V2 uses an API key issued on the
J-Quants dashboard and sent in the ``x-api-key`` header. Only the endpoints used by this
package are wrapped:

* ``/equities/bars/daily``: daily bars. ``AdjC`` is the split-adjusted close and
  ``AdjFactor`` the split factor recorded on the ex-date (e.g. 0.5 for a 1:2 split).
* ``/fins/summary``: summary of financial statements (BPS, EPS, company forecasts, shares).

Field names follow the official ``jquants-api-client`` 2.x (``ClientV2``).
"""

from __future__ import annotations

import logging
import os
import re
from datetime import date, timedelta
from typing import Any, Iterable

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

log = logging.getLogger(__name__)

BASE_URL = "https://api.jquants.com/v2"
API_KEY_ENV = "JQUANTS_API_KEY"
EARLIEST_DATE = date(2008, 5, 7)  # first date of J-Quants historical data

_PLAN_HINT = (
    "契約プランの取得可能期間外を指定した可能性があります。--start/--end で期間を指定してください"
    "（目安: Free=過去2年・12週遅延, Light=過去5年, Standard=過去10年, Premium=2008年5月以降）。"
)


class JQuantsError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _default_session(max_retries: int) -> requests.Session:
    retry = Retry(
        total=max_retries,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        respect_retry_after_header=True,
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def _error_message(resp: requests.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return resp.text[:500]
    if isinstance(body, dict):
        return str(body.get("message", body))
    return str(body)[:500]


def _yyyymmdd(d: date | str | pd.Timestamp) -> str:
    return pd.Timestamp(d).strftime("%Y%m%d")


def subscription_window(message: str) -> tuple[date, date | None] | None:
    """Covered date range named in an out-of-plan error message: (first, last or None).

    J-Quants V2 answers e.g. "Your subscription covers the following dates: 2016-09-29 ~ ."
    (no end date) when a request starts before the plan's first date.
    """
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})\s*~\s*(?:(\d{4})-(\d{2})-(\d{2}))?", message)
    if m is None:
        return None
    lo = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    hi = date(int(m.group(4)), int(m.group(5)), int(m.group(6))) if m.group(4) else None
    if hi is not None and hi < lo:
        return None
    return lo, hi


class JQuantsClient:
    """J-Quants API V2 client.

    The API key is taken from ``api_key`` or the ``JQUANTS_API_KEY`` environment variable.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = BASE_URL,
        session: requests.Session | None = None,
        timeout: float = 30.0,
        max_retries: int = 5,
    ):
        key = api_key or os.environ.get(API_KEY_ENV, "")
        if not key:
            raise JQuantsError(
                f"J-Quants の API キーがありません。環境変数 {API_KEY_ENV} に設定してください"
                "（キーは J-Quants ダッシュボードで発行します）。"
            )
        self._api_key = key
        self.base_url = base_url.rstrip("/")
        self.session = session or _default_session(max_retries)
        self.timeout = timeout

    # ------------------------------------------------------------------ low level
    def get_all(self, path: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """GET an endpoint and follow ``pagination_key`` until all rows are collected."""
        url = f"{self.base_url}{path}"
        query = {k: v for k, v in (params or {}).items() if v not in (None, "")}
        rows: list[dict[str, Any]] = []
        while True:
            resp = self.session.get(url, params=query, headers={"x-api-key": self._api_key}, timeout=self.timeout)
            if not resp.ok:
                raise JQuantsError(
                    f"J-Quants {path} が HTTP {resp.status_code} を返しました: {_error_message(resp)}",
                    status=resp.status_code,
                )
            payload = resp.json()
            batch = payload.get("data", [])
            if isinstance(batch, list):
                rows.extend(batch)
            pagination_key = payload.get("pagination_key")
            if not pagination_key:
                return rows
            query["pagination_key"] = pagination_key

    def _get_range(self, path: str, params: dict[str, Any], start: date, end: date) -> list[dict[str, Any]]:
        """Range request; if the plan does not cover the range, clip it to the window named in the error."""
        try:
            return self.get_all(path, {**params, "from": _yyyymmdd(start), "to": _yyyymmdd(end)})
        except JQuantsError as err:
            if err.status not in (400, 403):
                raise
            window = subscription_window(str(err))
            if window is None:
                raise JQuantsError(f"{err} {_PLAN_HINT}", status=err.status) from err
            lo = max(start, window[0])
            hi = end if window[1] is None else min(end, window[1])
            if lo > hi or (lo, hi) == (start, end):
                raise JQuantsError(f"{err} {_PLAN_HINT}", status=err.status) from err
            log.warning("契約プランの取得可能期間 %s〜%s に合わせて再取得します", lo, hi)
            return self.get_all(path, {**params, "from": _yyyymmdd(lo), "to": _yyyymmdd(hi)})

    # ------------------------------------------------------------------ endpoints
    def daily_bars(self, code: str, start: date, end: date) -> pd.DataFrame:
        """Daily bars of one stock between ``start`` and ``end`` (inclusive)."""
        rows = self._get_range("/equities/bars/daily", {"code": code}, start, end)
        return bars_to_frame(rows)

    def daily_bars_auto(self, code: str, end: date | None = None) -> pd.DataFrame:
        """Daily bars for the longest period the subscription allows.

        Tries progressively shorter windows (all history, 10y, 5y, 2y with the Free plan's
        12-week delay) until one is accepted.
        """
        end = end or date.today()
        candidates: Iterable[tuple[date, date]] = (
            (EARLIEST_DATE, end),
            (end - timedelta(days=365 * 10 - 30), end),
            (end - timedelta(days=365 * 5 - 30), end),
            (end - timedelta(days=365 * 2 - 30), end - timedelta(weeks=13)),
        )
        last_err: JQuantsError | None = None
        for start, stop in candidates:
            try:
                frame = self.daily_bars(code, start, stop)
            except JQuantsError as err:
                if err.status not in (400, 403):
                    raise
                last_err = err
                log.info("期間 %s〜%s は取得できませんでした: %s", start, stop, err)
                continue
            if not frame.empty:
                return frame
        if last_err is not None:
            raise last_err
        return bars_to_frame([])

    def fin_summary(self, code: str) -> pd.DataFrame:
        """All financial-statement summaries (決算短信サマリー) of one company."""
        rows = self.get_all("/fins/summary", {"code": code})
        return fins_to_frame(rows)


def bars_to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    cols = ["Date", "Code", "C", "AdjC", "AdjFactor", "Vo"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame.from_records(rows)
    for col in cols:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[cols].copy()
    df["Date"] = pd.to_datetime(df["Date"])
    for col in ("C", "AdjC", "AdjFactor", "Vo"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.sort_values("Date").drop_duplicates("Date", keep="last").reset_index(drop=True)


def fins_to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["DiscDate", "DiscTime", "Code", "DocType", "CurPerType"])
    df = pd.DataFrame.from_records(rows)
    df["DiscDate"] = pd.to_datetime(df["DiscDate"])
    sort_cols = [c for c in ("DiscDate", "DiscTime") if c in df.columns]
    return df.sort_values(sort_cols).reset_index(drop=True)
