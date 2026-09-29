import numpy as np
import pandas as pd
import pytest
import requests

from inpex_predict.data import market


def _series(n=400, start="2020-01-01", value=80.0, name="x"):
    idx = pd.bdate_range(start, periods=n)
    return pd.Series(np.full(n, value), index=idx, name=name)


def test_parse_fred_api_json():
    payload = {"observations": [{"date": "2024-01-02", "value": "75.89"}, {"date": "2024-01-03", "value": "."}]}
    s = market.parse_fred_api_json(payload, "DCOILBRENTEU")
    assert s.to_dict() == {pd.Timestamp("2024-01-02"): 75.89}


def test_series_from_eia_sheet_skips_header_rows():
    sheet = pd.DataFrame(
        [
            ["Back to Contents", "Data 1: Europe Brent Spot Price FOB (Dollars per Barrel)"],
            ["Sourcekey", "RBRTE"],
            ["Date", "Europe Brent Spot Price FOB (Dollars per Barrel)"],
            [pd.Timestamp("1987-05-20"), 18.63],
            [pd.Timestamp("1987-05-21"), 18.45],
        ]
    )
    s = market.series_from_sheet(sheet, "RBRTE")
    assert list(s.index.strftime("%Y-%m-%d")) == ["1987-05-20", "1987-05-21"]
    assert s.iloc[-1] == pytest.approx(18.45)


def test_parse_ecb_usdjpy_cross_rate():
    text = (
        "KEY,FREQ,CURRENCY,CURRENCY_DENOM,EXR_TYPE,EXR_SUFFIX,TIME_PERIOD,OBS_VALUE\n"
        "EXR.D.JPY.EUR.SP00.A,D,JPY,EUR,SP00,A,2024-01-02,155.70\n"
        "EXR.D.USD.EUR.SP00.A,D,USD,EUR,SP00,A,2024-01-02,1.0956\n"
        "EXR.D.JPY.EUR.SP00.A,D,JPY,EUR,SP00,A,2024-01-03,156.00\n"
    )
    s = market.parse_ecb_usdjpy(text)
    assert len(s) == 1  # 3 Jan has no USD rate
    assert s.iloc[0] == pytest.approx(155.70 / 1.0956)


def test_fallback_to_official_keyless_sources(monkeypatch):
    monkeypatch.delenv(market.FRED_API_KEY_ENV, raising=False)

    def fred_timeout(*args, **kwargs):
        raise requests.ReadTimeout("read timed out")

    monkeypatch.setattr(market, "fetch_fred", fred_timeout)
    monkeypatch.setattr(market, "fetch_eia_spot", lambda oil, session=None: _series(value=75.0))
    monkeypatch.setattr(market, "fetch_ecb_usdjpy", lambda session=None: _series(value=150.0))
    data = market.fetch_market("brent")
    assert data.sources == {"oil": "EIA RBRTEd.xls", "usdjpy": "ECB euro reference rates (JPY/EUR ÷ USD/EUR)"}
    assert data.oil.name == "oil" and data.usdjpy.iloc[0] == 150.0


def test_fred_api_used_first_when_key_is_set(monkeypatch):
    monkeypatch.setenv(market.FRED_API_KEY_ENV, "secret")
    calls = []

    def api(series_id, key, session=None):
        calls.append((series_id, key))
        return _series()

    monkeypatch.setattr(market, "fetch_fred_api", api)
    data = market.fetch_market("wti")
    assert data.sources == {"oil": "FRED API DCOILWTICO", "usdjpy": "FRED API DEXJPUS"}
    assert calls == [("DCOILWTICO", "secret"), ("DEXJPUS", "secret")]


def test_all_sources_failing_raises(monkeypatch):
    monkeypatch.delenv(market.FRED_API_KEY_ENV, raising=False)

    def boom(*args, **kwargs):
        raise requests.ConnectionError("down")

    for name in ("fetch_fred", "fetch_eia_spot", "fetch_ecb_usdjpy"):
        monkeypatch.setattr(market, name, boom)
    with pytest.raises(RuntimeError, match="原油"):
        market.fetch_market("brent")


def test_fred_api_errors_do_not_leak_the_key():
    class Session:
        def get(self, url, params=None, headers=None, timeout=None):
            raise requests.HTTPError(f"400 Client Error for url: {url}?api_key={params['api_key']}")

    with pytest.raises(RuntimeError) as info:
        market.fetch_fred_api("DEXJPUS", "topsecret", session=Session())
    assert "topsecret" not in str(info.value)
