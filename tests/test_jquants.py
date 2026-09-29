from datetime import date

import pytest

from inpex_predict.data.jquants import JQuantsClient, JQuantsError, bars_to_frame, subscription_window


class FakeResponse:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload
        self.text = str(payload)

    @property
    def ok(self):
        return 200 <= self.status_code < 300

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": dict(params or {}), "headers": dict(headers or {})})
        return self.responses.pop(0)


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("JQUANTS_API_KEY", raising=False)
    with pytest.raises(JQuantsError):
        JQuantsClient()


def test_pagination_and_header():
    session = FakeSession(
        [
            FakeResponse(200, {"data": [{"Date": "2024-01-04", "AdjC": 2000}], "pagination_key": "abc"}),
            FakeResponse(200, {"data": [{"Date": "2024-01-05", "AdjC": 2010}]}),
        ]
    )
    client = JQuantsClient("key123", session=session)
    rows = client.get_all("/equities/bars/daily", {"code": "1605", "from": "20240101"})
    assert [r["Date"] for r in rows] == ["2024-01-04", "2024-01-05"]
    assert session.calls[0]["url"] == "https://api.jquants.com/v2/equities/bars/daily"
    assert session.calls[0]["headers"]["x-api-key"] == "key123"
    assert "pagination_key" not in session.calls[0]["params"]
    assert session.calls[1]["params"]["pagination_key"] == "abc"


def test_out_of_plan_range_is_clipped():
    msg = "Your subscription covers the following dates: 2021-10-01 ~ 2026-09-29."
    session = FakeSession(
        [
            FakeResponse(400, {"message": msg}),
            FakeResponse(200, {"data": [{"Date": "2021-10-01", "C": "2100", "AdjC": "2100", "AdjFactor": "1"}]}),
        ]
    )
    client = JQuantsClient("k", session=session)
    df = client.daily_bars("1605", date(2008, 5, 7), date(2026, 9, 29))
    assert session.calls[1]["params"]["from"] == "20211001"
    assert session.calls[1]["params"]["to"] == "20260929"
    assert df["AdjC"].iloc[0] == 2100.0


def test_error_without_window_raises_with_hint():
    session = FakeSession([FakeResponse(403, {"message": "forbidden"})])
    client = JQuantsClient("k", session=session)
    with pytest.raises(JQuantsError, match="--start"):
        client.daily_bars("1605", date(2008, 5, 7), date(2026, 9, 29))


def test_auto_range_falls_back_to_shorter_windows():
    session = FakeSession(
        [
            FakeResponse(400, {"message": "not available"}),
            FakeResponse(400, {"message": "not available"}),
            FakeResponse(200, {"data": [{"Date": "2022-01-04", "C": 1000, "AdjC": 1000, "AdjFactor": 1}]}),
        ]
    )
    client = JQuantsClient("k", session=session)
    df = client.daily_bars_auto("1605", end=date(2026, 9, 29))
    assert len(df) == 1
    assert len(session.calls) == 3


REAL_V2_MESSAGE = (
    "Your subscription covers the following dates: 2016-09-29 ~ . "
    "If you want more data, please check other plans:https://jpx-jquants.com/#dataset"
)


def test_subscription_window_parsing():
    assert subscription_window("covers 2021-10-01 ~ 2026-09-29") == (date(2021, 10, 1), date(2026, 9, 29))
    assert subscription_window(REAL_V2_MESSAGE) == (date(2016, 9, 29), None)
    assert subscription_window("no dates here") is None


def test_open_ended_window_is_clipped_to_requested_end():
    session = FakeSession(
        [
            FakeResponse(400, {"message": REAL_V2_MESSAGE}),
            FakeResponse(200, {"data": [{"Date": "2016-09-29", "C": 1000, "AdjC": 1000, "AdjFactor": 1}]}),
        ]
    )
    client = JQuantsClient("k", session=session)
    df = client.daily_bars_auto("1605", end=date(2026, 9, 29))
    assert len(df) == 1
    assert session.calls[1]["params"]["from"] == "20160929"
    assert session.calls[1]["params"]["to"] == "20260929"


def test_bars_to_frame_parses_and_sorts():
    df = bars_to_frame(
        [
            {"Date": "2024-01-05", "Code": "16050", "C": "2010.5", "AdjC": "2010.5", "AdjFactor": "1.0", "Vo": "10"},
            {"Date": "2024-01-04", "Code": "16050", "C": None, "AdjC": None, "AdjFactor": 1.0, "Vo": None},
        ]
    )
    assert list(df["Date"].dt.strftime("%Y-%m-%d")) == ["2024-01-04", "2024-01-05"]
    assert df["AdjC"].iloc[1] == pytest.approx(2010.5)
    assert df["AdjC"].isna().iloc[0]
