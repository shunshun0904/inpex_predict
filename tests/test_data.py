import numpy as np
import pandas as pd
import pytest

from inpex_predict.data.dataset import align_ny_to_tokyo, build_dataset, last_trading_day_per_period
from inpex_predict.data.fundamentals import disclosure_values, point_in_time_fundamentals
from inpex_predict.data.market import parse_series_csv


def test_parse_fred_csv_both_header_styles():
    new = "observation_date,DCOILBRENTEU\n2024-01-02,75.89\n2024-01-03,.\n2024-01-04,77.10\n"
    old = "DATE,DEXJPUS\n2024-01-02,141.9\n2024-01-03,\n"
    s1 = parse_series_csv(new, "oil")
    s2 = parse_series_csv(old, "usdjpy")
    assert list(s1.index.strftime("%Y-%m-%d")) == ["2024-01-02", "2024-01-04"]
    assert s1.iloc[-1] == pytest.approx(77.10)
    assert len(s2) == 1


def test_alignment_uses_only_earlier_new_york_dates():
    ny = pd.Series([10.0, 11.0, 12.0], index=pd.to_datetime(["2024-01-08", "2024-01-09", "2024-01-10"]))
    tokyo = pd.to_datetime(["2024-01-09", "2024-01-10", "2024-01-11", "2024-01-25"])
    aligned = align_ny_to_tokyo(tokyo, ny, max_stale_days=7)
    # Tokyo 9th sees New York 8th, never the same-day New York value
    assert aligned.iloc[0] == 10.0
    assert aligned.iloc[1] == 11.0
    assert aligned.iloc[2] == 12.0
    assert np.isnan(aligned.iloc[3])  # stale by more than 7 days


def _lagging_inputs(oil_until: str):
    days = pd.bdate_range("2026-08-31", "2026-09-30")
    prices = pd.DataFrame({"Date": days, "AdjC": np.linspace(3000, 3100, len(days))})
    ny = pd.bdate_range("2026-08-28", "2026-09-29")
    oil = pd.Series(np.linspace(70, 80, len(ny)), index=ny)
    usdjpy = pd.Series(np.linspace(150, 155, len(ny)), index=ny)
    return prices, oil[oil.index <= pd.Timestamp(oil_until)], usdjpy


def test_latest_close_is_kept_while_oil_publication_lags():
    # EIA publishes once a week: on Wed 30 Sep the latest Brent is Tue 22 Sep (8 days old)
    prices, oil, usdjpy = _lagging_inputs("2026-09-22")
    table = build_dataset(prices, oil, usdjpy, freq="W")
    assert table.index[-1] == pd.Timestamp("2026-09-30")
    assert table["oil"].iloc[-1] == pytest.approx(oil.iloc[-1])


def test_week_is_represented_by_its_last_complete_day():
    # oil 18 Sep is 10 days old on Mon 28 Sep but too old for 29-30 Sep: the week ends on the 28th
    prices, oil, usdjpy = _lagging_inputs("2026-09-18")
    table = build_dataset(prices, oil, usdjpy, freq="W")
    assert table.index[-1] == pd.Timestamp("2026-09-28")
    assert table.index[-2] == pd.Timestamp("2026-09-25")


def test_last_trading_day_per_period():
    days = pd.to_datetime(["2024-01-04", "2024-01-05", "2024-01-09", "2024-01-12", "2024-02-01"])
    assert list(last_trading_day_per_period(days, "W").strftime("%m-%d")) == ["01-05", "01-12", "02-01"]
    assert list(last_trading_day_per_period(days, "M").strftime("%m-%d")) == ["01-12", "02-01"]


def _fins():
    return pd.DataFrame(
        [
            # full-year report: BPS reported, next-year forecast in NxFEPS
            {"DiscDate": "2024-02-13", "DiscTime": "15:00:00", "CurPerType": "FY", "BPS": "2000", "FEPS": "",
             "NxFEPS": "180", "TA": "", "EqAR": "", "ShOutFY": "", "TrShFY": ""},
            # quarterly report: BPS derived from total assets x equity ratio / shares, forecast in FEPS
            {"DiscDate": "2024-05-10", "DiscTime": "15:00:00", "CurPerType": "1Q", "BPS": "", "FEPS": "190",
             "NxFEPS": "", "TA": "5000000", "EqAR": "0.5", "ShOutFY": "1200", "TrShFY": "200"},
            # forecast revision
            {"DiscDate": "2024-06-03", "DiscTime": "15:00:00", "CurPerType": "FY", "BPS": "", "FEPS": "200",
             "NxFEPS": "", "TA": "", "EqAR": "", "ShOutFY": "", "TrShFY": ""},
        ]
    ).assign(DiscDate=lambda d: pd.to_datetime(d["DiscDate"]))


def test_disclosure_values_rules():
    v = disclosure_values(_fins())
    assert v["bps"].tolist()[:2] == [2000.0, 2500.0]  # 5,000,000 * 0.5 / (1200 - 200)
    assert v["fwd_eps"].tolist() == [180.0, 190.0, 200.0]


def test_point_in_time_and_split_adjustment():
    days = pd.bdate_range("2024-02-01", "2024-06-28")
    adj = pd.Series(1.0, index=days)
    adj.loc[pd.Timestamp("2024-04-01")] = 0.5  # 1:2 split effective 2024-04-01
    f = point_in_time_fundamentals(_fins(), days, adj)
    # nothing known before the day after the first disclosure
    assert np.isnan(f.loc["2024-02-13", "bps"])
    # FY values published before the split are halved to the split-adjusted basis
    assert f.loc["2024-02-14", "bps"] == pytest.approx(1000.0)
    assert f.loc["2024-02-14", "fwd_eps"] == pytest.approx(90.0)
    # after the split no adjustment
    assert f.loc["2024-05-13", "bps"] == pytest.approx(2500.0)
    assert f.loc["2024-06-04", "fwd_eps"] == pytest.approx(200.0)
    assert f.loc["2024-06-03", "fwd_eps"] == pytest.approx(190.0)


def test_build_dataset_recovers_synthetic_bps(synthetic_raw):
    raw = synthetic_raw
    table = build_dataset(raw.prices, raw.oil, raw.usdjpy, raw.fins, freq="W")
    truth = np.exp(raw.truth["log_bps"].reindex(table.index))
    ok = table["bps"].notna()
    assert ok.sum() > 100
    rel = (table.loc[ok, "bps"] / truth[ok] - 1).abs()
    assert rel.max() < 1e-4
    # weekly rows are Tokyo trading days and drivers are present
    assert table[["log_oil", "log_usdjpy", "log_price"]].notna().all().all()
    assert table.index.is_monotonic_increasing


def test_forward_eps_falls_back_to_next_year_forecast():
    fins = pd.DataFrame(
        [{"DiscDate": "2025-02-13", "CurPerType": "Annual", "FEPS": "", "NxFEPS": "210", "BPS": "2100"}]
    ).assign(DiscDate=lambda d: pd.to_datetime(d["DiscDate"]))
    assert disclosure_values(fins)["fwd_eps"].tolist() == [210.0]
