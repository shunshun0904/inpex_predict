import json

import numpy as np
import pytest

from inpex_predict.dashboard import MAX_BYTES, dashboard_data, write_dashboard_data
from inpex_predict.model import predictive_table
from inpex_predict.pipeline import run_pipeline


@pytest.fixture(scope="module")
def result(synthetic_raw):
    return run_pipeline(synthetic_raw, freq="W", anchors=("none", "bps"), beta="static", horizons=(1, 4))


def test_document_is_compact_json_without_nan(result, tmp_path):
    path = write_dashboard_data(result, tmp_path)
    text = path.read_text(encoding="utf-8")
    assert len(text.encode("utf-8")) < MAX_BYTES
    doc = json.loads(text)  # would fail on NaN / Infinity
    assert doc["schema"] == 1 and doc["selected"] == result.selected
    n = len(result.table)
    assert doc["n"] == n
    assert all(len(v) == n for v in doc["series"].values())
    assert doc["series"]["date"][-1] == str(result.table.index[-1].date())
    assert set(doc["market_last"]) >= {"oil", "oil_date", "usdjpy", "usdjpy_date"}
    assert doc["horizons"] == [1, 4]
    fc = doc["forecast"][result.selected]
    assert fc["h"] == [0, 1, 2, 3, 4] and len(fc["med"]) == 5
    assert {r["kind"] for r in doc["metrics"]} == {"nowcast", "forecast"}
    assert doc["valuation"] and doc["valuation"][0]["year"] == result.table.index[0].year
    rev = doc["reversion"]
    assert rev["model"] == result.selected
    assert len(rev["points"]["dev"]) == len(rev["points"]["ret"]) == rev["n"]
    assert len(rev["bins"]) == 10 and 0 <= rev["toward"] <= 1
    assert rev["range"][0] >= str(result.table.index[0].date())


def test_document_without_the_daily_check(synthetic_raw):
    result = run_pipeline(synthetic_raw, freq="W", anchors=("none",), beta="static", level="rw", horizons=(1,), reversion=False)
    assert dashboard_data(result)["reversion"] is None


def test_scenario_block_reproduces_the_model(result):
    doc = dashboard_data(result)
    sc = doc["models"][result.selected]["scenario"]
    k = sc["k"]
    fitted = result.best
    x_log = [np.log(85.0), np.log(145.0)]
    for h in (0, 4):
        expected = fitted.forecast([h], x_log=x_log).iloc[0]
        got = predictive_table(
            sc["m"],
            np.reshape(sc["P"], (k, k)),
            np.reshape(sc["T"], (k, k)),
            np.reshape(sc["Q"], (k, k)),
            [h],
            x_last=sc["x_last"],
            x_center=sc["xc"],
            x_cov=np.reshape(sc["xcov"], (2, 2)),
            anchor=sc["a"],
            obs_var=sc["obs_var"],
            has_dev=sc["ar"],
            x_log=x_log,
        ).iloc[0]
        for col in ("fair_value", "fair_value_lo90", "expected", "expected_hi90"):
            assert got[col] == pytest.approx(expected[col], rel=1e-12)


def test_long_run_model_is_added_for_a_random_walk_level_selection(result):
    rw = [n for n, f in result.fitted.items() if f.spec.level == "rw" and f.fair_value_identified]
    const = [n for n, f in result.fitted.items() if f.spec.level == "const" and f.fair_value_identified]
    if not rw or not const:
        pytest.skip("needs an identified model of each level type")
    selected = result.selected
    try:
        result.selected = rw[0]
        doc = dashboard_data(result)
    finally:
        result.selected = selected
    assert doc["longrun"] in const
    assert "scenario" in doc["models"][doc["longrun"]]
    assert set(doc["forecast"]) == {rw[0], doc["longrun"]}
    lr = result.fitted[doc["longrun"]].fair_value(smoothed=False)["fair_value"].to_numpy()
    got = np.array([np.nan if v is None else v for v in doc["series"]["lr_fv"]])
    assert np.allclose(got, lr, rtol=1e-3, equal_nan=True)
