import numpy as np
import pandas as pd
import pytest

from inpex_predict.config import LOG_PRICE
from inpex_predict.model import ModelSpec
from inpex_predict.reversion import daily_table, realtime_deviation, summarize, wilson


def _frame(k: float, n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Daily log prices whose next-day change is -k times today's deviation plus noise."""
    rng = np.random.default_rng(seed)
    dev = np.zeros(n)
    for t in range(1, n):
        dev[t] = 0.97 * dev[t - 1] + rng.normal(0, 0.01)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = y[t - 1] - k * dev[t - 1] + rng.normal(0, 0.015)
    idx = pd.bdate_range("2012-01-02", periods=n)
    return pd.DataFrame({LOG_PRICE: y, "deviation_log": dev, "log_fair_value": y - dev}, index=idx)


def test_wilson_interval():
    lo, hi = wilson(60, 100)
    assert lo < 0.6 < hi
    assert lo == pytest.approx(0.502, abs=1e-3) and hi == pytest.approx(0.691, abs=1e-3)


def test_summary_detects_a_move_toward_the_fair_value():
    out = summarize(_frame(k=0.5))
    assert out["toward"] > 0.55 and out["binom_p"] < 0.01
    h1 = next(s for s in out["slopes"] if s["h"] == 1)
    assert h1["b"] < 0 and h1["p"] < 0.01
    big_below = next(b for b in out["bins"] if b["side"] == "below" and b["level"] == 5)
    big_above = next(b for b in out["bins"] if b["side"] == "above" and b["level"] == 5)
    assert big_below["toward"] > 0.6 and big_above["toward"] > 0.6
    assert out["paths"]["below"][-1] > out["paths"]["all"][-1] > out["paths"]["above"][-1]
    t = out["table"]
    assert t["below_up"] / (t["below_up"] + t["below_down"]) > t["above_up"] / (t["above_up"] + t["above_down"])


def test_summary_without_reversion_is_not_significant():
    out = summarize(_frame(k=0.0, seed=1))
    assert out["toward_ci"][0] < 0.5 < out["toward_ci"][1]
    assert [b["side"] for b in out["bins"]] == ["below"] * 5 + ["above"] * 5
    assert [b["level"] for b in out["bins"]] == [5, 4, 3, 2, 1, 1, 2, 3, 4, 5]
    assert sum(b["n"] for b in out["bins"]) == out["n"] - 1  # the first day has a deviation of exactly 0
    assert len(out["points"]["dev"]) == len(out["points"]["ret"]) == out["n"]
    assert len(out["paths"]["h"]) == len(out["paths"]["below"]) == 20


def test_realtime_deviation_does_not_look_ahead(synthetic_raw):
    table = daily_table(synthetic_raw, anchor="none")
    spec = ModelSpec(anchor="none", tvp=False, level="rw")
    full = realtime_deviation(table, spec, min_train=300, refit_every=126)
    cut = realtime_deviation(table.iloc[:700], spec, min_train=300, refit_every=126)
    assert full.index[0] == table.index[299]
    common = cut.index
    assert np.allclose(full.loc[common, "deviation_log"], cut["deviation_log"], atol=1e-8, equal_nan=True)
