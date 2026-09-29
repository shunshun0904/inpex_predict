import numpy as np
import pandas as pd
import pytest

from inpex_predict.backtest import (
    BacktestConfig,
    backtest_baselines,
    backtest_model,
    diebold_mariano,
    refit_points,
    score,
    select_model,
)
from inpex_predict.model import ModelSpec

from .conftest import model_consistent_weekly


def test_refit_points():
    assert refit_points(100, 40, 20) == [39, 59, 79]
    with pytest.raises(ValueError):
        refit_points(30, 40, 10)


def test_no_look_ahead():
    table = model_consistent_weekly(n=260, seed=5)
    cfg = BacktestConfig(min_train=120, refit_every=40, horizons=(1, 4))
    spec = ModelSpec("none", tvp=False)
    base = backtest_model(table, spec, cfg)
    changed = table.copy()
    cut = changed.index[220]
    changed.loc[changed.index >= cut, "log_price"] += 0.5
    alt = backtest_model(changed, spec, cfg)
    early = base["target"] < cut
    early_alt = alt["target"] < cut
    pd.testing.assert_frame_equal(
        base[early].reset_index(drop=True), alt[early_alt].reset_index(drop=True), check_exact=False, rtol=1e-8
    )


def test_diebold_mariano_sign():
    rng = np.random.default_rng(1)
    e_model = rng.normal(0, 1.0, 300)
    e_bench = rng.normal(0, 1.5, 300)
    stat, p = diebold_mariano(e_bench, e_model, h=1)
    assert stat > 0 and p < 0.01


def test_mean_reversion_beats_random_walk_on_model_data():
    # strong mean reversion and a long sample, so the gain over the random walk is clear
    table = model_consistent_weekly(n=1000, seed=2, phi=0.7, sd_dev=0.05)
    cfg = BacktestConfig(min_train=300, refit_every=100, horizons=(4, 13))
    preds = pd.concat([backtest_baselines(table, cfg), backtest_model(table, ModelSpec("none", tvp=False), cfg)])
    metrics = score(preds)
    fc = metrics[(metrics["kind"] == "forecast") & (metrics["model"] == "none-static")].set_index("h")
    assert (fc["rmse_vs_rw"] < 0.97).all()
    assert fc["cover90"].between(0.8, 0.98).all()
    now = metrics[(metrics["kind"] == "nowcast") & (metrics["model"] == "none-static")].iloc[0]
    assert now["rmse_vs_rw"] < 0.95
    assert select_model(metrics, "forecast_rmse") == "none-static"


def test_select_model_respects_candidates():
    metrics = pd.DataFrame(
        {
            "kind": ["nowcast"] * 3,
            "h": [1, 1, 1],
            "model": ["a-tvp", "b-tvp", "rw"],
            "lps": [2.0, 1.5, 1.0],
            "rmse_vs_rw": [0.8, 0.9, 1.0],
        }
    )
    assert select_model(metrics, "nowcast_lps") == "a-tvp"
    assert select_model(metrics, "nowcast_lps", candidates=["b-tvp"]) == "b-tvp"
