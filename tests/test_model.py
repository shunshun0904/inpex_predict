import numpy as np
import pytest

from inpex_predict.model import (
    ModelSpec,
    fit_model,
    half_life_interval,
    observation_moments,
    phi_for_half_life,
    profile_phi,
    propagate,
    scenario_from_artifact,
)


@pytest.mark.parametrize(
    "spec",
    [
        ModelSpec("none", True),
        ModelSpec("bps", False, level="const"),
        ModelSpec("eps", True, ar=False, noise=True),
    ],
)
def test_spec_name_round_trip(spec):
    assert ModelSpec.from_name(spec.name) == spec


def test_parameter_recovery(weekly_table):
    fitted = fit_model(weekly_table, ModelSpec("none", tvp=False), n_starts=3)
    assert fitted.converged
    assert fitted.phi == pytest.approx(0.8, abs=0.1)
    assert np.sqrt(fitted.params["sigma2.dev"]) == pytest.approx(0.04, rel=0.3)
    betas = fitted.states(smoothed=True).iloc[-1]
    assert betas["beta_oil"] == pytest.approx(0.4, abs=0.08)
    assert betas["beta_usdjpy"] == pytest.approx(0.9, abs=0.25)
    assert fitted.half_life == pytest.approx(np.log(0.5) / np.log(fitted.phi))


def test_constant_level_has_no_level_parameter(weekly_table):
    fitted = fit_model(weekly_table, ModelSpec("none", tvp=False, level="const"), n_starts=2)
    assert "sigma2.level" not in fitted.params.index
    T, Q = fitted.matrices()
    assert Q[0, 0] == 0.0


def test_observation_moments_match_monte_carlo():
    rng = np.random.default_rng(0)
    m = np.array([0.1, 0.4, 0.9, 0.02])
    A = rng.normal(size=(4, 4)) * 0.05
    P = A @ A.T + np.eye(4) * 1e-4
    z = np.array([1.0, 0.2, -0.1, 1.0])
    z_cov = np.zeros((4, 4))
    z_cov[1:3, 1:3] = [[0.01, 0.002], [0.002, 0.004]]
    mean, var = observation_moments(m, P, z, z_cov, intercept=7.0, obs_var=1e-4)
    n = 400_000
    s = rng.multivariate_normal(m, P, size=n)
    zz = np.tile(z, (n, 1))
    zz[:, 1:3] += rng.multivariate_normal([0, 0], z_cov[1:3, 1:3], size=n)
    y = 7.0 + np.sum(zz * s, axis=1) + rng.normal(0, 1e-2, n)
    assert mean == pytest.approx(y.mean(), abs=2e-3)
    assert var == pytest.approx(y.var(), rel=0.02)


def test_propagate_ar_decay():
    T = np.diag([1.0, 0.5])
    Q = np.diag([0.0, 1.0])
    m, P = propagate(np.array([2.0, 4.0]), np.zeros((2, 2)), T, Q, 3)
    assert m.tolist() == [2.0, 0.5]
    assert P[1, 1] == pytest.approx(1 + 0.25 + 0.0625)


def test_forecast_h0_reproduces_last_price_and_decays(weekly_table):
    fitted = fit_model(weekly_table, ModelSpec("none", tvp=False), n_starts=2)
    fc = fitted.forecast([0, 1, 4, 13])
    assert fc.loc[0, "expected_log"] == pytest.approx(weekly_table["log_price"].iloc[-1], abs=1e-6)
    # the expected log price moves from the price towards the fair value
    gap = (fc["expected_log"] - fc["fair_value_log"]).abs().to_numpy()
    assert np.all(np.diff(gap) <= 1e-12)
    # uncertainty grows with the horizon
    assert np.all(np.diff(fc["expected_log_sd"].to_numpy()) > 0)


def test_artifact_scenario_matches_fitted_model(weekly_table):
    fitted = fit_model(weekly_table, ModelSpec("none", tvp=True), n_starts=2)
    artifact = fitted.to_artifact()
    row = scenario_from_artifact(artifact, oil=80.0, usdjpy=150.0, horizon=4)
    direct = fitted.forecast([4], x_log=[np.log(80.0), np.log(150.0)]).iloc[0]
    assert row["fair_value"] == pytest.approx(direct["fair_value"])
    assert row["expected_hi90"] == pytest.approx(direct["expected_hi90"])
    with pytest.raises(ValueError):
        scenario_from_artifact(artifact, oil=80.0, usdjpy=150.0, anchor_value=2000.0)


def test_scenario_grid_is_monotone_in_positive_elasticities(weekly_table):
    fitted = fit_model(weekly_table, ModelSpec("none", tvp=False), n_starts=2)
    grid = fitted.scenario_grid([60, 80, 100], [130, 150])
    pivot = grid.pivot(index="oil", columns="usdjpy", values="fair_value")
    assert np.all(np.diff(pivot.to_numpy(), axis=0) > 0)
    assert np.all(np.diff(pivot.to_numpy(), axis=1) > 0)


def test_phi_for_half_life():
    assert phi_for_half_life(1.0, 52) ** 52 == pytest.approx(0.5)


def test_half_life_interval_covers_truth(weekly_table):
    fitted = fit_model(weekly_table, ModelSpec("none", tvp=False), n_starts=4)
    profile = profile_phi(fitted)
    low, high, low_open, high_open = half_life_interval(profile)
    true_half_life = np.log(0.5) / np.log(0.8)
    assert low < true_half_life < high
    assert not low_open and not high_open
    assert low <= fitted.half_life <= high
    T, _ = fitted.matrices()
    assert T[-1, -1] == pytest.approx(fitted.phi)  # profiling leaves the fitted model untouched


def test_phi_is_capped_by_the_maximum_half_life():
    from inpex_predict.model import DynamicFairValueModel

    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 2)).cumsum(axis=0)
    model = DynamicFairValueModel(rng.normal(size=50), X, phi_max=0.9)
    i = model.param_names.index("phi")
    unconstrained = np.zeros(len(model.param_names))
    unconstrained[i] = 1e6
    assert model.transform_params(unconstrained)[i] < 0.9
    constrained = model.start_params.copy()
    constrained[i] = 0.85
    roundtrip = model.transform_params(model.untransform_params(constrained))
    assert roundtrip[i] == pytest.approx(0.85)


def test_random_walk_price_leaves_constant_level_fair_value_unidentified():
    import pandas as pd

    from inpex_predict.model import MAX_HALF_LIFE_YEARS, periods_per_year

    rng = np.random.default_rng(4)
    n = 520
    lo = np.log(70) + np.cumsum(rng.normal(0, 0.045, n))
    lf = np.log(120) + np.cumsum(rng.normal(0, 0.013, n))
    y = np.log(2000) + np.cumsum(rng.normal(0, 0.03, n)) + 0.4 * (lo - lo.mean()) + 0.8 * (lf - lf.mean())
    idx = pd.date_range("2016-01-08", periods=n, freq="W-FRI")
    table = pd.DataFrame({"log_price": y, "log_oil": lo, "log_usdjpy": lf, "price": np.exp(y)}, index=idx)
    fitted = fit_model(table, ModelSpec("none", tvp=False, level="const"), n_starts=4)
    phi_cap = phi_for_half_life(MAX_HALF_LIFE_YEARS, periods_per_year(idx))
    assert fitted.phi <= phi_cap + 1e-12
    assert not fitted.fair_value_identified
    # the random-walk level version of the same data is identified
    assert fit_model(table, ModelSpec("none", tvp=False), n_starts=4).fair_value_identified
