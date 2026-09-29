import numpy as np
import pandas as pd
import pytest


def model_consistent_weekly(n=600, seed=0, phi=0.8, sd_dev=0.04, sd_level=0.01, betas=(0.4, 0.9)):
    """Weekly table generated exactly by the none-anchor, constant-beta model."""
    rng = np.random.default_rng(seed)
    lo = np.log(70) + np.cumsum(rng.normal(0, 0.045, n))
    lf = np.log(120) + np.cumsum(rng.normal(0, 0.013, n))
    mu = np.log(1500) + np.cumsum(rng.normal(0, sd_level, n))
    c = np.zeros(n)
    c[0] = rng.normal(0, sd_dev / np.sqrt(1 - phi**2))
    for t in range(1, n):
        c[t] = phi * c[t - 1] + rng.normal(0, sd_dev)
    y = mu + betas[0] * (lo - lo.mean()) + betas[1] * (lf - lf.mean()) + c
    idx = pd.date_range("2010-01-08", periods=n, freq="W-FRI")
    return pd.DataFrame({"log_price": y, "log_oil": lo, "log_usdjpy": lf, "price": np.exp(y)}, index=idx)


@pytest.fixture(scope="session")
def weekly_table():
    return model_consistent_weekly()


@pytest.fixture(scope="session")
def synthetic_raw():
    from inpex_predict.data.synthetic import generate

    return generate(seed=3, years=5.0)
