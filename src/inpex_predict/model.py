r"""Dynamic fair-value model of the INPEX share price (linear Gaussian state-space model).

Observation (log price)::

    y_t = a_t + mu_t + sum_k beta_{k,t} * (x_{k,t} - xbar_k) + c_t + e_t

* ``a_t``   anchor, a known offset: 0, log BPS or log forecast EPS. With the BPS anchor
            the rest of the equation explains log PBR, with the EPS anchor log forward PER.
* ``x``     log Brent (USD/bbl) and log USD/JPY, centred at ``xbar``.
* ``mu_t``  valuation level: the fair log price / PBR / PER at average oil and FX; a random
            walk (``level="rw"``) or a constant (``level="const"``, i.e. the price reverts to a
            fixed relation with the anchor, oil and FX).
* ``beta``  elasticities of the fair value to oil and FX; random walks (``tvp=True``)
            or constants (``tvp=False``).
* ``c_t``   deviation from fair value, AR(1): ``c_t = phi * c_{t-1} + kappa_t`` (``ar=True``).
* ``e_t``   optional white measurement noise (``noise=True``).

Fair value = ``a_t + mu_t + beta_t' (x_t - xbar)``; price minus fair value is the deviation.
Parameters (innovation variances and ``phi``) are estimated by maximum likelihood with the
Kalman filter, using an exact diffuse prior for ``mu`` and ``beta`` and the stationary
distribution for ``c``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.initialization import Initialization
from statsmodels.tsa.statespace.mlemodel import MLEModel
from statsmodels.tsa.statespace.tools import (
    constrain_stationary_univariate,
    unconstrain_stationary_univariate,
)

from .config import LOG_PRICE
from .data.dataset import ANCHOR_COLS, X_COLS

X_LABELS = {"log_oil": "oil", "log_usdjpy": "usdjpy"}
# half-lives (years) of the deviation used as starting values, most plausible first
START_HALF_LIVES_YEARS = (0.25, 0.08, 1.0, 0.02)
# half-lives (years) at which the profile likelihood of phi is evaluated
PROFILE_HALF_LIVES_YEARS = (0.01, 0.02, 0.04, 0.08, 0.15, 0.25, 0.5, 1.0, 2.0, 5.0)
# a deviation from fair value with an unconditional s.d. below 1% (log) is treated as absent
MIN_DEVIATION_SD = 0.01
# upper bound of the deviation's half-life in estimation (phi < 1 keeps the model identified)
MAX_HALF_LIFE_YEARS = 5.0
# a deviation this persistent does not revert in any useful sense: the fair value is not identified
UNIDENTIFIED_HALF_LIFE_YEARS = 2.5


@dataclass(frozen=True)
class ModelSpec:
    anchor: str = "none"  # none | bps | eps
    tvp: bool = True  # time-varying elasticities
    level: str = "rw"  # rw: random-walk valuation level | const: constant level
    ar: bool = True  # mean-reverting deviation
    noise: bool = False  # measurement noise

    def __post_init__(self):
        if self.anchor not in ("none", "bps", "eps"):
            raise ValueError(f"unknown anchor {self.anchor!r}")
        if self.level not in ("rw", "const"):
            raise ValueError(f"unknown level {self.level!r}")

    @property
    def name(self) -> str:
        name = f"{self.anchor}-{'tvp' if self.tvp else 'static'}"
        if self.level == "const":
            name += "-constlevel"
        if not self.ar:
            name += "-noar"
        if self.noise:
            name += "-noise"
        return name

    @classmethod
    def from_name(cls, name: str) -> "ModelSpec":
        parts = name.split("-")
        return cls(
            anchor=parts[0],
            tvp=parts[1] == "tvp",
            level="const" if "constlevel" in parts else "rw",
            ar="noar" not in parts,
            noise="noise" in parts,
        )


class DynamicFairValueModel(MLEModel):
    """statsmodels implementation of the model described in the module docstring."""

    def __init__(
        self,
        endog,
        exog,
        anchor=None,
        *,
        tvp=True,
        level_rw=True,
        ar=True,
        noise=False,
        x_center=None,
        phi_max: float = 0.9999,
    ):
        exog = np.asarray(exog, dtype=float)
        if exog.ndim == 1:
            exog = exog[:, None]
        endog = np.asarray(endog, dtype=float)
        nobs, k_x = exog.shape
        if not np.all(np.isfinite(exog)):
            raise ValueError("exog must not contain missing values")
        self.k_x, self.tvp, self.level_rw, self.ar, self.noise = k_x, tvp, level_rw, ar, noise
        self.phi_max = float(min(max(phi_max, 0.5), 0.999999))
        k_states = 1 + k_x + (1 if ar else 0)
        super().__init__(endog, k_states=k_states)

        self.x_center = np.nanmean(exog, axis=0) if x_center is None else np.asarray(x_center, dtype=float)
        design = np.zeros((1, k_states, nobs))
        design[0, 0, :] = 1.0
        design[0, 1 : 1 + k_x, :] = (exog - self.x_center).T
        if ar:
            design[0, -1, :] = 1.0
        self["design"] = design
        if anchor is not None:
            self["obs_intercept"] = np.asarray(anchor, dtype=float)[None, :]
        self["transition"] = np.eye(k_states)
        self["selection"] = np.eye(k_states)

        init = Initialization(k_states)
        init.set((0, 1 + k_x), "diffuse")
        if ar:
            init.set((1 + k_x, k_states), "stationary")
        self.ssm.initialization = init

        names = ["sigma2.level"] if level_rw else []
        if tvp:
            names += [f"sigma2.beta.{i}" for i in range(k_x)]
        if ar:
            names += ["phi", "sigma2.dev"]
        if noise:
            names += ["sigma2.noise"]
        if not names:
            raise ValueError("the model has no free parameter: enable level_rw, tvp, ar or noise")
        self._param_names = names
        self._phi_index = names.index("phi") if ar else None

    @property
    def param_names(self):
        return list(self._param_names)

    @property
    def start_params(self):
        y = self.endog[:, 0]
        dy = np.diff(y[np.isfinite(y)])
        v = float(np.var(dy)) if dy.size > 1 else 1e-3
        v = max(v, 1e-8)
        params = [0.5 * v] if self.level_rw else []
        if self.tvp:
            params += [1e-3 * v] * self.k_x
        if self.ar:
            # without a random-walk level the deviation carries the persistent part
            params += [0.8, 0.3 * v] if self.level_rw else [0.95, 0.8 * v]
        if self.noise:
            params += [0.05 * v]
        return np.array(params)

    def transform_params(self, unconstrained):
        unconstrained = np.asarray(unconstrained)
        constrained = unconstrained**2
        if self._phi_index is not None:
            i = self._phi_index
            constrained[i] = self.phi_max * constrain_stationary_univariate(unconstrained[i : i + 1])[0]
        return constrained

    def untransform_params(self, constrained):
        constrained = np.asarray(constrained)
        unconstrained = np.sqrt(np.abs(constrained))
        if self._phi_index is not None:
            i = self._phi_index
            scaled = np.clip(constrained[i : i + 1] / self.phi_max, -0.999999, 0.999999)
            unconstrained[i] = unconstrain_stationary_univariate(scaled)[0]
        return unconstrained

    def update(self, params, **kwargs):
        params = super().update(params, **kwargs)
        k = self.k_x
        q = np.zeros(self.k_states, dtype=params.dtype)
        j = 0
        if self.level_rw:
            q[0] = params[j]
            j += 1
        if self.tvp:
            q[1 : 1 + k] = params[j : j + k]
            j += k
        if self.ar:
            self["transition", self.k_states - 1, self.k_states - 1] = params[j]
            q[-1] = params[j + 1]
            j += 2
        self["state_cov"] = np.diag(q)
        self["obs_cov", 0, 0] = params[j] if self.noise else 0.0


# ---------------------------------------------------------------------------------------------
# helpers for building the model from the modelling table
# ---------------------------------------------------------------------------------------------
def model_arrays(table: pd.DataFrame, anchor: str, x_cols=X_COLS):
    """(y, X, a, valid): log price with anchor gaps set to NaN, drivers, anchor offset, validity mask."""
    y = table[LOG_PRICE].to_numpy(dtype=float).copy()
    X = table[list(x_cols)].to_numpy(dtype=float)
    if anchor == "none":
        a = np.zeros(len(table))
        valid = np.isfinite(y)
    else:
        raw = table[ANCHOR_COLS[anchor]]
        valid = np.isfinite(raw.to_numpy(dtype=float)) & np.isfinite(y)
        a = raw.ffill().bfill().to_numpy(dtype=float)
        y[~valid] = np.nan
    return y, X, a, valid


def diff_cov(X: np.ndarray) -> np.ndarray:
    """Per-period covariance of the driver changes (used for forecasts with unknown drivers)."""
    dx = np.diff(X, axis=0)
    dx = dx[np.all(np.isfinite(dx), axis=1)]
    if len(dx) < 3:
        return np.zeros((X.shape[1], X.shape[1]))
    return np.atleast_2d(np.cov(dx, rowvar=False))


def propagate(m: np.ndarray, P: np.ndarray, T: np.ndarray, Q: np.ndarray, h: int):
    """h-step state prediction: s_{t+h} ~ N(T^h m, T^h P T^h' + sum_j T^j Q T^j')."""
    for _ in range(h):
        m = T @ m
        P = T @ P @ T.T + Q
    return m, P


def observation_moments(m, P, z, z_cov=None, intercept=0.0, obs_var=0.0):
    """Mean and variance of intercept + z's + e with s ~ N(m, P) and an independent random z.

    ``z_cov`` is the covariance of z (zero when z is known). The variance is exact:
    Var(z's) = E[z]'P E[z] + tr(P z_cov) + m' z_cov m.
    """
    mean = intercept + z @ m
    var = z @ P @ z + obs_var
    if z_cov is not None:
        var = var + np.trace(P @ z_cov) + m @ z_cov @ m
    return float(mean), float(max(var, 0.0))


def _z_vector(k_states, x_log, x_center, has_dev):
    z = np.zeros(k_states)
    z[0] = 1.0
    z[1 : 1 + len(x_center)] = np.asarray(x_log, dtype=float) - np.asarray(x_center, dtype=float)
    if has_dev:
        z[-1] = 1.0
    return z


def predictive_table(
    m0, P0, T, Q, horizons, *, x_last, x_center, x_cov, anchor, obs_var, has_dev, x_log=None
) -> pd.DataFrame:
    """Predictive distribution of the log price h periods after the state (m0, P0).

    ``x_log=None``: oil and FX follow driftless random walks from ``x_last`` and their
    uncertainty is included. Otherwise ``x_log`` is the assumed log level of the drivers at the
    horizon (scenario). ``fair_value`` excludes the deviation from fair value, ``expected``
    includes its decay ``phi**h * c``. Price quantiles are exp(log quantiles) (log-normal).
    """
    m0, P0, T, Q = (np.asarray(v, dtype=float) for v in (m0, P0, T, Q))
    k = len(m0)
    kx = len(x_center)
    rows = []
    for h in horizons:
        h = int(h)
        m, P = propagate(m0, P0, T, Q, h)
        if x_log is None:
            x_h = np.asarray(x_last, dtype=float)
            z_cov = np.zeros((k, k))
            z_cov[1 : 1 + kx, 1 : 1 + kx] = h * np.asarray(x_cov, dtype=float)
        else:
            x_h, z_cov = np.asarray(x_log, dtype=float), None
        fv_mean, fv_var = observation_moments(m, P, _z_vector(k, x_h, x_center, False), z_cov, anchor)
        ex_mean, ex_var = observation_moments(m, P, _z_vector(k, x_h, x_center, has_dev), z_cov, anchor, obs_var)
        rows.append(
            {
                "h": h,
                "fair_value_log": fv_mean,
                "fair_value_log_sd": np.sqrt(fv_var),
                "expected_log": ex_mean,
                "expected_log_sd": np.sqrt(ex_var),
            }
        )
    out = pd.DataFrame(rows)
    for prefix in ("fair_value", "expected"):
        mu, sd = out[f"{prefix}_log"], out[f"{prefix}_log_sd"]
        out[prefix] = np.exp(mu)
        for q, zq in (("lo90", -1.645), ("lo50", -0.674), ("hi50", 0.674), ("hi90", 1.645)):
            out[f"{prefix}_{q}"] = np.exp(mu + zq * sd)
    return out


def scenario_from_artifact(artifact: dict, oil: float, usdjpy: float, horizon: int = 0, anchor_value=None):
    """Scenario evaluation from a saved model artifact (see ``FittedModel.to_artifact``).

    ``anchor_value`` optionally replaces the last BPS / forecast EPS (in yen per share).
    """
    if artifact["x_cols"] != list(X_COLS):
        raise ValueError("artifact was not estimated on (log_oil, log_usdjpy)")
    spec = ModelSpec.from_name(artifact["spec"])
    if anchor_value is not None and spec.anchor == "none":
        raise ValueError("this model has no anchor (BPS / EPS); anchor_value cannot be used")
    if anchor_value is not None and anchor_value <= 0:
        raise ValueError("anchor_value must be positive")
    anchor = artifact["anchor_log"] if anchor_value is None else float(np.log(anchor_value))
    return predictive_table(
        artifact["state_mean"],
        artifact["state_cov"],
        artifact["transition"],
        artifact["state_innovation_cov"],
        [horizon],
        x_last=artifact["last_x_log"],
        x_center=artifact["x_center"],
        x_cov=artifact["x_cov"],
        anchor=anchor,
        obs_var=artifact["obs_var"],
        has_dev=spec.ar,
        x_log=[np.log(oil), np.log(usdjpy)],
    ).iloc[0]


# ---------------------------------------------------------------------------------------------
# fitted model
# ---------------------------------------------------------------------------------------------
@dataclass
class FittedModel:
    spec: ModelSpec
    table: pd.DataFrame
    x_cols: tuple[str, ...]
    y: np.ndarray
    X: np.ndarray
    anchor: np.ndarray
    valid: np.ndarray
    x_center: np.ndarray
    x_cov: np.ndarray
    model: DynamicFairValueModel
    result: object  # statsmodels MLEResults
    converged: bool = True

    # ---------------------------------------------------------------- parameters
    @property
    def params(self) -> pd.Series:
        return pd.Series(np.asarray(self.result.params), index=self.model.param_names)

    @property
    def phi(self) -> float:
        return float(self.params["phi"]) if self.spec.ar else 0.0

    @property
    def obs_var(self) -> float:
        return float(self.params["sigma2.noise"]) if self.spec.noise else 0.0

    @property
    def half_life(self) -> float:
        """Periods for the deviation from fair value to halve (NaN if not mean reverting)."""
        phi = self.phi
        if not self.spec.ar or not 0 < phi < 1:
            return float("nan")
        return float(np.log(0.5) / np.log(phi))

    @property
    def deviation_sd(self) -> float:
        """Unconditional standard deviation of the deviation c_t."""
        if not self.spec.ar:
            return float(np.sqrt(self.obs_var))
        phi = self.phi
        return float(np.sqrt(self.params["sigma2.dev"] / max(1 - phi**2, 1e-12)))

    @property
    def periods_per_year(self) -> float:
        return periods_per_year(self.table.index)

    @property
    def fair_value_identified(self) -> bool:
        """False when the deviation is so persistent (half-life of 2.5 years or more) that it does not
        revert to the fair value in any useful sense; the fair value is then not identified."""
        if not self.spec.ar or not self.has_deviation:
            return True
        return not (self.half_life >= UNIDENTIFIED_HALF_LIFE_YEARS * self.periods_per_year or self.phi >= 1)

    @property
    def has_deviation(self) -> bool:
        """False when the AR(1) deviation collapsed to (almost) zero, i.e. phi is not identified."""
        return bool(self.spec.ar and self.deviation_sd >= MIN_DEVIATION_SD)

    @property
    def llf(self) -> float:
        return float(self.result.llf)

    @property
    def aic(self) -> float:
        return float(self.result.aic)

    def matrices(self):
        """Transition T and state innovation covariance Q at the estimated parameters."""
        T, Q = np.array(self.model["transition"], dtype=float), np.array(self.model["state_cov"], dtype=float)
        return (T[:, :, 0] if T.ndim == 3 else T), (Q[:, :, 0] if Q.ndim == 3 else Q)

    @property
    def state_names(self) -> list[str]:
        names = ["level"] + [f"beta_{X_LABELS.get(c, c)}" for c in self.x_cols]
        if self.spec.ar:
            names.append("deviation")
        return names

    # ---------------------------------------------------------------- in-sample quantities
    def _states(self, smoothed: bool):
        if smoothed:
            return self.result.smoothed_state, self.result.smoothed_state_cov
        return self.result.filtered_state, self.result.filtered_state_cov

    def states(self, smoothed: bool = True) -> pd.DataFrame:
        m, P = self._states(smoothed)
        out = {}
        for i, name in enumerate(self.state_names):
            out[name] = m[i]
            out[f"{name}_sd"] = np.sqrt(np.maximum(P[i, i], 0.0))
        return pd.DataFrame(out, index=self.table.index)

    def fair_value(self, smoothed: bool = False) -> pd.DataFrame:
        """Fair value (log and JPY) with its standard error, and the deviation of the price.

        ``smoothed=False`` uses only information available at each date (real-time estimate);
        ``smoothed=True`` uses the whole sample (ex-post estimate).
        """
        m, P = self._states(smoothed)
        n = len(self.table)
        k = self.model.k_states
        Z = np.zeros((n, k))
        Z[:, 0] = 1.0
        Z[:, 1 : 1 + len(self.x_cols)] = self.X - self.x_center
        mean = self.anchor + np.einsum("ni,in->n", Z, m)
        var = np.einsum("ni,ijn,nj->n", Z, P, Z)
        log_price = self.table[LOG_PRICE].to_numpy(dtype=float)
        dev = log_price - mean
        sd = np.sqrt(np.maximum(var, 0.0))
        frame = pd.DataFrame(
            {
                "price": np.exp(log_price),
                "log_fair_value": mean,
                "log_fair_value_sd": sd,
                "fair_value": np.exp(mean),
                "fair_value_lo90": np.exp(mean - 1.645 * sd),
                "fair_value_hi90": np.exp(mean + 1.645 * sd),
                "deviation_log": dev,
                "deviation_pct": 100 * (np.exp(dev) - 1),
                "deviation_z": dev / self.deviation_sd if self.has_deviation else np.nan,
            },
            index=self.table.index,
        )
        frame.loc[~self.valid, ["log_fair_value", "fair_value", "fair_value_lo90", "fair_value_hi90"]] = np.nan
        frame.loc[~self.valid, ["deviation_log", "deviation_pct", "deviation_z"]] = np.nan
        return frame

    # ---------------------------------------------------------------- predictions from the last state
    def last_state(self):
        return self.result.filtered_state[:, -1].copy(), self.result.filtered_state_cov[:, :, -1].copy()

    def forecast(self, horizons, *, x_log=None, anchor_log=None) -> pd.DataFrame:
        """Predictive distribution of the log price h periods after the last observation.

        ``anchor_log`` overrides the last anchor (log BPS / log forecast EPS).
        See :func:`predictive_table`.
        """
        m0, P0 = self.last_state()
        T, Q = self.matrices()
        return predictive_table(
            m0,
            P0,
            T,
            Q,
            horizons,
            x_last=self.X[-1],
            x_center=self.x_center,
            x_cov=self.x_cov,
            anchor=float(self.anchor[-1] if anchor_log is None else anchor_log),
            obs_var=self.obs_var,
            has_dev=self.spec.ar,
            x_log=x_log,
        )

    def to_artifact(self) -> dict:
        """Everything needed to evaluate scenarios later without the data (JSON serialisable)."""
        m0, P0 = self.last_state()
        T, Q = self.matrices()
        return {
            "spec": self.spec.name,
            "x_cols": list(self.x_cols),
            "x_center": self.x_center.tolist(),
            "x_cov": np.asarray(self.x_cov).tolist(),
            "params": {k: float(v) for k, v in self.params.items()},
            "state_mean": m0.tolist(),
            "state_cov": P0.tolist(),
            "transition": T.tolist(),
            "state_innovation_cov": Q.tolist(),
            "obs_var": self.obs_var,
            "anchor": self.spec.anchor,
            "anchor_log": float(self.anchor[-1]),
            "last_date": str(self.table.index[-1].date()),
            "last_price": float(np.exp(self.table[LOG_PRICE].iloc[-1])),
            "last_x_log": self.X[-1].tolist(),
        }

    def scenario_grid(self, oil_values, usdjpy_values, horizon: int = 0, anchor_log=None) -> pd.DataFrame:
        """Fair value (JPY) for each combination of oil price and USD/JPY."""
        if list(self.x_cols) != list(X_COLS):
            raise ValueError("scenario_grid requires the default drivers (log_oil, log_usdjpy)")
        records = []
        for oil in oil_values:
            for fx in usdjpy_values:
                row = self.forecast([horizon], x_log=[np.log(oil), np.log(fx)], anchor_log=anchor_log).iloc[0]
                records.append({"oil": oil, "usdjpy": fx, "fair_value": row["fair_value"], "expected": row["expected"]})
        return pd.DataFrame(records)


# ---------------------------------------------------------------------------------------------
# estimation
# ---------------------------------------------------------------------------------------------
def _build(table, spec, x_cols, x_center):
    y, X, a, valid = model_arrays(table, spec.anchor, x_cols)
    phi_max = phi_for_half_life(MAX_HALF_LIFE_YEARS, periods_per_year(table.index))
    model = DynamicFairValueModel(
        y,
        X,
        a,
        tvp=spec.tvp,
        level_rw=spec.level == "rw",
        ar=spec.ar,
        noise=spec.noise,
        x_center=x_center,
        phi_max=phi_max,
    )
    return y, X, a, valid, model


def periods_per_year(index) -> float:
    """Observed number of periods per year of a date index (about 245 daily, 52 weekly, 12 monthly)."""
    idx = pd.DatetimeIndex(index)
    span_years = (idx[-1] - idx[0]).days / 365.25 if len(idx) > 1 else 0.0
    return (len(idx) - 1) / span_years if span_years > 0 else 52.0


def phi_for_half_life(half_life_years: float, ppy: float) -> float:
    """AR(1) coefficient whose half-life is ``half_life_years`` at ``ppy`` periods per year."""
    return float(0.5 ** (1.0 / max(half_life_years * ppy, 1e-3)))


def _candidate_starts(model: DynamicFairValueModel, start_params, ppy: float) -> list[np.ndarray]:
    """Starting values: the warm start (if any), then the default with phi set to several half-lives.

    The likelihood is often flat in phi, so the optimiser tends to stay near the starting phi;
    starting from several half-lives makes the search over phi explicit.
    """
    base = model.start_params
    names = model.param_names
    starts = []
    if start_params is not None and len(start_params) == len(base):
        starts.append(np.asarray(start_params, dtype=float))
    if "phi" not in names:
        starts.append(base)
        for scale in (0.2, 1.5):
            alt = base.copy()
            if "sigma2.level" in names:
                alt[names.index("sigma2.level")] *= scale
            starts.append(alt)
        return starts
    for half_life in START_HALF_LIVES_YEARS:
        alt = base.copy()
        alt[names.index("phi")] = phi_for_half_life(half_life, ppy)
        starts.append(alt)
    return starts


def fit_model(
    table: pd.DataFrame,
    spec: ModelSpec,
    *,
    x_cols=X_COLS,
    x_center=None,
    start_params=None,
    n_starts: int = 3,
    maxiter: int = 1000,
) -> FittedModel:
    """Maximum-likelihood estimation; the best of several starting points is kept."""
    y, X, a, valid, model = _build(table, spec, x_cols, x_center)
    if valid.sum() < 10 + model.k_states:
        raise ValueError(f"{spec.name}: 観測数が少なすぎます ({int(valid.sum())})")
    runs = []  # (llf, converged, result)
    ppy = periods_per_year(table.index)
    for start in _candidate_starts(model, start_params, ppy)[: max(n_starts, 1)]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                res = model.fit(start_params=start, disp=False, maxiter=maxiter, cov_type="none")
            except (np.linalg.LinAlgError, ValueError):
                continue
        if np.isfinite(res.llf):
            runs.append((float(res.llf), bool(res.mle_retvals.get("converged", True)), res))
    if not runs:
        raise RuntimeError(f"{spec.name}: 最尤推定に失敗しました")
    top = max(r[0] for r in runs)
    # a converged run at (numerically) the same optimum is preferred over an aborted line search
    converged = [r for r in runs if r[1] and r[0] >= top - 1e-4]
    _, best_conv, best = max(converged or runs, key=lambda r: r[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.smooth(best.params, cov_type="none")
    return FittedModel(
        spec=spec,
        table=table,
        x_cols=tuple(x_cols),
        y=y,
        X=X,
        anchor=a,
        valid=valid,
        x_center=model.x_center.copy(),
        x_cov=diff_cov(X),
        model=model,
        result=result,
        converged=best_conv,
    )


def filter_model(
    table: pd.DataFrame,
    spec: ModelSpec,
    params,
    *,
    x_cols=X_COLS,
    x_center=None,
    x_cov=None,
    smooth: bool = False,
) -> FittedModel:
    """Run the Kalman filter (and optionally the smoother) with given parameters."""
    y, X, a, valid, model = _build(table, spec, x_cols, x_center)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = model.smooth if smooth else model.filter
        result = run(np.asarray(params, dtype=float), cov_type="none")
    return FittedModel(
        spec=spec,
        table=table,
        x_cols=tuple(x_cols),
        y=y,
        X=X,
        anchor=a,
        valid=valid,
        x_center=model.x_center.copy(),
        x_cov=diff_cov(X) if x_cov is None else np.asarray(x_cov),
        model=model,
        result=result,
    )


def profile_phi(fitted: FittedModel, half_lives_years=PROFILE_HALF_LIVES_YEARS) -> pd.DataFrame:
    """Profile log-likelihood of phi: phi fixed at a grid of half-lives, other parameters re-estimated.

    Returns one row per grid point plus the unrestricted estimate, sorted by phi.
    """
    cols = ["phi", "half_life_periods", "loglik", "mle"]
    if not fitted.spec.ar:
        return pd.DataFrame(columns=cols)
    ppy = periods_per_year(fitted.table.index)
    # a separate model instance keeps the matrices of ``fitted`` at its estimate
    _, _, _, _, model = _build(fitted.table, fitted.spec, fitted.x_cols, fitted.x_center)
    names = model.param_names
    base = fitted.params.to_numpy().copy()
    rows = [{"phi": fitted.phi, "loglik": fitted.llf, "mle": True}]
    for half_life in half_lives_years:
        phi = phi_for_half_life(half_life, ppy)
        start = np.delete(base, names.index("phi"))  # free parameters only
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                with model.fix_params({"phi": phi}):
                    res = model.fit(start_params=start, disp=False, maxiter=500, cov_type="none")
            except (np.linalg.LinAlgError, ValueError):
                continue
        rows.append({"phi": phi, "loglik": float(res.llf), "mle": False})
    out = pd.DataFrame(rows).sort_values("phi").reset_index(drop=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["half_life_periods"] = np.where(
            (out["phi"] > 0) & (out["phi"] < 1), np.log(0.5) / np.log(out["phi"].clip(1e-12, 1 - 1e-12)), np.nan
        )
    return out[cols]


def half_life_interval(profile: pd.DataFrame, level: float = 0.95):
    """Likelihood-ratio interval of the half-life from a profile.

    The crossing of the profile with the chi-square threshold is interpolated linearly on the
    log half-life axis. Returns (low, high, low_open, high_open); ``*_open`` is True when the
    profile stays above the threshold up to the edge of the grid, i.e. the data do not bound the
    half-life on that side (the edge value is then returned).
    """
    prof = profile.dropna(subset=["half_life_periods"]).sort_values("half_life_periods").reset_index(drop=True)
    if prof.empty:
        return float("nan"), float("nan"), True, True
    from scipy.stats import chi2

    threshold = prof["loglik"].max() - chi2.ppf(level, 1) / 2
    x = np.log(prof["half_life_periods"].to_numpy())
    ll = prof["loglik"].to_numpy()
    inside = np.flatnonzero(ll >= threshold)
    first, last = int(inside[0]), int(inside[-1])

    def crossing(i_out, i_in):
        w = (threshold - ll[i_out]) / (ll[i_in] - ll[i_out])
        return float(np.exp(x[i_out] + w * (x[i_in] - x[i_out])))

    low_open, high_open = first == 0, last == len(prof) - 1
    low = float(np.exp(x[0])) if low_open else crossing(first - 1, first)
    high = float(np.exp(x[-1])) if high_open else crossing(last + 1, last)
    return low, high, low_open, high_open
