"""CHS likelihood of a model that combines all measurement families.

Two factors, two mixture components, a control, cross-loadings, missing measurements
and cutpoints that differ by period. The reference is a multivariate assumed-density
filter with covariance matrices and scipy's truncated normal; it shares no code with the
production scan.
"""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp
from scipy.stats import norm, truncnorm

from skillmodels.chs.maximization_inputs import get_maximization_inputs
from skillmodels.chs.options import CHSEstimationOptions
from skillmodels.common.measurement_models import (
    OrderedProbitMeasurement,
    ProbitMeasurement,
    TobitMeasurement,
)
from skillmodels.common.model_spec import FactorSpec, ModelSpec, Normalizations

_N_PERIODS = 3
_FACTORS = ("a", "b")
_MEASURES = {
    "a": ("probit_a", "gauss_a", "tobit", "gauss_both", "ordered_both"),
    "b": ("ordered_b", "gauss_b", "probit_b", "gauss_both", "ordered_both", "score"),
}
_GAUSSIAN = ("gauss_a", "gauss_both", "gauss_b")
_LIMITED = ("probit_a", "tobit", "ordered_both", "ordered_b", "probit_b", "score")
_TOBIT_BOUNDS = (-0.4, 1.1)
_FAMILIES = {
    "probit_a": ProbitMeasurement(),
    "probit_b": ProbitMeasurement(),
    "tobit": TobitMeasurement(lower=_TOBIT_BOUNDS[0], upper=_TOBIT_BOUNDS[1]),
    "score": TobitMeasurement(
        lower=None, upper=1.5, interval_columns=("score_low", "score_high")
    ),
    "ordered_both": OrderedProbitMeasurement(n_categories=5),
    "ordered_b": OrderedProbitMeasurement(n_categories=3),
}


def _inputs(data: pd.DataFrame, measures=None) -> frozendict:
    measures = measures or _MEASURES
    factors = {
        f: FactorSpec(
            measurements=(measures[f],) * _N_PERIODS,
            normalizations=Normalizations(
                loadings=({f"gauss_{f}": 1},) * _N_PERIODS,
                intercepts=({f"gauss_{f}": 0},) * _N_PERIODS,
            ),
            transition_function="linear",
        )
        for f in _FACTORS
    }
    model = ModelSpec(
        factors=factors, controls=("x",), n_mixtures=2, measurement_models=_FAMILIES
    )
    return get_maximization_inputs(
        model_spec=model,
        data=data,
        chs_options=CHSEstimationOptions(start_params_strategy="none"),
    )


def _data(n_obs: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    index = pd.MultiIndex.from_product(
        [range(n_obs), range(_N_PERIODS)], names=["id", "period"]
    )
    n_rows = len(index)
    values = {name: rng.normal(size=n_rows) for name in _GAUSSIAN}
    values["tobit"] = np.clip(rng.normal(size=n_rows), *_TOBIT_BOUNDS)
    for name in ("probit_a", "probit_b"):
        values[name] = rng.integers(2, size=n_rows).astype(float)
    values["ordered_both"] = rng.integers(5, size=n_rows).astype(float)
    values["ordered_b"] = rng.integers(3, size=n_rows).astype(float)
    data = pd.DataFrame(values, index=index)
    data = data.mask(rng.random(data.shape) < 0.2)
    score = rng.normal(size=n_rows)
    # A third of the scores is known only by a class: two half-lines and an interval.
    classes = np.array([-math.inf, -0.5, 0.7, math.inf])
    codes = np.searchsorted(classes, score) - 1
    is_class = rng.random(n_rows) < 1 / 3
    data["score"] = np.where(is_class, np.nan, np.minimum(score, 1.5))
    data["score_low"] = np.where(is_class, classes[codes], np.nan)
    data["score_high"] = np.where(is_class, classes[codes + 1], np.nan)
    # The production code stores data in single precision.
    return data.assign(x=rng.normal(size=n_rows)).astype("float32").astype(float)


def _params(template: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(4)
    values = []
    for (category, period, name1, name2), fixed in zip(
        template.index.to_list(), template["value"], strict=True
    ):
        value = 0.6 * rng.normal()
        if not pd.isna(fixed):
            value = fixed
        elif category in ("meas_sds", "shock_sds"):
            value = rng.uniform(0.4, 0.9)
        elif category == "initial_cholcovs":
            value = 0.9 if name2 in ("a-a", "b-b") else 0.3
        elif category == "mixture_weights":
            value = {"mixture_0": 0.35, "mixture_1": 0.65}[name1]
        elif category == "cutpoints":
            k = int(name2.removeprefix("cutpoint_"))
            value = (0.5 + 0.3 * period) * (k - 1) + 0.1 * period
        values.append(value)
    return template.assign(value=np.array(values, dtype=float))


def _latent_interval(name, row, cutpoints) -> tuple[float, float] | None:
    """Return the ends of the latent index, None if the value has a density."""
    y = row[name]
    if name.startswith("probit"):
        return (0.0, math.inf) if y == 1 else (-math.inf, 0.0)
    if name.startswith("ordered"):
        ends = [-math.inf, *cutpoints, math.inf]
        return ends[int(y)], ends[int(y) + 1]
    if name == "score" and np.isnan(y):
        return row["score_low"], row["score_high"]
    lower, upper = {"tobit": _TOBIT_BOUNDS, "score": (-math.inf, 1.5)}.get(
        name, (-math.inf, math.inf)
    )
    # The data are in single precision, which rounds the bounds outwards.
    if y <= lower:
        return -math.inf, lower
    return (upper, math.inf) if y >= upper else None


def _reference_loglike(person: pd.DataFrame, values: dict) -> float:
    """Filter one person; Gaussian measurements come first within a period."""
    components = ("mixture_0", "mixture_1")
    log_weights = np.log([values["mixture_weights", 0, c, "-"] for c in components])
    means, covs = [], []
    for c in components:
        chol = np.array(
            [
                [values["initial_cholcovs", 0, c, "a-a"], 0.0],
                [values["initial_cholcovs", 0, c, f"b-{f}"] for f in _FACTORS],
            ]
        )
        means.append(np.array([values["initial_states", 0, c, f] for f in _FACTORS]))
        covs.append(chol @ chol.T)
    loglike = 0.0
    for t in range(_N_PERIODS):
        row = person.iloc[t]
        for name in (*_GAUSSIAN, *_LIMITED):
            y = row[name]
            if np.isnan(y) and (name != "score" or np.isnan(row["score_low"])):
                continue
            loading = np.array(
                [values.get(("loadings", t, name, f), 0.0) for f in _FACTORS]
            )
            intercept = values["controls", t, name, "constant"]
            intercept += values["controls", t, name, "x"] * row["x"]
            cutpoints = [
                values["cutpoints", t, name, f"cutpoint_{k}"]
                for k in range(1, 5)
                if ("cutpoints", t, name, f"cutpoint_{k}") in values
            ]
            interval = _latent_interval(name, row, cutpoints)
            contributions = np.empty(2)
            for k in range(2):
                gain = covs[k] @ loading
                sd = math.sqrt(
                    values["meas_sds", t, name, "-"] ** 2 + loading @ covs[k] @ loading
                )
                mu = intercept + loading @ means[k]
                if interval is None:
                    contributions[k] = norm.logpdf(y, mu, sd)
                    z_mean, z_var = (y - mu) / sd, 0.0
                else:
                    low, high = ((end - mu) / sd for end in interval)
                    contributions[k] = math.log(norm.cdf(high) - norm.cdf(low))
                    z = truncnorm(low, high)
                    z_mean, z_var = z.mean(), z.var()
                means[k] = means[k] + gain * z_mean / sd
                covs[k] = covs[k] - np.outer(gain, gain) * (1 - z_var) / sd**2
            joint = log_weights + contributions
            loglike += logsumexp(joint)
            log_weights = joint - logsumexp(joint)
        if t < _N_PERIODS - 1:
            slopes = np.array(
                [[values["transition", t, f, g] for g in _FACTORS] for f in _FACTORS]
            )
            constants = [values["transition", t, f, "constant"] for f in _FACTORS]
            shocks = np.diag([values["shock_sds", t, f, "-"] ** 2 for f in _FACTORS])
            means = [slopes @ m + constants for m in means]
            covs = [slopes @ c @ slopes.T + shocks for c in covs]
    return float(loglike)


def test_loglikeobs_equals_multivariate_reference() -> None:
    data = _data()
    inputs = _inputs(data)
    params = _params(inputs["params_template"])
    values = params["value"].to_dict()
    expected = [_reference_loglike(p, values) for _, p in data.groupby(level="id")]
    np.testing.assert_allclose(inputs["loglikeobs"](params), expected, atol=1e-9)


def test_likelihood_does_not_depend_on_the_place_of_limited_measurements() -> None:
    data = _data()
    inputs = _inputs(data)
    params = _params(inputs["params_template"])
    gaussian_first = {
        f: tuple(sorted(names, key=lambda name: name in _LIMITED))
        for f, names in _MEASURES.items()
    }
    assert gaussian_first != _MEASURES
    other = _inputs(data, gaussian_first)
    np.testing.assert_allclose(
        other["loglikeobs"](params), inputs["loglikeobs"](params), rtol=1e-12
    )


@pytest.mark.long_running
def test_gradient_equals_finite_differences() -> None:
    inputs = _inputs(_data())
    params = _params(inputs["params_template"])
    _, gradient = inputs["loglike_and_gradient"](params)
    step = 1e-5
    numerical = []
    for i in range(len(params)):
        change = step * (np.arange(len(params)) == i)
        up = inputs["loglike"](params.assign(value=params["value"] + change))
        down = inputs["loglike"](params.assign(value=params["value"] - change))
        numerical.append((up - down) / (2 * step))
    np.testing.assert_allclose(gradient, numerical, rtol=1e-6, atol=1e-5)
