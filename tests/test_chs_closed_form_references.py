"""Compare CHS with closed-form references in corner cases of small panels."""

import base64
from functools import partial
from math import exp, log, pi

import numpy as np
import optimagic as om
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from skillmodels.chs.maximization_inputs import get_maximization_inputs
from skillmodels.chs.options import CHSEstimationOptions
from skillmodels.common.constraints import project_start_to_linear_equalities
from skillmodels.common.model_spec import FactorSpec, ModelSpec
from skillmodels.common.selector import select_by_loc
from skillmodels.common.visualize_transition_equations import get_transition_plots

UNIT = {"loadings", "meas_sds", "shock_sds", "initial_cholcovs", "mixture_weights"}


def _logpdf(residual: float, variance: float) -> float:
    return -0.5 * (log(2 * pi * variance) + residual**2 / variance)


def _inputs_and_params(
    model: ModelSpec, data: pd.DataFrame
) -> tuple[frozendict, pd.DataFrame]:
    """Return the inputs and parameters with unit scales and all else at zero."""
    options = CHSEstimationOptions(start_params_strategy="none")
    inputs = get_maximization_inputs(model, data, chs_options=options)
    params = inputs["params_template"].copy()
    params["value"] = [float(cat in UNIT) for cat, *_ in params.index]
    return inputs, params


@pytest.mark.parametrize("measurements", [("a", "b"), ("b", "a")])
def test_mixture_component_recovers_from_negligible_weight(measurements) -> None:
    """The first measurement can make a component negligible, the next revive it."""
    gap, sd_a, sd_b, sd = 1.5, 1 / 32, 1 / 64, 1 / 64
    model = ModelSpec(
        factors={
            "s": FactorSpec(
                measurements=(measurements, ("z",)), transition_function="linear"
            )
        },
        n_mixtures=2,
    )
    index = pd.MultiIndex.from_product([range(2), range(2)], names=["id", "period"])
    data = pd.DataFrame(
        {"a": [0, 0, gap, 0], "b": [gap, 0, 0, 0], "z": [0, 1, 0, -1]},
        index=index,
        dtype=float,
    )
    inputs, params = _inputs_and_params(model, data)
    for key in params.index:
        category, _, name, _ = key
        if category == "meas_sds":
            params.loc[key, "value"] = {"a": sd_a, "b": sd_b, "z": 1.0}[name]
        elif category == "initial_cholcovs":
            params.loc[key, "value"] = sd
        elif category == "mixture_weights":
            params.loc[key, "value"] = 0.5
    params.loc[("initial_states", 0, "mixture_1", "s"), "value"] = gap

    def component(a: float, b: float, mean: float) -> float:
        var_a, var_b = sd_a**2 + sd**2, sd_b**2 + sd**2
        slope = sd**2 / var_a
        residual = b - mean - slope * (a - mean)
        return _logpdf(a - mean, var_a) + _logpdf(residual, var_b - slope * sd**2)

    expected = []
    for a, b in ((0, gap), (gap, 0)):
        low, high = component(a, b, 0), component(a, b, gap)
        top = max(low, high)
        joint = top + log((exp(low - top) + exp(high - top)) / 2)
        expected.append(joint + _logpdf(1, 2))

    assert_allclose(inputs["loglikeobs"](params), expected, rtol=1e-12)
    debug = inputs["debug_loglike"](params)["contributions"]
    assert_allclose(debug, expected, rtol=1e-12)
    assert np.isfinite(inputs["loglike_and_gradient"](params)[1]).all()


def _input_panel() -> pd.DataFrame:
    index = pd.MultiIndex.from_product([range(3), range(2)], names=["id", "period"])
    return pd.DataFrame(
        {
            "y": [1.0, 2, -1, 0, 0, 1],
            "x": [np.nan, 0, 0, 1, 1, 2],
            "m": [2.0, 0, 0, 0, 0, 0],
            "v": [1.0, 0, 0, 0, 0, 0],
            "c": [np.nan, 1, 0, 1, 2, 0],
        },
        index=index,
    )


def _input_model(terminal: str = "y", **kwargs) -> ModelSpec:
    skill = FactorSpec(measurements=(("y",), (terminal,)), transition_function="linear")
    return ModelSpec(
        factors={"s": skill, **kwargs},
        controls=("c",),
        observed_factors=("x",),
        missing_observed_factor_moments={"x": ("m", "v")},
    )


def test_missing_control_keeps_the_transition_input() -> None:
    """A missing control removes measurements, not the input of the transition."""
    with pytest.warns(UserWarning, match="controls"):
        inputs, params = _inputs_and_params(_input_model(), _input_panel())
    params.loc[("transition", 0, "s", "x"), "value"] = 1.0
    expected = [
        _logpdf(2 - 2, 3),
        _logpdf(-1, 2) + _logpdf(0, 2),
        _logpdf(0, 2) + _logpdf(1 - 1, 2),
    ]
    assert_allclose(inputs["loglikeobs"](params), expected, rtol=1e-12)


def test_fill_mean_is_not_used_as_measurement() -> None:
    """An observed factor can also be a measurement; missing values stay missing."""
    data = _input_panel()
    data.loc[(0, 0), ["x", "c"]] = [2.0, 0.0]
    data.loc[(0, 1), ["x", "m", "v"]] = [np.nan, 4.0, 1.0]
    inputs, params = _inputs_and_params(_input_model(terminal="x"), data)
    params.loc[("transition", 0, "s", "x"), "value"] = 1.0
    expected = [
        _logpdf(1, 2),
        _logpdf(-1, 2) + _logpdf(1 - 0, 2),
        _logpdf(0, 2) + _logpdf(2 - 1, 2),
    ]
    assert_allclose(inputs["loglikeobs"](params), expected, rtol=1e-12)


def test_tiny_fill_variance_is_not_rounded_to_zero() -> None:
    """The check for uncertain inputs of endogenous models sees all variances > 0."""
    data = _input_panel()
    data["i"] = data["y"] * 2
    data.loc[(0, 0), "v"] = 1e-50
    investment = FactorSpec(
        measurements=(("i",), ()), is_endogenous=True, transition_function="linear"
    )
    with pytest.raises(NotImplementedError, match="joint missing-observed-factor"):
        _inputs_and_params(_input_model(inv=investment), data)


@pytest.mark.parametrize(
    ("cell", "variance"), [((0, 0), 0.0), ((2, 1), 1.0), ((1, 0), 0.25)]
)
def test_sigma_points_depend_on_own_uncertain_inputs_only(cell, variance) -> None:
    """Fills of other persons, in the last period or without variance do not matter."""
    beta, kappa = 2.5, 2.0
    index = pd.MultiIndex.from_product([range(3), range(2)], names=["id", "period"])
    data = pd.DataFrame(
        {"y": [0, 5, 0, 4.75, 1, np.nan], "x": 0.0, "m": 0.0, "v": 0.0}, index=index
    )
    data.loc[cell, ["x", "v"]] = [np.nan, variance]
    model = ModelSpec(
        factors={
            "s": FactorSpec(measurements=(("y",),) * 2, transition_function="translog")
        },
        observed_factors=("x",),
        missing_observed_factor_moments={"x": ("m", "v")},
    )
    inputs, params = _inputs_and_params(model, data)
    params.loc["initial_cholcovs", "value"] = np.sqrt(2)
    params.loc["shock_sds", "value"] = 0.5
    params.loc[("meas_sds", 0), "value"] = np.sqrt(2)
    params.loc[("meas_sds", 1), "value"] = 0.5
    params.loc[("transition", 0, "s", "x"), "value"] = 1.0
    params.loc[("transition", 0, "s", "s ** 2"), "value"] = beta

    expected = []
    for person, y in enumerate((5.0, 4.75)):
        own = variance if cell == (person, 0) else 0.0
        # Julier's rule in d dimensions: E[s**4] = d + kappa for standard normal s.
        spread = kappa + (own > 0)
        expected.append(_logpdf(0, 4) + _logpdf(y - beta, 0.5 + beta**2 * spread + own))
    expected.append(_logpdf(1, 4))
    assert_allclose(inputs["loglikeobs"](params), expected, rtol=1e-10)


def _start(values: list[float]) -> pd.DataFrame:
    index = pd.MultiIndex.from_tuples(
        [("controls", t, "b", "constant") for t in range(len(values))],
        names=["category", "aug_period", "name1", "name2"],
    )
    return pd.DataFrame(
        {"value": values, "lower_bound": -np.inf, "upper_bound": np.inf}, index=index
    )


@pytest.mark.parametrize("scale", [2.0**-40, -(2.0**-34), 1.0, 1024.0])
@pytest.mark.parametrize("total", [2.0**-33, 1.0])
def test_projection_does_not_depend_on_scale_of_constraint(scale, total) -> None:
    constraint = om.LinearConstraint(
        selector=lambda p: p["value"],
        weights=np.array([scale, scale]),
        value=scale * total,
    )
    projected = project_start_to_linear_equalities(_start([0.0, 0.0]), (constraint,))
    assert_allclose(projected["value"], total / 2, rtol=1e-12)


@pytest.mark.parametrize(
    ("side", "bound"), [("lower_bound", 1.0), ("upper_bound", -1.0)]
)
def test_pooled_start_respects_bound_of_one_member(side, bound) -> None:
    start = _start([bound, 0.0])
    start.loc[start.index[0], side] = bound
    tie = om.EqualityConstraint(selector=partial(select_by_loc, loc=start.index))
    pooled = project_start_to_linear_equalities(start, (tie,))
    assert pooled["value"].tolist() == [bound, bound]


@pytest.mark.parametrize("method", ["median", "average"])
def test_transition_plot_uses_own_inputs_of_complete_persons(method) -> None:
    """Dropped persons leave gaps in the ids; incomplete persons are not used."""
    index = pd.MultiIndex.from_product(
        [[10, 20, 30, 40], range(2)], names=["id", "period"]
    )
    data = pd.DataFrame(
        {
            "m1": [0.0, 1, 0, 2, 3, 3, 150, 4],
            "m2": [0.0, 2, 0, 1, 3, 5, 150, 3],
            "x": [0.0, 1, 1, 1, 9, 1, np.nan, 1],
            "x_mean": 99.0,
            "x_var": 1.0,
        },
        index=index,
    )
    # Filtering keeps 10 as an unused level of the index.
    data = data.loc[data.index.get_level_values("id") != 10]
    model = ModelSpec(
        factors={
            "s": FactorSpec(
                measurements=(("m1", "m2"),) * 2, transition_function="linear"
            )
        },
        observed_factors=("x",),
        missing_observed_factor_moments={"x": ("x_mean", "x_var")},
    )
    inputs, params = _inputs_and_params(model, data)
    for name in ("s", "x"):
        params.loc[("transition", 0, "s", name), "value"] = 1.0
    states = inputs["debug_loglike"](params)["filtered_states"]
    plots = get_transition_plots(
        model,
        params,
        filtered_states=states,
        data=data,
        period=0,
        aggregation_method=method,
        n_points=3,
        n_draws=2,
    )
    # Filtered skills are (0 + 0) / 3 and (3 + 3) / 3, inputs 1 and 9.
    curves = {"s": ([0, 1, 2], 5), "x": ([1, 5, 9], 1)}
    for name, (grid, mean_of_other) in curves.items():
        trace = plots[name, "s"].to_plotly_json()["data"][0]
        assert_allclose(_to_array(trace["x"]), grid, atol=1e-12)
        assert_allclose(_to_array(trace["y"]), np.add(grid, mean_of_other), atol=1e-12)


def _to_array(values) -> np.ndarray:
    """Decode the typed arrays in which plotly express stores coordinates."""
    if isinstance(values, dict):
        return np.frombuffer(base64.b64decode(values["bdata"]), dtype=values["dtype"])
    return np.asarray(values, dtype=float)


@pytest.mark.parametrize("transition", ["linear", "translog"])
@pytest.mark.parametrize("measured", [(1, 2), (0, 2, 3), (0, 3, 4), (3,)])
def test_transitions_out_of_periods_without_measurements(measured, transition) -> None:
    """The state is a random walk, also where no measurement is declared."""
    n_periods = max(measured) + 2
    model = ModelSpec(
        factors={
            "s": FactorSpec(
                measurements=tuple(
                    ("y",) if t in measured else () for t in range(n_periods)
                ),
                transition_function=transition,
            )
        }
    )
    rng = np.random.default_rng(0)
    index = pd.MultiIndex.from_product(
        [range(4), range(n_periods)], names=["id", "period"]
    )
    # Multiples of 1/4 are exact in the single precision of the processed data.
    data = pd.DataFrame({"y": rng.integers(-8, 9, len(index)) / 4}, index=index)
    inputs, params = _inputs_and_params(model, data)
    own_slope = params.index.get_level_values("name2") == "s"
    params.loc[params.index.isin(["transition"], level=0) & own_slope, "value"] = 1.0

    times = np.array(measured)
    cov = 1.0 + np.minimum.outer(times, times) + np.eye(len(times))
    y = data["y"].to_numpy().reshape(4, n_periods)[:, times]
    expected = -0.5 * (
        len(times) * log(2 * pi)
        + np.linalg.slogdet(cov)[1]
        + np.einsum("ij,jk,ik->i", y, np.linalg.inv(cov), y)
    )
    assert_allclose(inputs["loglikeobs"](params), expected, rtol=1e-10)
    debug = inputs["debug_loglike"](params)
    assert_allclose(debug["contributions"], expected, rtol=1e-10)
    states = debug["filtered_states"].pivot_table(
        index="id", columns="aug_period", values="s"
    )
    assert states.columns.tolist() == list(range(max(measured) + 1))
    for t in states.columns:
        if t not in measured:
            # The prediction from the previous period has the same mean.
            assert_allclose(states[t], states[t - 1] if t else 0.0, atol=1e-12)
    assert np.isfinite(inputs["loglike_and_gradient"](params)[1]).all()
