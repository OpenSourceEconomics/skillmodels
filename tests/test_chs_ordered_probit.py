"""CHS estimation with ordered-probit measurements.

The reference likelihood is a scalar assumed-density filter written directly from the
update equations for a one-factor linear model, as for probit and Tobit: an ordered
observation `y = k` contributes `log(Phi(beta) - Phi(alpha))` with
`alpha = (c_k - mu) / s`, `beta = (c_{k+1} - mu) / s` (`c_0 = -inf`, `c_K = +inf`),
and moves the state to the exact posterior mean and variance under the Gaussian
predicted state, from the closed-form truncated-normal moments. It shares no code
with the production scan.
"""

import functools
import math

import numpy as np
import optimagic as om
import pandas as pd
import pytest
from scipy.special import ndtr
from test_chs_limited_measurements import _N_PERIODS, _TRUE, _shifted

from skillmodels.chs.estimate import estimate_chs
from skillmodels.chs.maximization_inputs import get_maximization_inputs
from skillmodels.chs.options import CHSEstimationOptions
from skillmodels.common.constraints import FixedConstraintWithValue, select_by_loc
from skillmodels.common.individual_states import get_individual_states_from_params
from skillmodels.common.measurement_models import (
    OrderedProbitMeasurement,
    ProbitMeasurement,
    TobitMeasurement,
)
from skillmodels.common.model_spec import FactorSpec, ModelSpec, Normalizations

_MEASURES = ("g1", "o1", "g2")
# Cutpoints of `o1` in each period.
_CUTS = ((0.0, 0.6, 1.5), (0.0, 0.4, 1.1), (0.0, 0.9, 1.7))


def _model(measurement_models) -> ModelSpec:
    return ModelSpec(
        factors={
            "skills": FactorSpec(
                measurements=(_MEASURES,) * _N_PERIODS,
                normalizations=Normalizations(
                    loadings=({"g1": 1},) * _N_PERIODS,
                    intercepts=({"g1": 0},) * _N_PERIODS,
                ),
                transition_function="linear",
            ),
        },
        measurement_models=measurement_models,
    )


_ORDERED = {"o1": OrderedProbitMeasurement(n_categories=len(_CUTS[0]) + 1)}


def _data(cuts=_CUTS, n_obs=40, seed=1) -> pd.DataFrame:
    """Simulate the model; persons 0-4 have no measurement in period 2."""
    rng = np.random.default_rng(seed)
    theta = _TRUE["initial_mean"] + _TRUE["initial_sd"] * rng.normal(size=n_obs)
    rows = []
    for t in range(_N_PERIODS):
        if t > 0:
            theta = (
                _TRUE["rho"][t - 1] * theta
                + _TRUE["trans_const"][t - 1]
                + _TRUE["shock_sd"][t - 1] * rng.normal(size=n_obs)
            )
        g1 = theta + _TRUE["g1_sd"] * rng.normal(size=n_obs)
        index = _TRUE["p1_const"][t] + _TRUE["p1_loading"][t] * theta
        o1 = np.searchsorted(np.array(cuts[t]), index + rng.normal(size=n_obs))
        g2 = (
            _TRUE["g2_const"]
            + _TRUE["g2_loading"] * theta
            + _TRUE["g2_sd"] * rng.normal(size=n_obs)
        )
        for i in range(n_obs):
            row = {"caseid": i, "period": t, "g1": g1[i], "o1": float(o1[i])}
            row["g2"] = g2[i]
            if i < 5 and t == 2:
                row.update(g1=np.nan, o1=np.nan, g2=np.nan)
            if i == 7:
                row["o1"] = np.nan
            rows.append(row)
    return pd.DataFrame(rows).set_index(["caseid", "period"])


def _params(template: pd.DataFrame, cuts=_CUTS) -> pd.DataFrame:
    params = template.copy()

    def put(loc, value):
        params.loc[loc, "value"] = value

    for t in range(_N_PERIODS):
        put(("controls", t, "g1", "constant"), 0.0)
        put(("controls", t, "o1", "constant"), _TRUE["p1_const"][t])
        put(("controls", t, "g2", "constant"), _TRUE["g2_const"])
        put(("loadings", t, "g1", "skills"), 1.0)
        put(("loadings", t, "o1", "skills"), _TRUE["p1_loading"][t])
        put(("loadings", t, "g2", "skills"), _TRUE["g2_loading"])
        put(("meas_sds", t, "g1", "-"), _TRUE["g1_sd"])
        put(("meas_sds", t, "o1", "-"), 1.0)
        put(("meas_sds", t, "g2", "-"), _TRUE["g2_sd"])
        for k, cut in enumerate(cuts[t], start=1):
            if ("cutpoints", t, "o1", f"cutpoint_{k}") in params.index:
                put(("cutpoints", t, "o1", f"cutpoint_{k}"), cut)
    for t in range(_N_PERIODS - 1):
        put(("shock_sds", t, "skills", "-"), _TRUE["shock_sd"][t])
        put(("transition", t, "skills", "skills"), _TRUE["rho"][t])
        put(("transition", t, "skills", "constant"), _TRUE["trans_const"][t])
    put(("initial_states", 0, "mixture_0", "skills"), _TRUE["initial_mean"])
    put(("initial_cholcovs", 0, "mixture_0", "skills-skills"), _TRUE["initial_sd"])
    put(("mixture_weights", 0, "mixture_0", "-"), 1.0)
    return params


def _truncated_normal(alpha: float, beta: float) -> tuple[float, float, float]:
    """Return `log Z`, `E[z]` and `Var[z]` of `N(0, 1)` truncated to `(alpha, beta]`."""
    z = ndtr(beta) - ndtr(alpha)

    def phi(x):
        return 0.0 if math.isinf(x) else math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)

    def x_phi(x):
        return 0.0 if math.isinf(x) else x * phi(x)

    mean = (phi(alpha) - phi(beta)) / z
    var = 1 + (x_phi(alpha) - x_phi(beta)) / z - mean**2
    return math.log(z), mean, var


def _scalar_adf_reference(data: pd.DataFrame, cuts=_CUTS):
    """Return per-person log likelihoods and filtered means after each period."""
    loglikes, filtered = [], []
    for _, person in data.groupby(level="caseid"):
        mean, var = _TRUE["initial_mean"], _TRUE["initial_sd"] ** 2
        total, means = 0.0, []
        for t in range(_N_PERIODS):
            if t > 0:
                mean = _TRUE["rho"][t - 1] * mean + _TRUE["trans_const"][t - 1]
                var = _TRUE["rho"][t - 1] ** 2 * var + _TRUE["shock_sd"][t - 1] ** 2
            table = (-math.inf, *cuts[t], math.inf)
            row = person.iloc[t]
            specs = {
                "g1": (0.0, 1.0, _TRUE["g1_sd"]),
                "o1": (_TRUE["p1_const"][t], _TRUE["p1_loading"][t], 1.0),
                "g2": (_TRUE["g2_const"], _TRUE["g2_loading"], _TRUE["g2_sd"]),
            }
            for name in ("g1", "g2", "o1"):  # Gaussian measurements first
                y = row[name]
                if np.isnan(y):
                    continue
                const, loading, sd = specs[name]
                mu = const + loading * mean
                s2 = sd**2 + loading**2 * var
                cross = var * loading
                if name == "o1":
                    k = int(y)
                    s = math.sqrt(s2)
                    log_z, z_mean, z_var = _truncated_normal(
                        (table[k] - mu) / s, (table[k + 1] - mu) / s
                    )
                    total += log_z
                    mean += cross * z_mean / s
                    var -= cross**2 * (1 - z_var) / s2
                else:
                    resid = y - mu
                    total += -0.5 * (math.log(2 * math.pi * s2) + resid**2 / s2)
                    mean += cross * resid / s2
                    var -= cross**2 / s2
            means.append(mean)
        loglikes.append(total)
        filtered.append(means)
    return np.array(loglikes), np.array(filtered)


@pytest.fixture(scope="module")
def ordered_inputs():
    data = _data()
    inputs = get_maximization_inputs(
        model_spec=_model(_ORDERED),
        data=data,
        chs_options=CHSEstimationOptions(start_params_strategy="none"),
    )
    return data, inputs, _params(inputs["params_template"])


def test_ordered_loglikeobs_equals_scalar_assumed_density_reference(
    ordered_inputs,
) -> None:
    data, inputs, params = ordered_inputs
    expected, _ = _scalar_adf_reference(data)
    np.testing.assert_allclose(inputs["loglikeobs"](params), expected, atol=1e-10)


@pytest.mark.long_running
def test_filtered_states_use_the_interval_update(ordered_inputs) -> None:
    data, _, params = ordered_inputs
    _, expected_means = _scalar_adf_reference(data)
    states = get_individual_states_from_params(
        model_spec=_model(_ORDERED),
        data=data,
        params=params,
        chs_options=CHSEstimationOptions(start_params_strategy="none"),
    )["unanchored_states"]["states"]
    got = states.pivot_table(index="id", columns="period", values="skills")
    observed = ~np.isnan(got.to_numpy())
    np.testing.assert_allclose(
        got.to_numpy()[observed], expected_means[observed], atol=1e-10
    )


@pytest.mark.long_running
def test_debug_contributions_equal_the_jitted_objective(ordered_inputs) -> None:
    _, inputs, params = ordered_inputs
    debug = inputs["debug_loglike"](params)
    np.testing.assert_allclose(
        debug["contributions"], inputs["loglikeobs"](params), rtol=1e-13
    )


def test_gradient_matches_step_swept_finite_differences(ordered_inputs) -> None:
    _, inputs, params = ordered_inputs
    _, grad = inputs["loglike_and_gradient"](params)
    locs = [
        ("cutpoints", 0, "o1", "cutpoint_2"),
        ("cutpoints", 1, "o1", "cutpoint_3"),
        ("loadings", 1, "o1", "skills"),
        ("controls", 2, "o1", "constant"),
    ]
    for loc in locs:
        pos = params.index.get_loc(loc)
        errors = []
        for step in (1e-4, 1e-5, 1e-6):
            up, down = _shifted(params, loc, step), _shifted(params, loc, -step)
            fd = (inputs["loglike"](up) - inputs["loglike"](down)) / (2 * step)
            errors.append(abs(fd - grad[pos]) / max(1.0, abs(grad[pos])))
        assert min(errors) < 1e-5, loc
    unit_sd = params.index.get_loc(("meas_sds", 1, "o1", "-"))
    assert grad[unit_sd] == 0.0


def test_two_categories_reproduce_the_probit_model_exactly() -> None:
    data = _data(cuts=((0.0,),) * _N_PERIODS)
    options = CHSEstimationOptions(start_params_strategy="none")
    ordered = get_maximization_inputs(
        model_spec=_model({"o1": OrderedProbitMeasurement(n_categories=2)}),
        data=data,
        chs_options=options,
    )
    probit = get_maximization_inputs(
        model_spec=_model({"o1": ProbitMeasurement()}),
        data=data,
        chs_options=options,
    )
    ordered_params = _params(ordered["params_template"], cuts=((0.0,),) * _N_PERIODS)
    probit_params = _params(probit["params_template"], cuts=((0.0,),) * _N_PERIODS)
    np.testing.assert_array_equal(
        ordered["loglikeobs"](ordered_params), probit["loglikeobs"](probit_params)
    )
    ordered_grad = pd.Series(
        ordered["loglike_and_gradient"](ordered_params)[1], index=ordered_params.index
    )
    probit_grad = pd.Series(
        probit["loglike_and_gradient"](probit_params)[1], index=probit_params.index
    )
    np.testing.assert_array_equal(
        ordered_grad.loc[probit_grad.index].to_numpy(), probit_grad.to_numpy()
    )


@pytest.mark.long_running
def test_spearman_start_values_give_a_finite_likelihood() -> None:
    inputs = get_maximization_inputs(
        model_spec=_model(_ORDERED),
        data=_data(),
        chs_options=CHSEstimationOptions(start_params_strategy="spearman"),
    )
    value, grad = inputs["loglike_and_gradient"](inputs["params_template"])
    assert np.isfinite(value)
    assert np.isfinite(grad).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_estimate_chs_returns_fit_with_cutpoints_at_their_minimum_distance(seed):
    """A distance that rounding puts just below its bound does not lose the fit."""
    result = estimate_chs(
        _model(_ORDERED),
        _data(cuts=((0.0, 0.8, 0.9),) * _N_PERIODS, n_obs=150, seed=seed),
        CHSEstimationOptions(
            start_params_strategy="spearman",
            optimizer_algorithm="scipy_lbfgsb",
            bounds_distance=0.3,
        ),
    )

    cuts = result.params["value"].loc["cutpoints"].unstack().to_numpy()  # noqa: PD010
    assert np.diff(cuts, axis=1).min() == pytest.approx(0.3)
    assert result.success
    assert result.optimize_result is result.likelihood_result.optimize_result


def _cutpoint_locs(k: int, periods=range(_N_PERIODS)) -> pd.MultiIndex:
    return pd.MultiIndex.from_tuples(
        [("cutpoints", t, "o1", f"cutpoint_{k}") for t in periods],
        names=["category", "aug_period", "name1", "name2"],
    )


def _tie(loc: pd.MultiIndex) -> om.EqualityConstraint:
    return om.EqualityConstraint(selector=functools.partial(select_by_loc, loc=loc))


def _estimate_with_empty_category(monkeypatch, category, constraints, periods=(1,)):
    """Run `estimate_chs` up to the optimization with an empty category of `o1`."""

    def fake_maximize(**_kwargs):
        raise StopIteration

    monkeypatch.setattr("skillmodels.chs.estimate.om.maximize", fake_maximize)
    data = _data(n_obs=150)
    data.loc[
        data.index.get_level_values("period").isin(periods) & (data["o1"] == category),
        "o1",
    ] = 1.0 if category != 1 else 2.0
    estimate_chs(
        _model(_ORDERED),
        data,
        CHSEstimationOptions(start_params_strategy="spearman"),
        constraints=constraints,
    )


@pytest.mark.parametrize("category", [0, 1, 2, 3])
def test_estimate_chs_rejects_an_empty_category(category, monkeypatch) -> None:
    with pytest.raises(ValueError, match=f"'o1', period 1: category {category}\\n"):
        _estimate_with_empty_category(monkeypatch, category, None)


@pytest.mark.parametrize("category", [0, 1, 2, 3])
def test_estimate_chs_accepts_an_empty_category_with_tied_cutpoints(
    category, monkeypatch
) -> None:
    ties = [_tie(_cutpoint_locs(2)), _tie(_cutpoint_locs(3))]
    with pytest.raises(StopIteration):
        _estimate_with_empty_category(monkeypatch, category, ties)


def test_estimate_chs_accepts_an_empty_category_with_a_fixed_cutpoint(
    monkeypatch,
) -> None:
    fixed = [FixedConstraintWithValue(loc=_cutpoint_locs(3)[1], value=1.5)]
    with pytest.raises(StopIteration):
        _estimate_with_empty_category(monkeypatch, 3, fixed)


def test_ties_do_not_help_if_the_category_is_empty_in_all_tied_periods(
    monkeypatch,
) -> None:
    ties = [_tie(_cutpoint_locs(3, periods=(0, 1)))]
    with pytest.raises(ValueError, match=r"period 0: category 3\n.*period 1"):
        _estimate_with_empty_category(monkeypatch, 3, ties, periods=(0, 1))


@pytest.mark.parametrize(
    ("category", "term", "value"),
    [("cutpoints", "cutpoint_1", 0.25), ("meas_sds", "-", 0.5)],
)
def test_user_fix_cannot_override_probit_normalization(category, term, value):
    loc = (category, 0, "o1", term)
    with pytest.raises(ValueError, match="probit"):
        estimate_chs(
            _model(_ORDERED),
            _data(n_obs=150),
            options=CHSEstimationOptions(start_params_strategy="spearman"),
            constraints=[FixedConstraintWithValue(loc=loc, value=value)],
        )


def _start_of_estimation(monkeypatch, n_categories, data, constraints=None, **kwargs):
    """Return the start values that `estimate_chs` passes to the optimizer."""
    starts = []

    def fake_maximize(params, **_kwargs):
        starts.append(params["value"])
        raise StopIteration

    monkeypatch.setattr("skillmodels.chs.estimate.om.maximize", fake_maximize)
    with pytest.raises(StopIteration):
        estimate_chs(
            _model({"o1": OrderedProbitMeasurement(n_categories=n_categories)}),
            data,
            CHSEstimationOptions(start_params_strategy="spearman"),
            constraints=constraints,
            **kwargs,
        )
    return starts[0]


def _data_with_codes(codes_by_period) -> pd.DataFrame:
    """Return data in which `o1` repeats the given codes in each period."""
    data = _data(n_obs=150)
    period = data.index.get_level_values("period")
    for t, codes in enumerate(codes_by_period):
        data.loc[period == t, "o1"] = np.resize(np.array(codes, dtype=float), 150)
    return data


def _second_cutpoint_equation(weights) -> om.LinearConstraint:
    return om.LinearConstraint(
        selector=functools.partial(select_by_loc, loc=_cutpoint_locs(2)),
        weights=np.array(weights, dtype=float),
        value=float(sum(weights)),
    )


_LOW, _HIGH, _FULL = (0, 1), (1, 2), (0, 1, 2)


@pytest.mark.parametrize(
    ("codes", "weights"),
    [
        # Tied cutpoints drift together with the intercept of period 1.
        ((_LOW, _HIGH, _FULL), (1, -1, 0)),
        # Moves of the cutpoints in the ratio 2:1 satisfy the equation.
        ((_LOW, _LOW, _FULL), (1, -2, 1)),
    ],
)
def test_estimate_chs_rejects_cutpoints_that_drift_in_spite_of_an_equation(
    codes, weights
) -> None:
    with pytest.raises(ValueError, match="do not determine the cutpoints"):
        estimate_chs(
            _model({"o1": OrderedProbitMeasurement(n_categories=3)}),
            _data_with_codes(codes),
            CHSEstimationOptions(start_params_strategy="spearman"),
            constraints=[_second_cutpoint_equation(weights)],
        )


@pytest.mark.parametrize(
    ("codes", "weights"),
    [
        ((_LOW, _FULL, _FULL), (1, 0, 0)),
        ((_LOW, _LOW, _FULL), (1, 1, -2)),
        ((_LOW, _HIGH, _FULL), (1, 1, -2)),
    ],
)
def test_estimate_chs_accepts_cutpoints_that_an_equation_determines(
    codes, weights, monkeypatch
) -> None:
    start = _start_of_estimation(
        monkeypatch,
        3,
        _data_with_codes(codes),
        [_second_cutpoint_equation(weights)],
    )
    cuts = start[_cutpoint_locs(2)].to_numpy()
    assert cuts @ np.array(weights) == pytest.approx(sum(weights))


def test_estimate_chs_accepts_an_empty_last_category_with_a_bounded_cutpoint(
    monkeypatch,
) -> None:
    start = _start_of_estimation(
        monkeypatch,
        3,
        _data_with_codes((_LOW, _FULL, _FULL)),
        upper_bounds=pd.Series([3.0], index=_cutpoint_locs(2, periods=(0,))),
    )
    assert start[_cutpoint_locs(2)[0]] <= 3.0


def test_an_inequality_between_periods_bounds_the_cutpoint_of_an_empty_category(
    monkeypatch,
) -> None:
    """It has the form of the smallest distance between cutpoints of one period."""
    locs = _cutpoint_locs(2, periods=(0, 1))
    start = _start_of_estimation(
        monkeypatch,
        3,
        _data_with_codes((_LOW, _FULL, _FULL)),
        [
            om.LinearConstraint(
                selector=functools.partial(select_by_loc, loc=locs),
                weights=np.array([-1.0, 1.0]),
                lower_bound=0.0,
            )
        ],
    )
    assert start[locs[0]] <= start[locs[1]]


_BALANCED = (0, 1, 2, 3)
_SKEWED = (0, *(1,) * 17, 2, 3)


@pytest.mark.parametrize(("k", "value"), [(2, 2.0), (3, 0.25), (3, 3.0)])
def test_start_cutpoints_are_in_order_with_a_fixed_one(k, value) -> None:
    loc = _cutpoint_locs(k, periods=(0,))
    template = get_maximization_inputs(
        _model(_ORDERED),
        _data_with_codes((_BALANCED,) * _N_PERIODS),
        chs_options=CHSEstimationOptions(start_params_strategy="spearman"),
        fixed_params=pd.DataFrame({"value": [value]}, index=loc),
    )["params_template"]["value"]
    assert template[loc[0]] == value
    assert np.diff(template["cutpoints"][0, "o1"]).min() > 0.001


@pytest.mark.parametrize(
    ("codes", "tied"),
    [
        ((_BALANCED, _SKEWED, _BALANCED), (2,)),
        ((_BALANCED, (np.nan,), _BALANCED), (2, 3)),
    ],
)
def test_start_cutpoints_are_in_order_with_tied_ones(codes, tied, monkeypatch) -> None:
    ties = [_tie(_cutpoint_locs(k)) for k in tied]
    intercepts = pd.MultiIndex.from_tuples(
        [("controls", t, "o1", "constant") for t in range(_N_PERIODS)]
    )
    if len(tied) == 2:
        ties.append(_tie(intercepts))
    start = _start_of_estimation(monkeypatch, 4, _data_with_codes(codes), ties)
    for k in tied:
        assert np.ptp(start[_cutpoint_locs(k)]) == 0
    for t in range(_N_PERIODS):
        assert np.diff(start["cutpoints"][t, "o1"]).min() > 0.001


def test_fixed_cutpoints_in_the_wrong_order_raise() -> None:
    locs = _cutpoint_locs(2, periods=(0,)).append(_cutpoint_locs(3, periods=(0,)))
    with pytest.raises(ValueError, match="No increasing cutpoints"):
        get_maximization_inputs(
            _model(_ORDERED),
            _data(),
            chs_options=CHSEstimationOptions(start_params_strategy="spearman"),
            fixed_params=pd.DataFrame({"value": [1.0, 0.5]}, index=locs),
        )


def _tie_of_cutpoints(k, n_categories):
    """Run `estimate_chs` for one iteration with `cutpoint_k` tied across periods."""
    return estimate_chs(
        _model({"o1": OrderedProbitMeasurement(n_categories=n_categories)}),
        _data(n_obs=150),
        CHSEstimationOptions(
            start_params_strategy="spearman",
            optimizer_algorithm="scipy_lbfgsb",
            optimizer_options={"stopping_maxiter": 1},
        ),
        constraints=[_tie(_cutpoint_locs(j)) for j in k],
    )


def test_optimizer_accepts_ties_of_all_lower_cutpoints() -> None:
    for tied in ((2,), (2, 3)):
        params = _tie_of_cutpoints(tied, 4).params["value"]
        for k in tied:
            assert np.ptp(params[_cutpoint_locs(k)]) == 0


def test_a_tie_that_leaves_out_a_lower_cutpoint_names_the_rule() -> None:
    with pytest.raises(ValueError, match="tie all lower cutpoints"):
        _tie_of_cutpoints((3,), 4)


def _model_and_data_with_constant(model, value):
    data = _data(n_obs=150)
    data["o1"] = (data["o1"] > 1).astype(float)
    data.loc[data.index.get_level_values("period") == 1, "o1"] = value
    return _model({"o1": model}), data


@pytest.mark.parametrize(
    ("model", "value", "problem"),
    [
        (ProbitMeasurement(), 1.0, "category 0"),
        (OrderedProbitMeasurement(n_categories=2), 0.0, "category 1"),
        (TobitMeasurement(lower=0.0), 0.0, "no observation above the lower bound"),
        (TobitMeasurement(upper=1.0), 1.0, "no observation below the upper bound"),
    ],
)
def test_estimate_chs_rejects_a_constant_limited_measurement(
    model, value, problem, monkeypatch
) -> None:
    """The intercept of the period drifts, unless it is fixed or tied."""

    def fake_maximize(**_kwargs):
        raise StopIteration

    monkeypatch.setattr("skillmodels.chs.estimate.om.maximize", fake_maximize)
    spec, data = _model_and_data_with_constant(model, value)
    options = CHSEstimationOptions(start_params_strategy="spearman")
    with pytest.raises(ValueError, match=f"'o1', period 1: {problem}"):
        estimate_chs(spec, data, options)

    intercepts = pd.MultiIndex.from_tuples(
        [("controls", t, "o1", "constant") for t in range(_N_PERIODS)],
        names=["category", "aug_period", "name1", "name2"],
    )
    with pytest.raises(StopIteration):
        estimate_chs(spec, data, options, constraints=[_tie(intercepts)])


def test_estimate_chs_accepts_a_tobit_with_finite_intervals_next_to_its_bound(
    monkeypatch,
) -> None:
    def fake_maximize(**_kwargs):
        raise StopIteration

    monkeypatch.setattr("skillmodels.chs.estimate.om.maximize", fake_maximize)
    model = TobitMeasurement(lower=0.0, interval_columns=("lo", "hi"))
    spec, data = _model_and_data_with_constant(model, 0.0)
    options = CHSEstimationOptions(start_params_strategy="spearman")
    ends = pd.DataFrame({"lo": np.nan, "hi": np.nan}, index=data.index)
    with pytest.raises(ValueError, match="no observation above the lower bound"):
        estimate_chs(spec, data.join(ends), options)

    rows = data.index[data.index.get_level_values("period") == 1][:20]
    data.loc[rows, "o1"] = np.nan
    ends.loc[rows] = [0.5, 1.5]
    with pytest.raises(StopIteration):
        estimate_chs(spec, data.join(ends), options)
