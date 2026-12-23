"""The CHS filter stops predicting a person after their last observed measurement.

Fixture: a two-factor translog panel over eight periods. Person 0 is last observed
in period 1 (death or attrition); person 1 has a gap in period 3 and is observed
again afterwards. With large squared transition terms, the predicted covariance of
person 0 explodes in the periods after the last observation.
"""

import json
from pathlib import Path

import jax
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose

from skillmodels.chs.maximization_inputs import get_maximization_inputs
from skillmodels.chs.options import CHSEstimationOptions
from skillmodels.common.decorators import register_params
from skillmodels.common.individual_states import get_individual_states_from_params
from skillmodels.common.model_spec import FactorSpec, ModelSpec

jax.config.update("jax_enable_x64", True)

LATENT = ("fac1", "fac2")
N_PERIODS = 8
N_PERSONS = 6
LAST_OBSERVED_PERIOD = {0: 1}
GAP = (1, 3)
REFERENCE_FILE = (
    Path(__file__).parent / "regression_vault" / "frozen_after_last_observation.json"
)


def _model(n_periods: int = N_PERIODS, transition="translog") -> ModelSpec:
    factors = {
        f: FactorSpec(
            measurements=((f"{f}_m1", f"{f}_m2"),) * n_periods,
            transition_function=transition,
        )
        for f in LATENT
    }
    return ModelSpec(factors=factors)


def _data(n_periods: int = N_PERIODS) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    idx = pd.MultiIndex.from_product(
        [range(N_PERSONS), range(n_periods)], names=["id", "period"]
    )
    cols = [f"{f}_m{j}" for f in LATENT for j in (1, 2)]
    df = pd.DataFrame(rng.normal(size=(len(idx), len(cols))), index=idx, columns=cols)
    for person, period in LAST_OBSERVED_PERIOD.items():
        df.loc[(person, slice(period + 1, None)), :] = np.nan
    df.loc[GAP, :] = np.nan
    return df


@pytest.fixture(scope="module")
def inputs() -> frozendict:
    return get_maximization_inputs(
        _model(),
        _data(),
        chs_options=CHSEstimationOptions(start_params_strategy="none"),
    )


def _params(template: pd.DataFrame, squares: float, seed: int | None) -> pd.DataFrame:
    """Fill the template; squared transition terms get the value `squares`.

    With a `seed`, every free value is perturbed by a uniform factor in [0.8, 1.2].
    """
    values = []
    for category, _, name1, name2 in template.index:
        if category == "initial_cholcovs":
            row, col = name2.split("-")
            val = 1.0 if row == col else 0.2
        elif category == "transition":
            if "**" in name2:
                val = squares
            elif "*" in name2:
                val = 0.1
            else:
                val = 1.1 if name2 == name1 else 0.0
        else:
            val = {
                "controls": 0.1,
                "loadings": 1.0,
                "meas_sds": 0.5,
                "shock_sds": 0.3,
                "initial_states": 0.0,
                "mixture_weights": 1.0,
            }[category]
        values.append(val)
    params = template.copy()
    params["value"] = values
    if seed is not None:
        rng = np.random.default_rng(seed)
        free = template["value"].isna().to_numpy()
        params.loc[free, "value"] *= rng.uniform(0.8, 1.2, size=free.sum())
    return params


def test_gradient_matches_finite_differences_with_exploding_post_exit_prediction(
    inputs: dict,
) -> None:
    params = _params(inputs["params_template"], squares=1.0, seed=None)
    _, grad = inputs["loglike_and_gradient"](params)
    free = inputs["params_template"]["value"].isna().to_numpy()
    step = 1e-6
    numerical = []
    for i in np.flatnonzero(free):
        change = step * (np.arange(len(params)) == i)
        up = params.assign(value=params["value"] + change)
        down = params.assign(value=params["value"] - change)
        numerical.append(
            (float(inputs["loglike"](up)) - float(inputs["loglike"](down))) / (2 * step)
        )
    assert_allclose(np.asarray(grad)[free], numerical, rtol=1e-5, atol=1e-5)


def test_gradient_is_finite_with_many_periods_after_the_last_observation() -> None:
    n_periods = 14
    inputs = get_maximization_inputs(
        _model(n_periods),
        _data(n_periods),
        chs_options=CHSEstimationOptions(start_params_strategy="none"),
    )
    params = _params(inputs["params_template"], squares=1.0, seed=None)
    _, grad = inputs["loglike_and_gradient"](params)
    assert np.isfinite(np.asarray(grad)).all()


@register_params(params=("scale", "exponent"))
def _power_law(fac1, params):
    return params["scale"] * fac1 ** params["exponent"]


def test_gradient_is_finite_if_the_transition_is_undefined_at_zero() -> None:
    inputs = get_maximization_inputs(
        _model(transition=_power_law),
        _data() + 5.0,
        chs_options=CHSEstimationOptions(start_params_strategy="none"),
    )
    params = _params(inputs["params_template"], squares=0.0, seed=None)
    category = params.index.get_level_values("category")
    name2 = params.index.get_level_values("name2")
    params.loc[category == "initial_states", "value"] = 5.0
    params.loc[name2 == "scale", "value"] = 5.0**0.2
    params.loc[name2 == "exponent", "value"] = 0.8
    _, grad = inputs["loglike_and_gradient"](params)
    assert np.isfinite(np.asarray(grad)).all()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_loglikeobs_equal_reference_values(inputs: dict, seed: int) -> None:
    params = _params(inputs["params_template"], squares=0.6, seed=seed)
    expected = json.loads(REFERENCE_FILE.read_text())["loglikeobs"][str(seed)]
    assert_allclose(np.asarray(inputs["loglikeobs"](params)), expected, rtol=1e-12)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_gradient_equals_reference_values(inputs: dict, seed: int) -> None:
    params = _params(inputs["params_template"], squares=0.6, seed=seed)
    expected = json.loads(REFERENCE_FILE.read_text())["gradient"][str(seed)]
    _, grad = inputs["loglike_and_gradient"](params)
    assert_allclose(np.asarray(grad), expected, rtol=1e-10, atol=1e-12)


def test_filtered_states_are_nan_exactly_after_last_observation(inputs: dict) -> None:
    params = _params(inputs["params_template"], squares=0.6, seed=None)
    states = inputs["debug_loglike"](params)["filtered_states"]
    is_nan = states.set_index(["id", "aug_period"])[list(LATENT)].isna().all(axis=1)
    expected = pd.Series(
        [
            person in LAST_OBSERVED_PERIOD and period > LAST_OBSERVED_PERIOD[person]
            for person, period in is_nan.index
        ],
        index=is_nan.index,
    )
    pd.testing.assert_series_equal(is_nan, expected, check_names=False)


@register_params(params=("b",))
def _shifted_exponential(fac1, params):
    return 5.0 + jax.numpy.exp(params["b"] * (6.0 - fac1))


@pytest.mark.parametrize("split_dataset", [1, 3])
def test_gradient_is_finite_if_a_later_transition_overflows_at_the_frozen_state(
    split_dataset: int,
) -> None:
    """The last state of person 0 is far from where the second transition is finite."""
    index = pd.MultiIndex.from_product([range(3), range(3)], names=["id", "period"])
    data = pd.DataFrame(
        {"y": [-20.0, np.nan, np.nan, 0.0, 6.0, 6.0, 1.0, 7.0, 5.0]}, index=index
    )
    spec = FactorSpec(
        measurements=(("y",),) * 3, transition_function=_shifted_exponential
    )
    inputs = get_maximization_inputs(
        ModelSpec(factors={"fac1": spec}),
        data,
        chs_options=CHSEstimationOptions(
            start_params_strategy="none", split_dataset=split_dataset
        ),
    )
    params = inputs["params_template"].copy()
    params["value"] = [
        float(category not in {"controls", "initial_states", "transition"})
        for category, *_ in params.index
    ]
    params.loc["shock_sds", "value"] = 0.01
    params.loc[("transition", 1), "value"] = 50.0
    gradient = inputs["loglike_and_gradient"](params)[1]
    assert np.isfinite(gradient).all()

    free = np.flatnonzero(inputs["params_template"]["value"].isna())
    column = params.columns.get_loc("value")
    for i in free:
        up, down = params.copy(), params.copy()
        up.iloc[i, column] += 1e-6
        down.iloc[i, column] -= 1e-6
        slope = (inputs["loglike"](up) - inputs["loglike"](down)) / 2e-6
        assert_allclose(gradient[i], slope, rtol=1e-5, atol=1e-5)


def test_states_of_endogenous_models_have_one_row_per_person_and_period() -> None:
    """Persons count once, also if observation ends before the investment half."""
    skill = FactorSpec(measurements=(("y",),) * 2, transition_function="linear")
    investment = FactorSpec(
        measurements=(("i",), ()), is_endogenous=True, transition_function="linear"
    )
    model = ModelSpec(factors={"skill": skill, "inv": investment})
    index = pd.MultiIndex.from_product([range(3), range(2)], names=["id", "period"])
    nan = np.nan
    data = pd.DataFrame(
        {"y": [-2.0, nan, 0.0, -2.0, 2.0, 2.0], "i": [nan, nan, -2.0, nan, 2.0, nan]},
        index=index,
    )
    options = CHSEstimationOptions(start_params_strategy="none")
    params = get_maximization_inputs(model, data, chs_options=options)[
        "params_template"
    ].copy()
    # Independent standard normal factors in each period, measured with unit noise.
    unit = {"loadings", "meas_sds", "shock_sds", "mixture_weights"}
    default = [
        float(
            cat in unit or (cat == "initial_cholcovs" and len(set(n.split("-"))) == 1)
        )
        for cat, _, _, n in params.index
    ]
    params["value"] = (
        params["value"].astype(float).fillna(pd.Series(default, index=params.index))
    )
    result = get_individual_states_from_params(model, data, params, chs_options=options)
    for scale in ("anchored_states", "unanchored_states"):
        states = result[scale]["states"].set_index(["id", "period"]).sort_index()
        assert states.index.tolist() == index.tolist()
        assert_allclose(states["skill"], [-1, nan, 0, -1, 1, 1], atol=1e-12)
        assert_allclose(states["inv"], [nan, nan, -1, nan, 1, nan], atol=1e-12)
