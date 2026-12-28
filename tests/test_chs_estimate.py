"""End-to-end smoke test for `skillmodels.chs.estimate.estimate_chs`."""

import functools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import optimagic as om
import pandas as pd
import pytest

from skillmodels.chs.estimate import estimate_chs
from skillmodels.chs.maximization_inputs import get_maximization_inputs
from skillmodels.chs.options import CHSEstimationOptions
from skillmodels.chs.types import CHSEstimationResult
from skillmodels.common.config import TEST_DATA_DIR
from skillmodels.common.fixed_constraint import FixedConstraintWithValue
from skillmodels.common.measurement_models import TobitMeasurement
from skillmodels.common.model_spec import FactorSpec, ModelSpec, Normalizations
from skillmodels.common.selector import select_by_loc
from skillmodels.test_data.model2 import MODEL2

REGRESSION_VAULT = Path(__file__).parent / "regression_vault"


@pytest.fixture
def model2_data():
    data = pd.read_stata(TEST_DATA_DIR / "model2_simulated_data.dta")
    return data.set_index(["caseid", "period"])


@pytest.fixture
def anchoring_start_params():
    start_params = pd.read_csv(REGRESSION_VAULT / "one_stage_anchoring.csv")
    return start_params.set_index(["category", "period", "name1", "name2"])


def test_estimate_chs_rejects_unidentified_model_by_default(model2_data):
    """The identification gate fires before estimation on an unanchored model.

    MODEL2 normalizes its period-0 loadings but leaves the measurement
    intercepts free and runs a single mixture component, so its initial latent
    mean is a free parameter with no location anchor — a common shift of the
    latent mean against the intercepts leaves the likelihood unchanged. With the
    default `require_initial_anchors=True`, `estimate_chs` refuses to run it.
    """
    with pytest.raises(ValueError, match="not anchored"):
        estimate_chs(
            MODEL2,
            model2_data,
            CHSEstimationOptions(start_params_strategy="none"),
        )


def test_estimate_chs_returns_conforming_result(model2_data, anchoring_start_params):
    """Converge from the known optimum to a conforming `CHSEstimationResult`.

    Starting at the regression-vault optimum keeps the run cheap: the
    optimiser terminates almost immediately. `start_params_strategy="none"`
    skips the (slow) AMN/Spearman seeding since full start values are
    supplied. MODEL2 follows the CHS convention of a free initial latent mean
    (seeded to 0) rather than an intercept normalization, so it is
    intentionally location-under-identified and the identification gate is
    disabled via `require_initial_anchors=False`.
    """
    result = estimate_chs(
        MODEL2,
        model2_data,
        CHSEstimationOptions(start_params_strategy="none"),
        start_params=anchoring_start_params,
        require_initial_anchors=False,
    )

    assert isinstance(result, CHSEstimationResult)
    assert result.success
    assert np.isfinite(result.loglikelihood)
    assert result.md_criterion is None
    assert result.model_spec is MODEL2
    assert "value" in result.params.columns


def test_estimate_chs_provides_ml_inference(model2_data, anchoring_start_params):
    """`estimate_chs` drives `estimate_ml`, so the result carries inference.

    The result exposes the estimagic `LikelihoodResult`, from which standard
    errors (and covariances, summaries) are available — the reason apps that
    need inference can adopt `estimate_chs` instead of hand-rolling
    `estimate_ml` on top of `get_maximization_inputs`.

    MODEL2 is intentionally location-under-identified (free initial mean,
    CHS convention), so the identification gate is disabled here.
    """
    result = estimate_chs(
        MODEL2,
        model2_data,
        CHSEstimationOptions(start_params_strategy="none"),
        start_params=anchoring_start_params,
        require_initial_anchors=False,
    )

    assert result.likelihood_result is not None
    standard_errors = result.likelihood_result.se()
    assert standard_errors is not None


def test_estimate_chs_enforces_user_fixed_constraint_value(
    model2_data, anchoring_start_params
):
    """A user `FixedConstraintWithValue` fixes the param at its requested value.

    `om.FixedConstraint` pins a parameter at its *start* value, so the wrapper's
    `.value` only takes effect if `estimate_chs` writes it into the start vector.
    User `constraints=` are merged after `get_maximization_inputs` (which only
    enforces the internal fixed constraints), so without an explicit enforce the
    parameter was silently fixed at the seeded start value, not the requested
    value.

    MODEL2 is intentionally location-under-identified (free initial mean,
    CHS convention), so the identification gate is disabled here.
    """
    loc = ("controls", 0, "y1", "x1")
    start_value = float(anchoring_start_params.loc[loc, "value"])
    target = start_value - 2.0  # clearly different from the seeded start value

    result = estimate_chs(
        MODEL2,
        model2_data,
        CHSEstimationOptions(start_params_strategy="none"),
        start_params=anchoring_start_params,
        constraints=[FixedConstraintWithValue(loc=loc, value=target)],
        require_initial_anchors=False,
    )

    assert result.params.loc[loc, "value"] == pytest.approx(target)


def test_estimate_chs_forwards_error_handling(
    model2_data, anchoring_start_params, monkeypatch
):
    """`error_handling` reaches optimagic so failed evaluations can be penalised."""
    captured = {}

    def fake_maximize(**kwargs):
        captured.update(kwargs)
        raise StopIteration

    monkeypatch.setattr("skillmodels.chs.estimate.om.maximize", fake_maximize)
    with pytest.raises(StopIteration):
        estimate_chs(
            MODEL2,
            model2_data,
            CHSEstimationOptions(
                start_params_strategy="none", error_handling="continue"
            ),
            start_params=anchoring_start_params,
            require_initial_anchors=False,
        )
    assert captured["error_handling"] == "continue"


@pytest.mark.parametrize(
    ("algorithm", "match"),
    [
        ("bhhh", "scalar functions"),
        ("scipy_ls_lm", "scalar functions"),
        ("x", "has no"),
    ],
)
def test_estimate_chs_rejects_unsupported_algorithms(
    model2_data, anchoring_start_params, algorithm, match
):
    with pytest.raises(ValueError, match=match):
        estimate_chs(
            MODEL2,
            model2_data,
            CHSEstimationOptions(
                start_params_strategy="none", optimizer_algorithm=algorithm
            ),
            start_params=anchoring_start_params,
            require_initial_anchors=False,
        )


def test_estimate_chs_rejects_algorithms_that_are_not_installed(
    model2_data, monkeypatch
):
    def fail(*_args, **_kwargs):
        raise AssertionError

    monkeypatch.setattr("skillmodels.chs.estimate.AVAILABLE_ALGORITHMS", {})
    monkeypatch.setattr("skillmodels.chs.estimate.get_maximization_inputs", fail)
    with pytest.raises(ValueError, match="'fides' is not installed"):
        estimate_chs(
            MODEL2,
            model2_data,
            CHSEstimationOptions(optimizer_algorithm="fides"),
            require_initial_anchors=False,
        )


@pytest.mark.parametrize(
    ("estimate_ml_options", "uses_scores"),
    [({}, True), ({"jacobian": None}, False)],
)
def test_estimate_chs_gives_inference_the_scores(
    model2_data, anchoring_start_params, monkeypatch, estimate_ml_options, uses_scores
):
    """Inference uses the scores unless `estimate_ml_options` asks otherwise."""
    captured = {}

    def fake_estimate_ml(**kwargs):
        captured.update(kwargs)
        raise StopIteration

    monkeypatch.setattr(
        "skillmodels.chs.estimate.om.maximize",
        lambda **kwargs: SimpleNamespace(params=kwargs["params"]),
    )
    monkeypatch.setattr("skillmodels.chs.estimate.estimate_ml", fake_estimate_ml)
    with pytest.raises(StopIteration):
        estimate_chs(
            MODEL2,
            model2_data,
            CHSEstimationOptions(
                start_params_strategy="none", estimate_ml_options=estimate_ml_options
            ),
            start_params=anchoring_start_params,
            require_initial_anchors=False,
        )
    if uses_scores:
        params = captured["params"]
        scores = captured["jacobian"](params)
        assert scores.shape == (len(model2_data.index.unique("caseid")), len(params))
    else:
        assert captured["jacobian"] is None


def test_estimate_chs_gives_inference_for_one_person_and_one_free_parameter():
    """The information of one person is the square of the score."""
    model = ModelSpec(
        factors={
            "f": FactorSpec(
                measurements=(("y",),) * 2,
                normalizations=Normalizations(
                    loadings=({"y": 1.0},) * 2, intercepts=({"y": 0.0},) * 2
                ),
                transition_function="linear",
            )
        },
        # Gaussian measurements without variance in the data are not allowed.
        measurement_models={"y": TobitMeasurement(lower=-4.0)},
    )
    data = pd.DataFrame(
        {"y": [0.0, 3.0]},
        index=pd.MultiIndex.from_product([[0], range(2)], names=["id", "period"]),
    )
    options = CHSEstimationOptions(start_params_strategy="none")
    # Slope 0 and unit shocks and errors, so that y_1 has the variance 2.
    start = get_maximization_inputs(model, data, chs_options=options)["params_template"]
    category = start.index.get_level_values("category")
    start["value"] = (~category.isin(["controls", "initial_states"])).astype(float)
    start.loc["transition", "value"] = 0.0
    free = ("transition", 0, "f", "constant")
    implied = category.isin(["controls", "loadings", "mixture_weights"])
    result = estimate_chs(
        model,
        data,
        options,
        start_params=start,
        fixed_params=start.loc[~implied, ["value"]].drop(index=[free]),
        upper_bounds=pd.Series([1.0], index=start.loc[[free]].index),
    )
    # At the bound 1, the score is (3 - 1) / 2 = 1.
    assert result.params.loc[free, "value"] == pytest.approx(1.0)
    assert result.likelihood_result.se().loc[free, "value"] == pytest.approx(1.0)


def test_standard_errors_from_scores_equal_those_from_numerical_derivatives(
    monkeypatch,
):
    """Compare them with tied and fixed parameters, which change the columns."""
    monkeypatch.setattr(
        "skillmodels.chs.estimate.om.maximize",
        lambda **kwargs: SimpleNamespace(params=kwargs["params"], success=True),
    )
    model, data, start = _one_factor_model()
    tied = [("meas_sds", t, "y2", "-") for t in range(2)]
    results = [
        estimate_chs(
            model,
            data,
            CHSEstimationOptions(
                start_params_strategy="none", estimate_ml_options=options
            ),
            start_params=start,
            fixed_params=start.query("category == 'meas_sds' and name1 == 'y3'")[
                ["value"]
            ],
            constraints=[
                om.EqualityConstraint(selector=lambda params: params.loc[tied])
            ],
        ).likelihood_result
        for options in ({}, {"jacobian": None})
    ]
    by_scores, numerical = (result.se()["value"] for result in results)
    # estimagic reports the standard error of tied parameters at the first one.
    assert by_scores[tied].notna().tolist() == [True, False]
    assert by_scores.notna().sum() > 10
    pd.testing.assert_series_equal(by_scores, numerical, rtol=1e-4)


def test_estimate_at_the_bound_of_a_linear_constraint_is_not_lost():
    """The weighted sum of the estimates exceeds the bound by a rounding error."""
    model, data, start = _one_factor_model()
    names = [("loadings", t, y, "f") for t, y in ((0, "y2"), (0, "y3"), (1, "y2"))]
    start.loc[names, "value"] = 0.85
    weights = [0.86, 0.453, 0.544]
    upper = 0.9 * sum(weights)
    result = estimate_chs(
        model,
        data,
        CHSEstimationOptions(start_params_strategy="none"),
        start_params=start,
        constraints=[
            om.LinearConstraint(
                selector=lambda params: params.loc[names],
                weights=weights,
                upper_bound=upper,
            )
        ],
    )
    assert result.params.loc[names, "value"] @ weights == pytest.approx(upper)
    assert result.likelihood_result.se(seed=0)["value"].notna().sum() > 10


def test_log_options_reach_the_optimizer(monkeypatch):
    captured = {}

    def fake_maximize(**kwargs):
        captured.update(kwargs)
        raise StopIteration

    monkeypatch.setattr("skillmodels.chs.estimate.om.maximize", fake_maximize)
    logging = {"logging": "x.db", "log_options": {"if_database_exists": "replace"}}
    model, data, start = _one_factor_model()
    with pytest.raises(StopIteration):
        estimate_chs(
            model,
            data,
            CHSEstimationOptions(
                start_params_strategy="none", estimate_ml_options=logging
            ),
            start_params=start,
        )
    assert {key: captured[key] for key in logging} == logging


def test_scores_warn_if_they_are_not_finite():
    model, data, params = _one_factor_model()
    inputs = get_maximization_inputs(
        model, data, chs_options=CHSEstimationOptions(start_params_strategy="none")
    )
    params.loc[("transition", 0, "f", "f"), "value"] = np.nan
    with pytest.warns(UserWarning, match="Standard errors that are based on"):
        inputs["scores"](params)


def _one_factor_model():
    """Return a model with unit loadings and SDs, data for it and its parameters."""
    names = ("y1", "y2", "y3")
    model = ModelSpec(
        factors={
            "f": FactorSpec(
                measurements=(names,) * 2,
                normalizations=Normalizations(
                    loadings=({"y1": 1.0},) * 2, intercepts=({"y1": 0.0},) * 2
                ),
                transition_function="linear",
            )
        }
    )
    rng = np.random.default_rng(0)
    first = rng.normal(size=300)
    states = np.column_stack([first, 0.5 * first + rng.normal(size=300)]).ravel()
    data = pd.DataFrame(
        states[:, None] + rng.normal(size=(600, 3)),
        columns=names,
        index=pd.MultiIndex.from_product(
            [range(300), range(2)], names=["id", "period"]
        ),
    )
    params = get_maximization_inputs(
        model, data, chs_options=CHSEstimationOptions(start_params_strategy="none")
    )["params_template"]
    unit = ("loadings", "meas_sds", "shock_sds", "initial_cholcovs", "mixture_weights")
    params["value"] = params.index.get_level_values(0).isin(unit).astype(float)
    params.loc[("transition", 0, "f", "f"), "value"] = 0.5
    return model, data, params


def test_estimate_chs_applies_lower_bounds_and_clips_start(
    model2_data, anchoring_start_params, monkeypatch
):
    """`lower_bounds` tightens the template bounds; the start moves onto them."""
    captured = {}

    def fake_maximize(**kwargs):
        captured.update(kwargs)
        raise StopIteration

    loc = anchoring_start_params.query("category == 'meas_sds'").index[:1]
    start = anchoring_start_params.copy()
    start.loc[loc, "value"] = 0.05
    lower_bounds = pd.Series(0.1, index=loc)

    monkeypatch.setattr("skillmodels.chs.estimate.om.maximize", fake_maximize)
    with pytest.raises(StopIteration):
        estimate_chs(
            MODEL2,
            model2_data,
            CHSEstimationOptions(start_params_strategy="none"),
            start_params=start,
            lower_bounds=lower_bounds,
            require_initial_anchors=False,
        )
    assert captured["bounds"].lower.loc[loc].tolist() == [0.1]
    assert captured["params"].loc[loc, "value"].tolist() == [0.1]
    other = captured["bounds"].lower.drop(loc)
    assert other[np.isfinite(other)].max() < 0.1


@pytest.mark.parametrize("argument", ["lower_bounds", "upper_bounds"])
def test_estimate_chs_rejects_bounds_of_unknown_parameters(
    argument, model2_data, anchoring_start_params
):
    index = pd.MultiIndex.from_tuples(
        [("meas_sds", 0, "misspelt", "-")], names=anchoring_start_params.index.names
    )
    bounds = pd.Series(0.1, index=index)
    with pytest.raises(KeyError, match="misspelt"):
        estimate_chs(
            MODEL2,
            model2_data,
            CHSEstimationOptions(start_params_strategy="none"),
            start_params=anchoring_start_params,
            require_initial_anchors=False,
            lower_bounds=bounds if argument == "lower_bounds" else None,
            upper_bounds=bounds if argument == "upper_bounds" else None,
        )


def test_estimate_chs_lower_bounds_can_remove_a_bound(
    model2_data, anchoring_start_params, monkeypatch
):
    """A `-inf` entry in `lower_bounds` replaces the template's bound."""
    captured = {}

    def fake_maximize(**kwargs):
        captured.update(kwargs)
        raise StopIteration

    loc = anchoring_start_params.query("category == 'meas_sds'").index[:1]
    monkeypatch.setattr("skillmodels.chs.estimate.om.maximize", fake_maximize)
    with pytest.raises(StopIteration):
        estimate_chs(
            MODEL2,
            model2_data,
            CHSEstimationOptions(start_params_strategy="none"),
            start_params=anchoring_start_params,
            lower_bounds=pd.Series(-np.inf, index=loc),
            require_initial_anchors=False,
        )
    assert captured["bounds"].lower.loc[loc].tolist() == [-np.inf]


def test_estimate_chs_applies_upper_bounds_and_clips_start(
    model2_data, anchoring_start_params, monkeypatch
):
    """`upper_bounds` replaces the template bounds; the start moves onto them."""
    captured = {}

    def fake_maximize(**kwargs):
        captured.update(kwargs)
        raise StopIteration

    loc = pd.MultiIndex.from_tuples(
        [("controls", 0, "y1", "x1")], names=anchoring_start_params.index.names
    )
    start = anchoring_start_params.copy()
    start.loc[loc, "value"] = 0.5
    monkeypatch.setattr("skillmodels.chs.estimate.om.maximize", fake_maximize)
    with pytest.raises(StopIteration):
        estimate_chs(
            MODEL2,
            model2_data,
            CHSEstimationOptions(start_params_strategy="none"),
            start_params=start,
            upper_bounds=pd.Series(0.0, index=loc),
            require_initial_anchors=False,
        )
    assert captured["bounds"].upper.loc[loc].tolist() == [0.0]
    assert captured["params"].loc[loc, "value"].tolist() == [0.0]


def test_estimate_chs_moves_start_onto_linear_equalities(
    model2_data, anchoring_start_params, monkeypatch
):
    """Start values satisfy user `LinearConstraint` equalities (a linear trend)."""
    captured = {}

    def fake_maximize(**kwargs):
        captured.update(kwargs)
        raise StopIteration

    sds = anchoring_start_params.query("category == 'meas_sds' & name1 == 'y1'").index
    start = anchoring_start_params.copy()
    start.loc[sds, "value"] = np.linspace(0.5, 1.5, len(sds)) ** 2
    constraints: list[om.constraints.Constraint] = [
        om.LinearConstraint(
            selector=functools.partial(select_by_loc, loc=list(sds[t : t + 3])),
            weights=np.array([1.0, -2.0, 1.0]),
            value=0.0,
        )
        for t in range(len(sds) - 2)
    ]
    monkeypatch.setattr("skillmodels.chs.estimate.om.maximize", fake_maximize)
    with pytest.raises(StopIteration):
        estimate_chs(
            MODEL2,
            model2_data,
            CHSEstimationOptions(start_params_strategy="none"),
            start_params=start,
            constraints=constraints,
            lower_bounds=pd.Series(-np.inf, index=sds),
            require_initial_anchors=False,
        )
    values = captured["params"].loc[sds, "value"].to_numpy()
    np.testing.assert_allclose(np.diff(values, n=2), 0.0, atol=1e-12)
