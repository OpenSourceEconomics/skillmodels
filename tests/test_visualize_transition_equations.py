"""Tests for visualize transition equations."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from skillmodels import CorrectionSpec, FactorSpec, ModelSpec, Normalizations
from skillmodels.chs.maximization_inputs import get_maximization_inputs
from skillmodels.chs.options import CHSEstimationOptions
from skillmodels.common.config import TEST_DATA_DIR
from skillmodels.common.individual_states import get_individual_states_from_params
from skillmodels.common.process_model import process_model
from skillmodels.common.visualize_transition_equations import (
    _get_state_ranges,
    _get_states_data,
    _prepare_data_for_one_plot_average_2d,
    combine_transition_plots,
    get_transition_plot_data,
    get_transition_plots,
)
from skillmodels.test_data.model2 import MODEL2, MODEL2_CHS_OPTIONS

REGRESSION_VAULT = Path(__file__).parent / "regression_vault"


def test_visualize_transition_equations_runs() -> None:
    model = MODEL2.with_added_observed_factors("ob1")

    params = pd.read_csv(REGRESSION_VAULT / "one_stage_anchoring.csv")
    params = params.set_index(["category", "period", "name1", "name2"])

    data = pd.read_stata(TEST_DATA_DIR / "model2_simulated_data.dta")
    data = data.set_index(["caseid", "period"])
    data["ob1"] = 0

    max_inputs = get_maximization_inputs(model, data, chs_options=MODEL2_CHS_OPTIONS)
    full_index = max_inputs["params_template"].index
    params = params.reindex(full_index)
    params["value"] = params["value"].fillna(0)

    states = get_individual_states_from_params(
        model_spec=model, data=data, params=params, chs_options=MODEL2_CHS_OPTIONS
    )["anchored_states"]["states"]

    subplots = get_transition_plots(
        model_spec=model,
        params=params,
        period=0,
        quantiles_of_other_factors=[0.1, 0.25, 0.5, 0.75, 0.9],
        filtered_states=states,
        data=data,
    )
    # A copy of a Plotly figure holds its points in an encoded form.
    assert all(isinstance(fig.data[0].x, np.ndarray) for fig in subplots.values())
    combine_transition_plots(subplots)

    subplots = get_transition_plots(
        model_spec=model,
        params=params,
        period=0,
        quantiles_of_other_factors=None,
        filtered_states=states,
        data=data,
    )
    combine_transition_plots(subplots)

    # `periods` may be a numpy array (apps pass `model.periods`, an ndarray).
    # Regression for a beartype DiagnosticsCallError when the public hint was the
    # strict `Sequence[int]`, which rejects an ndarray at the call boundary.
    subplots = get_transition_plots(
        model_spec=model,
        params=params,
        periods=np.array([0, 1]),
        filtered_states=states,
        data=data,
    )
    combine_transition_plots(subplots)

    # Each line of a figure is one period and quantile of the data behind it.
    plot_data = get_transition_plot_data(
        model_spec=model,
        params=params,
        periods=[0, 1],
        filtered_states=states,
        data=data,
    )
    assert len(plot_data) == len(subplots) * 2 * 3 * 50
    for (input_factor, output_factor), fig in subplots.items():
        lines = plot_data.query(
            f"input_factor == '{input_factor}' and output_factor == '{output_factor}'"
        ).groupby(["period", "quantile"])
        assert len(fig.data) == len(lines) == 6
        for trace, (_, line) in zip(fig.data, lines, strict=True):
            np.testing.assert_array_equal(trace.x, line["input"])
            np.testing.assert_array_equal(trace.y, line["output"])


def _correction_model() -> ModelSpec:
    """Small correction model: fac1/fac2 states, `inv` endogenous, instrument z1."""
    state_norm = Normalizations(
        loadings=({"y1": 1}, {"y1": 1}, {"y1": 1}), intercepts=({}, {}, {})
    )
    fac2_norm = Normalizations(
        loadings=({"w1": 1}, {"w1": 1}, {"w1": 1}), intercepts=({}, {}, {})
    )
    inv_norm = Normalizations(
        loadings=({"yi1": 1}, {"yi1": 1}, {}), intercepts=({}, {}, {})
    )
    factors = {
        "fac1": FactorSpec(
            measurements=(("y1", "y2", "y3"),) * 3,
            normalizations=state_norm,
            transition_function="linear",
        ),
        "fac2": FactorSpec(
            measurements=(("w1", "w2", "w3"),) * 3,
            normalizations=fac2_norm,
            transition_function="linear",
        ),
        "inv": FactorSpec(
            # Endogenous factor must NOT be measured in the last period.
            measurements=(("yi1", "yi2", "yi3"), ("yi1", "yi2", "yi3"), ()),
            normalizations=inv_norm,
            is_endogenous=True,
            transition_function="linear",
            correction=CorrectionSpec(
                state_predictors=("fac1", "fac2"),
                instruments=("z1",),
                targets=("fac1", "fac2"),
            ),
        ),
    }
    return ModelSpec(factors=factors, observed_factors=("z1",))


_CORRECTION_MEAS_COLS = ("y1", "y2", "y3", "w1", "w2", "w3", "yi1", "yi2", "yi3")


def _correction_panel(n_obs: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    index = pd.MultiIndex.from_product(
        [np.arange(n_obs), [0, 1, 2]], names=["caseid", "period"]
    )
    panel = pd.DataFrame(index=index)
    panel["z1"] = rng.normal(size=len(index))
    for col in _CORRECTION_MEAS_COLS:
        panel[col] = rng.normal(size=len(index))
    return panel


def test_get_transition_plots_runs_for_correction_model() -> None:
    """Transition plots evaluate a correction target's full cf DAG.

    For a target factor the individual transition function is the grafted DAG
    that reads the reserved first-stage (`__first_stage_<inv>__`) and kappa
    (`__kappa_<target>__`) coefficient keys on top of its own production
    coefficients. The plotting helper must forward all transition keys, or
    evaluating the transition raises `KeyError` on the first-stage betas.
    """
    model = _correction_model()
    panel = _correction_panel()
    template = get_maximization_inputs(
        model,
        panel,
        chs_options=CHSEstimationOptions(start_params_strategy="spearman"),
    )["params_template"]
    assert not template["value"].isna().any()

    states = get_individual_states_from_params(
        model_spec=model,
        data=panel,
        params=template,
        chs_options=CHSEstimationOptions(),
    )["anchored_states"]["states"]

    plots = get_transition_plots(
        model_spec=model,
        params=template,
        period=0,
        quantiles_of_other_factors=None,
        filtered_states=states,
        data=panel,
    )
    # A target factor's plot exists -> its cf-corrected transition evaluated.
    assert ("inv", "fac1") in plots


def test_get_state_ranges_adds_factors_missing_from_given_ranges() -> None:
    # Callers pass ranges of the latent factors; observed factors are inputs too.
    states = pd.DataFrame(
        {"aug_period": [0, 0, 1, 1], "fac1": [0.0, 1.0, 2.0, 3.0], "obs": [5, 7, 6, 9]}
    )
    given = {"fac1": pd.DataFrame({"minimum": [-1.0], "maximum": [1.0]})}
    ranges = _get_state_ranges(
        state_ranges=frozendict(given), states_data=states, all_factors=("fac1", "obs")
    )
    assert ranges["fac1"] is given["fac1"]
    assert ranges["obs"]["maximum"].tolist() == [7, 9]


def test_average_over_draws_skips_persons_with_a_missing_factor() -> None:
    # Observed factors can be missing; a draw with a NaN would make every mean NaN.
    states = pd.DataFrame(
        {
            "aug_period": [0] * 4,
            "fac1": [0.0, 1.0, 2.0, 3.0],
            "obs": [1.0, np.nan, 1.0, 1.0],
        }
    )
    ranges = {"fac1": pd.DataFrame({"minimum": [0.0], "maximum": [1.0]})}
    out = _prepare_data_for_one_plot_average_2d(
        states_data=states,
        state_ranges=frozendict(ranges),
        aug_period=0,
        input_factor="fac1",
        n_points=3,
        n_draws=10,
        transition_function=lambda _params, x: x.sum(axis=1),
        transition_params=frozendict({}),
        all_factors=("fac1", "obs"),
    )
    assert out["output"].tolist() == [1.0, 1.5, 2.0]


def test_states_data_keep_missing_observed_factors_missing() -> None:
    # Fill means are not draws from the distribution of the observed factor.
    model = ModelSpec(
        factors={
            "fac1": FactorSpec(
                measurements=(("m1", "m2"),) * 2, transition_function="linear"
            )
        },
        observed_factors=("obs",),
        missing_observed_factor_moments={"obs": ("obs_mean", "obs_var")},
    )
    index = pd.MultiIndex.from_product([[7, 8], [2010, 2012]], names=["id", "year"])
    data = pd.DataFrame(
        {"m1": 0.0, "m2": 0.0, "obs_mean": 9.0, "obs_var": 1.0}, index=index
    )
    data["obs"] = [np.nan, 1.0, 2.0, 3.0]
    states = pd.DataFrame({"id": [0, 0, 1, 1], "aug_period": [0, 1, 0, 1], "fac1": 0.5})
    merged = _get_states_data(
        model=process_model(model),
        period=0,
        data=data,
        states=states[states["aug_period"] == 0],
        observed_factors=("obs",),
    )
    np.testing.assert_array_equal(merged["obs"], [np.nan, 2.0])


def test_combine_transition_plots_takes_one_factor_as_str() -> None:
    plots = {
        (column, row): go.Figure(go.Scatter(x=[0, 1], y=[0, 1]))
        for column in ("fac1", "fac2")
        for row in ("fac1", "fac2")
    }
    fig = combine_transition_plots(plots, column_order="fac1", row_order="fac2")
    assert len(fig.data) == 1
