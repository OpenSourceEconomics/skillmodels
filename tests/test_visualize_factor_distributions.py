"""Tests for visualize factor distributions."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import gaussian_kde, norm

from skillmodels.chs.maximization_inputs import get_maximization_inputs
from skillmodels.common.config import TEST_DATA_DIR
from skillmodels.common.individual_states import get_individual_states_from_params
from skillmodels.common.simulate_data import simulate_dataset
from skillmodels.common.visualize_factor_distributions import (
    bivariate_density_contours,
    bivariate_density_surfaces,
    combine_distribution_plots,
    get_bivariate_density_data,
    get_univariate_density_data,
    univariate_densities,
)
from skillmodels.test_data.model2 import MODEL2, MODEL2_CHS_OPTIONS

REGRESSION_VAULT = Path(__file__).parent / "regression_vault"


def _load_model2_filtered() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (data, params, anchored_states) for MODEL2."""
    params = pd.read_csv(REGRESSION_VAULT / "one_stage_anchoring.csv")
    params = params.set_index(["category", "period", "name1", "name2"])

    data = pd.read_stata(TEST_DATA_DIR / "model2_simulated_data.dta")
    data = data.set_index(["caseid", "period"])

    max_inputs = get_maximization_inputs(MODEL2, data, chs_options=MODEL2_CHS_OPTIONS)
    params = params.loc[max_inputs["params_template"].index]

    states = get_individual_states_from_params(
        model_spec=MODEL2, data=data, params=params, chs_options=MODEL2_CHS_OPTIONS
    )["anchored_states"]["states"]
    return data, params, states


def test_visualize_factor_distributions_runs_with_filtered_states() -> None:
    data, _params, states = _load_model2_filtered()
    kde = univariate_densities(
        data=data,
        model_spec=MODEL2,
        period=1,
        filtered_states=states,
    )
    contours = bivariate_density_contours(
        data=data,
        model_spec=MODEL2,
        period=1,
        filtered_states=states,
    )
    surfaces = bivariate_density_surfaces(
        data=data,
        model_spec=MODEL2,
        period=1,
        filtered_states=states,
    )
    combine_distribution_plots(
        kde_plots=kde,
        contour_plots=contours,
        surface_plots=surfaces,
    )


def test_visualize_factor_distributions_runs_with_simulated_states() -> None:
    data, params, _ = _load_model2_filtered()

    latent_data = simulate_dataset(MODEL2, params, data=data, policies=None)[
        "aug_unanchored_states"
    ]["states"]

    kde = univariate_densities(
        data=data,
        model_spec=MODEL2,
        period=1,
        filtered_states=latent_data,
    )
    contours = bivariate_density_contours(
        data=data,
        model_spec=MODEL2,
        period=1,
        filtered_states=latent_data,
    )
    combine_distribution_plots(
        kde_plots=kde,
        contour_plots=contours,
        surface_plots=None,
    )


def test_visualize_factor_distributions_with_period_indexed_states() -> None:
    """Visualisation with states indexed by (id, period) without aug_period.

    Mimics a downstream pipeline that has already mapped aug_period to
    period and dropped the aug_period column.
    """
    data, _params, states = _load_model2_filtered()
    states = states.set_index(["id", "period"])

    kde = univariate_densities(
        data=data,
        model_spec=MODEL2,
        period=1,
        filtered_states=states,
    )
    contours = bivariate_density_contours(
        data=data,
        model_spec=MODEL2,
        period=1,
        filtered_states=states,
    )
    combine_distribution_plots(
        kde_plots=kde,
        contour_plots=contours,
        surface_plots=None,
    )


def test_bivariate_density_contours_put_first_factor_on_x_axis() -> None:
    """Contour value at (x[col], y[row]) is the KDE of (first, second) factor there."""
    data, _params, states = _load_model2_filtered()
    contours = bivariate_density_contours(
        data=data,
        model_spec=MODEL2,
        period=1,
        filtered_states=states,
        n_points=7,
    )
    (fac_x, fac_y), fig = next(iter(contours.items()))
    trace = fig.data[0]
    period_states = states.query("period == 1")
    kernel = gaussian_kde(np.vstack([period_states[fac_x], period_states[fac_y]]))
    xx, yy = np.meshgrid(trace.x, trace.y)
    expected = kernel(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    np.testing.assert_allclose(np.asarray(trace.z), expected, rtol=1e-10)


@pytest.mark.filterwarnings("error:Plotting univariate density failed")
@pytest.mark.parametrize("curve_type", ["kde", "normal"])
def test_univariate_densities_draw_a_density_that_integrates_to_one(curve_type) -> None:
    """Every factor's figure holds a histogram, a density curve and a rug."""
    data, _params, states = _load_model2_filtered()
    figures = univariate_densities(
        data=data,
        model_spec=MODEL2,
        period=1,
        filtered_states=states,
        show_hist=True,
        show_rug=True,
        curve_type=curve_type,
    )
    assert set(figures) == {"fac1", "fac2", "fac3"}
    for fig in figures.values():
        histogram, curve, rug = fig.data
        assert histogram.type == "histogram"
        assert len(rug.x) == len(histogram.x)
        area = np.trapezoid(curve.y, curve.x)
        assert area == pytest.approx(1, abs=0.005)
        if curve_type == "normal":
            expected = norm.pdf(curve.x, np.mean(histogram.x), np.std(histogram.x))
            np.testing.assert_allclose(curve.y, expected, rtol=1e-6)


@pytest.mark.filterwarnings("error:.*plot.* failed", "error:.*Plotting.* failed")
def test_density_plots_skip_persons_without_filtered_states() -> None:
    """Filtered states are missing after a person's last observation."""
    data, _params, states = _load_model2_filtered()
    states = states.copy()
    factors = list(MODEL2.factors)
    first_person = states.reset_index()["id"].to_numpy() == 0
    states.loc[first_person, factors] = np.nan
    densities = univariate_densities(
        data=data, model_spec=MODEL2, period=1, filtered_states=states
    )
    contours = bivariate_density_contours(
        data=data, model_spec=MODEL2, period=1, filtered_states=states, n_points=5
    )
    surfaces = bivariate_density_surfaces(
        data=data, model_spec=MODEL2, period=1, filtered_states=states, n_points=5
    )
    for fig in densities.values():
        assert len(fig.data)
    for fig in (*contours.values(), *surfaces.values()):
        assert np.isfinite(np.asarray(fig.data[0].z, dtype=float)).all()


def test_density_data_are_the_points_of_the_figures() -> None:
    data, _params, states = _load_model2_filtered()
    kwargs: dict[str, Any] = {
        "data": data,
        "model_spec": MODEL2,
        "period": 1,
        "filtered_states": {"a": states, "b": states.assign(fac1=2 * states["fac1"])},
    }
    curves = get_univariate_density_data(**kwargs).groupby(["factor", "scenario"])
    figures = univariate_densities(**kwargs)
    assert len(curves) == 6
    for (factor, scenario), curve in curves:
        (trace,) = (t for t in figures[str(factor)].data if t.name == scenario)
        np.testing.assert_array_equal(trace.x, curve["value"])
        np.testing.assert_array_equal(trace.y, curve["density"])

    grids = get_bivariate_density_data(**kwargs, n_points=7)
    figures = bivariate_density_contours(**kwargs, n_points=7)
    assert len(grids) == 3 * 2 * 7**2
    for (fac_1, fac_2), pair in grids.groupby(["factor_1", "factor_2"]):
        for trace, (_, grid) in zip(
            figures[(str(fac_1), str(fac_2))].data,
            pair.groupby("scenario"),
            strict=True,
        ):
            table = grid.pivot_table(
                index="value_2", columns="value_1", values="density"
            )
            np.testing.assert_array_equal(trace.x, table.columns)
            np.testing.assert_array_equal(trace.y, table.index)
            np.testing.assert_allclose(trace.z, table, rtol=1e-12)


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e4])
def test_density_grids_do_not_contain_the_extreme_values(scale) -> None:
    """The grid covers the tails and starts and ends at round numbers."""
    data, _params, states = _load_model2_filtered()
    states = states.assign(**{fac: scale * states[fac] for fac in MODEL2.factors})
    kwargs: dict[str, Any] = {
        "data": data,
        "model_spec": MODEL2,
        "period": 1,
        "filtered_states": states,
    }
    curves = get_univariate_density_data(**kwargs)
    grids = get_bivariate_density_data(**kwargs, n_points=9)
    for factor, grid in (
        ("fac1", curves.query("factor == 'fac1'")["value"]),
        ("fac1", grids.query("factor_1 == 'fac1'")["value_1"]),
    ):
        sample = states.query("period == 1")[factor]
        bandwidth = sample.std() * len(sample) ** (-1 / 5)
        for limit, extreme in (
            (-grid.min(), -sample.min()),
            (grid.max(), sample.max()),
        ):
            assert limit > extreme + 2.9 * bandwidth
            assert float(f"{limit:.3g}") == pytest.approx(limit, rel=1e-12)
