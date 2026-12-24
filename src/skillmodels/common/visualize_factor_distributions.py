"""Functions to visualize distributions of latent factors."""

import itertools
import warnings
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from numpy.typing import NDArray
from plotly.subplots import make_subplots
from scipy.stats import gaussian_kde, norm

from skillmodels._beartype_conf import DIAGNOSTICS_CONF, entry_point
from skillmodels._typing import KeywordArguments, LooseKeywordArguments, Names
from skillmodels.common.model_spec import ModelSpec
from skillmodels.common.process_model import process_model
from skillmodels.common.types import ProcessedModel
from skillmodels.common.utils_plotting import get_layout_kwargs, get_make_subplot_kwargs


@entry_point(DIAGNOSTICS_CONF)
def combine_distribution_plots(
    kde_plots: Mapping[str, go.Figure],
    contour_plots: Mapping[tuple[str, str], go.Figure],
    surface_plots: Mapping[tuple[str, str], go.Figure] | None = None,
    factor_order: Names | None = None,
    factor_mapping: Mapping[str, str] | None = None,
    make_subplot_kwargs: LooseKeywordArguments | None = None,
    *,
    sharex: bool = False,
    sharey: bool = False,
    line_width: float = 1.5,
    showlegend: bool = False,
    layout_kwargs: LooseKeywordArguments | None = None,
    legend_kwargs: LooseKeywordArguments | None = None,
    title_kwargs: LooseKeywordArguments | None = None,
    eye_x: float = 2.2,
    eye_y: float = 2.2,
    eye_z: float = 1.0,
) -> go.Figure:
    """Combine individual plots into figure with subplots.

    Uses dictionary with plotly images as values to build plotly Figure with subplots.

    Args:
        kde_plots: Dictionary with plots of indivudal factor kde plots.
        contour_plots: Dictionary with plots of pairwise factor density
            contours.
        surface_plots: Dictionary with plots of pairwise factor density
            3d plots.
        factor_order: List of factor names to define the order of
            subplots. If None, uses the order from kde_plots keys.
        make_subplot_kwargs: Dictionary of keyword arguments used
            to instantiate plotly Figure with multiple subplots. Is used to define
            properties such as, for example, the spacing between subplots. If None,
            default arguments defined in the function are used.
        factor_mapping: Dictionary to change displayed factor names.
        sharex: Whether to share the properties of x-axis across subplots.
            Default False.
        sharey: Whether to share the properties ofy-axis across subplots.
            Default True.
        line_width: A float used to set same line width across subplots.
        showlegend: Display legend if True.
        layout_kwargs: Dictionary of key word arguments used to
            update layout of plotly Figure object. If None, the default kwargs defined
            in the function will be used.
        legend_kwargs: Dictionary of key word arguments used to
            update position, orientation and title of figure legend. If None, default
            position and orientation will be used with no title.
        title_kwargs: Dictionary of key word arguments used to
            update properties of the figure title. Use {'text': '<desired title>'}
            to set figure title. If None, infers title based on the value of
            `quntiles_of_other_factors`.
        eye_x: Control camera x position for the 3d plots. Default 2.2.
        eye_y: Control camera y position for the 3d plots. Default 2.2.
        eye_z: Control camera z position for the 3d plots. Default 1.
            Setting eye_z to a lower value lowers the view point.

    Returns:
        fig: Plotly figure with subplots that combines pairwise
            distribution plots.

    """
    kde_plots = deepcopy(kde_plots)
    contour_plots = deepcopy(contour_plots)
    surface_plots = deepcopy(surface_plots)
    factors = list(kde_plots.keys())
    factor_names = _process_factor_mapping_dist(
        mapper=frozendict(factor_mapping or {}), factors=tuple(factors)
    )
    ordered_factors = _get_ordered_factors(
        factor_order=None if factor_order is None else tuple(factor_order),
        factors=tuple(factors),
    )
    make_subplot_kwargs = get_make_subplot_kwargs(
        sharex=sharex,
        sharey=sharey,
        column_order=ordered_factors,
        row_order=ordered_factors,
        make_subplot_kwargs=frozendict(make_subplot_kwargs or {}),
        add_scenes=True,
    )

    fig = make_subplots(**make_subplot_kwargs)
    layout_kwargs = get_layout_kwargs(
        layout_kwargs=frozendict(layout_kwargs or {}),
        legend_kwargs=frozendict(legend_kwargs or {}),
        title_kwargs=frozendict(title_kwargs or {}),
        showlegend=showlegend,
        columns=ordered_factors,
        rows=ordered_factors,
    )
    fig.update_layout(**layout_kwargs)

    for col, fac1 in enumerate(ordered_factors):
        for row, fac2 in enumerate(ordered_factors):
            if row > col:
                plot = contour_plots[(fac1, fac2)]
                for d in plot.data:
                    d.update({"showlegend": False})
                    fig.add_trace(d, col=col + 1, row=row + 1)
                    fig.update_xaxes(
                        title=factor_names[plot.layout.xaxis.title.text],
                        col=col + 1,
                        row=row + 1,
                    )
                    fig.update_yaxes(
                        title=factor_names[plot.layout.yaxis.title.text],
                        col=col + 1,
                        row=row + 1,
                    )
                    fig.update_traces(line_width=line_width, row=row + 1, col=col + 1)
            elif row == col:
                for d in kde_plots[fac1].data:
                    if row != 0:
                        d.update({"showlegend": False})
                    fig.add_trace(d, col=col + 1, row=row + 1)
                    fig.update_xaxes(title=factor_names[fac1], col=col + 1, row=row + 1)
                    fig.update_yaxes(title="Density", col=col + 1, row=row + 1)
                    fig.update_traces(line_width=line_width, row=row + 1, col=col + 1)

            elif surface_plots is not None:
                plot = surface_plots[(fac1, fac2)]
                camera = {"eye": {"x": eye_x, "y": eye_y, "z": eye_z}}
                fig.add_trace(plot.data[0], col=col + 1, row=row + 1)
                fig.update_scenes(camera=camera, row=row + 1, col=col + 1)
                fig.update_scenes(
                    xaxis={"title": "", "showgrid": True},
                    row=row + 1,
                    col=col + 1,
                )
                fig.update_scenes(
                    yaxis={"title": "", "showgrid": True},
                    row=row + 1,
                    col=col + 1,
                )
                fig.update_scenes(
                    zaxis={"title": "", "showgrid": True},
                    row=row + 1,
                    col=col + 1,
                )
    return fig


@entry_point(DIAGNOSTICS_CONF)
def univariate_densities(
    data: pd.DataFrame,
    model_spec: ModelSpec,
    period: int,
    *,
    filtered_states: pd.DataFrame | Mapping[str, pd.DataFrame] | Sequence[pd.DataFrame],
    factors: Names | None = None,
    observed_factors: bool = False,
    show_curve: bool = True,
    show_hist: bool = False,
    show_rug: bool = False,
    curve_type: str = "kde",
    colorscale: str = "D3",
    bin_size: float = 1.0,
    distplot_kwargs: LooseKeywordArguments | None = None,
    layout_kwargs: LooseKeywordArguments | None = None,
) -> frozendict[str, go.Figure]:
    """Get dictionary with kernel density estimate plots for each factor.

    Plots kernel densities for latent factors and collects them in a dictionary
    with factor names as keys.

    Args:
        data: Model estimation input data (used for observed-factor columns).
        model_spec: The model specification. See: :ref:`model_specs`
        period: Model period for which to plot the distributions for.
        filtered_states: Pre-computed filtered or simulated factor draws.
            Can be a single DataFrame, a list (one per scenario), or a
            dict mapping scenario label to DataFrame. Produce it via
            the estimator you used (CHS:
            ``get_individual_states(...)["anchored_states"]["states"]``;
            AF: ``get_af_posterior_states(...)``; AMN:
            ``get_amn_posterior_states(...)``).
        factors: Factors for which to plot the densities.
            If None, plot densities for all latent factors.
        observed_factors: If True, plot densities of observed factors too.
        show_hist: Add histogram to the distplot. The figure then contains the value
            of each person.
        show_curve: Add density curve to the distplot.
        show_rug: Add rug to the distplot, i.e. one marker per person.
        curve_type: Curve type, 'normal' or 'kde', to add to the distplot.
        colorscale: The color palette used when plotting multiple data. Must be
            a valid attribute of px.colors.qualitative.
        bin_size: Size of the histogram bins.
        distplot_kwargs: Overrides of the options above, plus `histnorm`,
            `colors` and `group_labels`.
        layout_kwargs: Keyword arguments to update layout of the plot figures.
            Some essential layout kwargs are:
            - xaxis_title: label of x axis
            - yaxis_title: label of y axis
            - xaxis_showgrid: display axis grid
            - yaxis_showgrid: display axis grid
            - template: figure background theme
            - showlegend: add legend

    Returns:
        plots_dict: Density plots keyed by factor name.

    """
    factors, df = _get_factors_and_sample(
        data=data,
        model_spec=model_spec,
        period=period,
        states=_freeze_states(filtered_states),
        factors=None if factors is None else tuple(factors),
        observed_factors=observed_factors,
    )
    scenarios = df["scenario"].unique()
    plots_dict = {}
    distplot_kwargs = _process_distplot_kwargs(
        show_curve=show_curve,
        show_hist=show_hist,
        show_rug=show_rug,
        curve_type=curve_type,
        bin_size=bin_size,
        scenarios=scenarios,
        colorscale=colorscale,
        distplot_kwargs=frozendict(distplot_kwargs or {}),
    )
    plots_dict = {}
    layout_kwargs = get_layout_kwargs(frozendict(layout_kwargs or {}))
    for fac in factors:
        # Filtered states are missing after a person's last observation.
        hist_data = [df[fac][df["scenario"] == s].dropna() for s in scenarios]
        try:
            fig = _create_distplot(tuple(hist_data), **distplot_kwargs)
        except Exception as e:  # noqa: BLE001
            warnings.warn(
                f"""Plotting univariate density failed for {fac} in
                period {period} with error:\n\n{e}""",
                stacklevel=2,
            )
            fig = go.Figure()
        fig.update_layout(showlegend=False)
        fig.update_layout(xaxis_title=fac)
        fig.update_layout(yaxis_title="Density")
        fig.update_layout(**layout_kwargs)
        plots_dict[fac] = fig
    return frozendict(plots_dict)


@entry_point(DIAGNOSTICS_CONF)
def bivariate_density_contours(
    data: pd.DataFrame,
    model_spec: ModelSpec,
    period: int,
    *,
    filtered_states: pd.DataFrame | Mapping[str, pd.DataFrame] | Sequence[pd.DataFrame],
    factors: Names | None = None,
    observed_factors: bool = False,
    n_points: int = 50,
    contour_kwargs: LooseKeywordArguments | None = None,
    layout_kwargs: LooseKeywordArguments | None = None,
    contours_showlabels: bool = False,
    contours_coloring: str = "none",
    contours_colorscale: str = "RdBu_r",
    lines_colorscale: str = "D3",
    showcolorbar: bool = False,
) -> frozendict[tuple[str, str], go.Figure]:
    """Get dictionary with pairwise density contour plots.

    Plots pairwise bivariate density contours for latent factors
    and collects them in a dictionary with factor combinations as keys.

    Args:
        data: Model estimation input data (used for observed-factor columns).
        model_spec: The model specification. See: :ref:`model_specs`
        period: Model period for which to plot the distributions for.
        filtered_states: Pre-computed filtered or simulated factor draws
            (see :func:`univariate_densities` for shape requirements).
        factors: Factors for which to plot the densities.
            If None, plot pairwise distributions for all latent factors.
        observed_factors: If True, plot densities of observed factors too.
        n_points: Number of grid points used to create the mesh for calculation
            of kernel densities.
        contour_kwargs: Keyword arguments to set contour line properties
            (such as annotation, colorscale).
        layout_kwargs: Keyword arguments to set figure layout properties.

        The following are various essential keyword arguments defining various features
        of plots. All features can also be changed ex-post via 'update_layout' or
        'update_traces'. Some default figure layout properties (such as background
        theme) are defined if layout_kwargs is None.

        contours_showlabels: If True, annotate density contours.
        contours_coloring: Defines how to apply color scale to density contours.
            Possible values are in ['lines', 'fill', 'heatmap', 'none']. Default is
            'none' which implies no colorscale.
        contours_colorscale: The color scale to use for line legends. Must be
            a valid plotly.express.colors.sequential attribute. Default 'RdBu_r'.
        lines_colorscale: The color palette used for contour lines when plotting
            multiple scenarios. Must be a valid px.colors.qualitative attribute.
            Default 'D3'.
        showcolorbar: Whether to display the color bar.

    Returns:
        plots_dict: Pairwise density contour plots keyed by factor combinations.

    """
    factors, df = _get_factors_and_sample(
        data=data,
        model_spec=model_spec,
        period=period,
        states=_freeze_states(filtered_states),
        factors=None if factors is None else tuple(factors),
        observed_factors=observed_factors,
    )
    plots_dict = {}
    contour_kwargs = _process_contour_kwargs(
        frozendict(contour_kwargs or {}),
        contours_showlabels=contours_showlabels,
        contours_coloring=contours_coloring,
        contours_colorscale=contours_colorscale,
        contours_showscale=showcolorbar,
    )
    layout_kwargs = _process_layout_kwargs(frozendict(layout_kwargs or {}))
    pairs = []
    for fac1 in factors:
        for fac2 in factors:
            if fac1 != fac2:
                pairs.append((fac1, fac2))
    pairs = list(set(pairs))
    for pair in pairs:
        fig = go.Figure()
        for i, scenario in enumerate(df["scenario"].unique()):
            try:
                x, y, z = _calculate_kde_for_3d(
                    data=df[df["scenario"] == scenario],
                    factors=pair,
                    n_points=n_points,
                )
                # `z[i, j]` is the density at `(x[i], y[j])`; plotly reads rows as y.
                contour = go.Contour(
                    x=x[:, 0],
                    y=y[0, :],
                    z=z.T,
                    line={"color": getattr(px.colors.qualitative, lines_colorscale)[i]},
                )
                fig.add_trace(contour)
                fig.update_traces(**contour_kwargs)
            except Exception as e:  # noqa: BLE001
                warnings.warn(
                    f"""
                    Contour plot failed for {pair} in period {period}
                    with error:\n\n{e}
                    """,
                    stacklevel=2,
                )
        fig.update_xaxes(title={"text": pair[0]})
        fig.update_yaxes(title={"text": pair[1]})
        fig.update_layout(**layout_kwargs)
        plots_dict[pair] = fig

    return frozendict(plots_dict)


@entry_point(DIAGNOSTICS_CONF)
def bivariate_density_surfaces(
    data: pd.DataFrame,
    model_spec: ModelSpec,
    period: int,
    *,
    filtered_states: pd.DataFrame,
    factors: Names | None = None,
    observed_factors: bool = False,
    n_points: int = 50,
    layout_kwargs: LooseKeywordArguments | None = None,
    colorscale: str = "RdBu_r",
    opacity: float = 0.9,
    showcolorbar: bool = False,
    showgrids: bool = True,
    showaxlines: bool = True,
    showlabels: bool = True,
) -> frozendict[tuple[str, str], go.Figure]:
    """Get dictionary with pairwise 3d density surface plots.

    Plots pairwise 3d density surfaces for latent factors
    and collects them in a dictionary with factor name combinations keys.

    Args:
        data: Model estimation input data (used for observed-factor columns).
        model_spec: The model specification. See: :ref:`model_specs`
        period: Model period for which to plot the distributions for.
        filtered_states: Pre-computed filtered or simulated factor draws
            as a single DataFrame (see :func:`univariate_densities` for
            production guidance). 3d plots do not support multi-scenario
            inputs (dict or list) -- pass one DataFrame at a time.
        factors: Factors for which to plot the densities.
            If None, plot pairwise distributions for all latent factors.
        observed_factors: If True, plot densities of observed factors too.
        n_points: Number of grid points used to create the mesh for calculation
            of kernel densities.

        The following are various essential keyword arguments defining various features
        of plots. All features can also be changed ex-post via 'update_layout' or
        'update_traces'. Some default figure layout properties (such as background
        theme) are defined if layout_kwargs is None.

        layout_kwargs: Keyword arguments to set figure layout properties.
        colorscale: The color scale to use for line legends. Must be a valid
            plotly.express.colors.sequential attribute. Default 'RdBu_r'.
        opacity: Opacity of the surface. Default 0.9.
        showcolorbar: Whether to display the colorbar associated with the
            surface color scale.
        showgrids: Whether to show axes grids.
        showaxlines: Whether to show axes lines.
        showlabels: Whether to display axes labels.

    Returns:
        plots_dict: Pairwise 3d density surface plots keyed by factor combinations.

    """
    if not isinstance(filtered_states, pd.DataFrame):
        raise TypeError("3d plots are only supported if filtered_states is a DataFrame")
    factors, df = _get_factors_and_sample(
        data=data,
        model_spec=model_spec,
        period=period,
        states=_freeze_states(filtered_states),
        factors=None if factors is None else tuple(factors),
        observed_factors=observed_factors,
    )
    plots_dict = {}
    layout_kwargs = _process_layout_kwargs_3d(
        frozendict(layout_kwargs or {}),
        showgrids=showgrids,
        showaxlines=showaxlines,
        showlabels=showlabels,
    )
    pairs = []
    for fac1 in factors:
        for fac2 in factors:
            if fac1 != fac2:
                pairs.append((fac1, fac2))
    pairs = list(set(pairs))
    for pair in pairs:
        try:
            x, y, z = _calculate_kde_for_3d(data=df, factors=pair, n_points=n_points)
            fig = go.Figure(
                go.Surface(
                    x=x,
                    y=y,
                    z=z,
                    showscale=showcolorbar,
                    colorscale=colorscale,
                    opacity=opacity,
                ),
            )
        except Exception as e:  # noqa: BLE001
            warnings.warn(
                f"""Plotting bivariate density surfaces for {pair} in
                period {period} with error:\n\n{e}""",
                stacklevel=2,
            )
            fig = go.Figure()
        fig.update_layout(
            scene={
                "xaxis": {"title": pair[0]},
                "yaxis": {"title": pair[1]},
                "zaxis": {"title": ""},
            },
        )
        fig.update_layout(**layout_kwargs)
        plots_dict[pair] = fig
    return frozendict(plots_dict)


@entry_point(DIAGNOSTICS_CONF)
def get_univariate_density_data(
    data: pd.DataFrame,
    model_spec: ModelSpec,
    period: int,
    *,
    filtered_states: pd.DataFrame | Mapping[str, pd.DataFrame] | Sequence[pd.DataFrame],
    factors: Names | None = None,
    observed_factors: bool = False,
    curve_type: str = "kde",
) -> pd.DataFrame:
    """Get the data behind the density curves of `univariate_densities`.

    The arguments are those of `univariate_densities`.

    Returns:
        DataFrame with one row per point of a curve and the columns "factor",
        "scenario" ("none" if `filtered_states` is a single DataFrame), "value" and
        "density".

    """
    factors, df = _get_factors_and_sample(
        data=data,
        model_spec=model_spec,
        period=period,
        states=_freeze_states(filtered_states),
        factors=None if factors is None else tuple(factors),
        observed_factors=observed_factors,
    )
    curves = []
    for factor in factors:
        for scenario, sample in df.groupby("scenario", sort=False):
            grid, density = _density_curve(
                sample[factor].dropna().to_numpy(), curve_type=curve_type
            )
            curves.append(
                pd.DataFrame(
                    {
                        "factor": factor,
                        "scenario": scenario,
                        "value": grid,
                        "density": density,
                    }
                )
            )
    return pd.concat(curves, ignore_index=True)


@entry_point(DIAGNOSTICS_CONF)
def get_bivariate_density_data(
    data: pd.DataFrame,
    model_spec: ModelSpec,
    period: int,
    *,
    filtered_states: pd.DataFrame | Mapping[str, pd.DataFrame] | Sequence[pd.DataFrame],
    factors: Names | None = None,
    observed_factors: bool = False,
    n_points: int = 50,
) -> pd.DataFrame:
    """Get the data behind the density contours and surfaces.

    The arguments are those of `bivariate_density_contours`. Each pair of factors is
    contained once; the figures also show it with the axes exchanged.

    Returns:
        DataFrame with one row per grid point and the columns "factor_1", "factor_2",
        "scenario" ("none" if `filtered_states` is a single DataFrame), "value_1",
        "value_2" and "density".

    """
    factors, df = _get_factors_and_sample(
        data=data,
        model_spec=model_spec,
        period=period,
        states=_freeze_states(filtered_states),
        factors=None if factors is None else tuple(factors),
        observed_factors=observed_factors,
    )
    grids = []
    for pair in itertools.combinations(factors, 2):
        for scenario, sample in df.groupby("scenario", sort=False):
            x, y, z = _calculate_kde_for_3d(sample, factors=pair, n_points=n_points)
            grids.append(
                pd.DataFrame(
                    {
                        "factor_1": pair[0],
                        "factor_2": pair[1],
                        "scenario": scenario,
                        "value_1": x.ravel(),
                        "value_2": y.ravel(),
                        "density": z.ravel(),
                    }
                )
            )
    return pd.concat(grids, ignore_index=True)


def _get_factors_and_sample(
    data: pd.DataFrame,
    model_spec: ModelSpec,
    period: int,
    states: pd.DataFrame | frozendict[str, pd.DataFrame] | tuple[pd.DataFrame, ...],
    factors: tuple[str, ...] | None,
    *,
    observed_factors: bool,
) -> tuple[tuple[str, ...], pd.DataFrame]:
    """Get the factors to plot and their values in the period."""
    model = process_model(model_spec)
    factors = _get_factors(
        model=model, factors=factors, observed_factors=observed_factors
    )
    sample = _process_data(
        states=states,
        period=period,
        factors=factors,
        aug_periods_to_periods=model.labels.aug_periods_to_periods,
        observed_states=_get_data_observed_factors(data=data, factors=factors),
    )
    return factors, sample


def _get_one_state_per_period(
    states: pd.DataFrame,
    ap_to_p: pd.Series,
) -> pd.DataFrame:
    """Get one state per (period, id).

    Handles aug_period and/or period index/columns.
    """
    # Always reset index to work with columns
    df = states.reset_index()

    has_aug_period = "aug_period" in df.columns
    has_period = "period" in df.columns

    if has_aug_period and not has_period:
        # Only aug_period: merge to get period, then collapse to one per (period, id)
        df = df.merge(ap_to_p, left_on="aug_period", right_index=True, how="left")
        return df.sort_values(["aug_period", "id"]).groupby(["period", "id"]).last()
    if has_aug_period and has_period:
        # Both exist: collapse multiple aug_periods to one per (period, id)
        return df.sort_values(["aug_period", "id"]).groupby(["period", "id"]).last()
    if has_period:
        # Only period (no aug_period): just set index
        return df.set_index(["period", "id"])
    msg = "States must have either 'aug_period' or 'period' column/index."
    raise ValueError(msg)


def _freeze_states(
    states: pd.DataFrame | Mapping[str, pd.DataFrame] | Sequence[pd.DataFrame],  # noqa: IMM001 - takes the argument of the public functions
) -> pd.DataFrame | frozendict[str, pd.DataFrame] | tuple[pd.DataFrame, ...]:
    if isinstance(states, pd.DataFrame):
        return states
    return frozendict(states) if isinstance(states, Mapping) else tuple(states)


def _process_data(
    states: pd.DataFrame | frozendict[str, pd.DataFrame] | tuple[pd.DataFrame, ...],
    period: int,
    factors: tuple[str, ...],
    aug_periods_to_periods: frozendict[int, int],
    observed_states: pd.DataFrame | None = None,
) -> pd.DataFrame:
    ap_to_p = pd.Series(aug_periods_to_periods, name="period")
    ap_to_p.index.name = "aug_period"
    if isinstance(states, pd.DataFrame):
        one_state_per_period = _get_one_state_per_period(states=states, ap_to_p=ap_to_p)
        to_concat = []
        for fac in factors:
            if fac in one_state_per_period:
                to_concat.append(one_state_per_period.query(f"period == {period}")[fac])
        data = pd.concat(to_concat, axis=1)
        data["scenario"] = "none"
    else:
        if isinstance(states, frozendict):
            states_dict = states
        else:
            states_dict = {str(i): df for i, df in enumerate(states)}
        to_concat = []
        for name, df in states_dict.items():
            one_state_per_period = _get_one_state_per_period(states=df, ap_to_p=ap_to_p)
            to_keep = one_state_per_period.query(f"period == {period}")[
                list(factors)
            ].copy()
            to_keep["scenario"] = name
            to_concat.append(to_keep)
        data = pd.concat(to_concat)
    data = data.reset_index()
    if observed_states is not None:
        # Not sure whether this will continue to work... But no test case right now.
        data = pd.concat(
            [data, observed_states.query(f"period == {period}").reset_index()],
            axis=1,
        )
    return data


def _process_distplot_kwargs(
    *,
    show_curve: bool,
    show_hist: bool,
    show_rug: bool,
    curve_type: str,
    bin_size: float,
    scenarios: np.ndarray | pd.api.extensions.ExtensionArray,
    colorscale: str,
    distplot_kwargs: KeywordArguments | None,
) -> KeywordArguments:
    """Define and update default distplot kwargs."""
    default_kwargs = {
        "show_hist": show_hist,
        "show_rug": show_rug,
        "show_curve": show_curve,
        "curve_type": curve_type,
        "bin_size": bin_size,
        "group_labels": scenarios,
        "colors": tuple(getattr(px.colors.qualitative, colorscale)),
    }
    if distplot_kwargs:
        default_kwargs.update(distplot_kwargs)
    return frozendict(default_kwargs)


def _create_distplot(
    hist_data: tuple[pd.Series, ...],
    *,
    group_labels: np.ndarray | pd.api.extensions.ExtensionArray | tuple[str, ...],
    colors: tuple[str, ...],
    show_hist: bool,
    show_curve: bool,
    show_rug: bool,
    curve_type: str,
    bin_size: float,
    histnorm: str = "probability density",
) -> go.Figure:
    """Overlay histogram, density curve and rug of several samples.

    Plotly 7 removed `plotly.figure_factory.create_distplot`; this covers the options
    `univariate_densities` offers.
    """
    fig = go.Figure()
    for i, (sample, label) in enumerate(zip(hist_data, group_labels, strict=True)):
        values = sample.to_numpy()
        style = {
            "name": str(label),
            "legendgroup": str(label),
            "marker_color": colors[i % len(colors)],
        }
        if show_hist:
            fig.add_histogram(
                x=values,
                histnorm=histnorm,
                xbins={"start": values.min(), "end": values.max(), "size": bin_size},
                opacity=0.7,
                **style,
            )
        if show_curve:
            grid, density = _density_curve(values, curve_type=curve_type)
            if histnorm == "probability":
                density = density * bin_size
            fig.add_scatter(
                x=grid, y=density, mode="lines", showlegend=not show_hist, **style
            )
        if show_rug:
            fig.add_scatter(
                x=values,
                y=[str(label)] * len(values),
                mode="markers",
                marker_symbol="line-ns-open",
                yaxis="y2",
                showlegend=False,
                **style,
            )
    fig.update_layout(barmode="overlay", hovermode="closest")
    if show_rug:
        fig.update_layout(
            yaxis_domain=[0.35, 1],
            yaxis2={"domain": [0, 0.25], "anchor": "x", "showticklabels": False},
        )
    return fig


def _density_curve(
    values: NDArray[np.floating],
    *,
    curve_type: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Calculate a grid and the density of the values on it."""
    kernel = gaussian_kde(values)
    grid = np.linspace(*_grid_limits(values, bandwidth_factor=kernel.factor), 500)
    if curve_type == "kde":
        return grid, kernel(grid)
    if curve_type == "normal":
        return grid, norm.pdf(grid, *norm.fit(values))
    msg = f"curve_type must be 'kde' or 'normal', not {curve_type!r}"
    raise ValueError(msg)


def _grid_limits(
    values: NDArray[np.floating],
    *,
    bandwidth_factor: float,
) -> tuple[float, float]:
    """Pad the range by three bandwidths and round it outward.

    The tails of the density decay on the grid, and the limits do not reveal the
    smallest and largest value, which data providers may not allow to be published.
    """
    bandwidth = bandwidth_factor * values.std(ddof=1)
    step = 10 ** np.floor(np.log10(bandwidth))
    lower = np.floor((values.min() - 3 * bandwidth) / step) * step
    upper = np.ceil((values.max() + 3 * bandwidth) / step) * step
    return float(lower), float(upper)


def _calculate_kde_for_3d(
    data: pd.DataFrame,
    factors: tuple[str, str],
    n_points: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Create grid mesh and calculate Gaussian kernel over the grid."""
    data = data[list(factors)].dropna()
    x, y = data.to_numpy().T
    kernel = gaussian_kde(np.vstack([x, y]))
    lbx, ubx = _grid_limits(x, bandwidth_factor=kernel.factor)
    lby, uby = _grid_limits(y, bandwidth_factor=kernel.factor)
    xx, yy = np.mgrid[lbx : ubx : complex(n_points), lby : uby : complex(n_points)]
    positions = np.vstack([xx.ravel(), yy.ravel()])
    zz = np.reshape(kernel(positions).T, xx.shape)
    return xx, yy, zz


def _process_contour_kwargs(
    contour_kwargs: KeywordArguments | None,
    *,
    contours_showlabels: bool,
    contours_coloring: str | None,
    contours_colorscale: str,
    contours_showscale: bool,
) -> KeywordArguments:
    """Define and update default density contour kwargs."""
    if contours_coloring is None:
        contours_coloring = "none"
    default_kwargs = {
        "contours_coloring": contours_coloring,
        "contours_showlabels": contours_showlabels,
        "colorscale": contours_colorscale,
        "showscale": contours_showscale,
    }

    if contour_kwargs:
        default_kwargs.update(contour_kwargs)
    return frozendict(default_kwargs)


def _process_layout_kwargs(
    layout_kwargs: KeywordArguments | None,
) -> KeywordArguments:
    """Define and update default figure layout kwargs."""
    default_kwargs: dict[str, Any] = {  # noqa: PAN002 - keyword arguments of plotly
        "template": "simple_white",
        "xaxis_showgrid": False,
        "yaxis_showgrid": False,
    }
    if layout_kwargs:
        default_kwargs.update(layout_kwargs)
    return frozendict(default_kwargs)


def _process_layout_kwargs_3d(
    layout_kwargs: KeywordArguments | None,
    *,
    showgrids: bool,
    showaxlines: bool,
    showlabels: bool,
) -> KeywordArguments:
    """Define and update default figure layout kwargs for 3d plots."""
    default_kwargs: dict[str, Any] = {  # noqa: PAN002 - keyword arguments of plotly
        "template": "none",
    }
    scene: dict[str, Any] = {}  # noqa: PAN002 - keyword arguments of plotly
    for ax in list("xyz"):
        scene[f"{ax}axis"] = {
            "showgrid": showgrids,
            "showline": showaxlines,
        }
        if showlabels is False:
            scene[f"{ax}axis"]["title"] = ""
    default_kwargs["scene"] = scene
    if layout_kwargs:
        default_kwargs.update(layout_kwargs)
    return frozendict(default_kwargs)


def _process_factor_mapping_dist(
    mapper: frozendict[str, str] | None,
    factors: tuple[str, ...],
) -> frozendict[str, str]:
    """Process mapper to return dictionary with old and new factor names."""
    return frozendict({fac: fac for fac in factors}) | (mapper or frozendict())


def _get_ordered_factors(
    factor_order: tuple[str, ...] | str | None,
    factors: tuple[str, ...],
) -> tuple[str, ...]:
    """Process factor orders to return tuple of strings."""
    if factor_order is None:
        ordered_factors = tuple(factors)
    elif isinstance(factor_order, str):
        ordered_factors = (factor_order,)
    else:
        ordered_factors = tuple(factor_order)
    return ordered_factors


def _get_factors(
    factors: tuple[str, ...] | None,
    *,
    observed_factors: bool,
    model: ProcessedModel,
) -> tuple[str, ...]:
    """Process factor names to return tuple of strings."""
    if factors is None:
        if observed_factors:
            return model.labels.all_factors
        return model.labels.latent_factors
    return tuple(factors)


def _get_data_observed_factors(
    data: pd.DataFrame,
    factors: tuple[str, ...],
) -> pd.DataFrame | None:
    """Get data with observed factors if any."""
    to_concat = []
    for fac in factors:
        if fac in data:
            to_concat.append(data[fac])
    if len(to_concat) >= 1:
        observed_states = pd.DataFrame(pd.concat(to_concat))
    else:
        observed_states = None
    return observed_states
