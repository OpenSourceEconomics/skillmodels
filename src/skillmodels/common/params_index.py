"""Functions to construct the parameter index for model estimation."""

import pandas as pd

from skillmodels.common.measurement_models import (
    MeasurementModel,
    OrderedProbitMeasurement,
)
from skillmodels.common.types import (
    ControlFunctionInfo,
    Dimensions,
    EndogenousFactorsInfo,
    Labels,
    TransitionInfo,
)


def get_params_index(
    update_info: pd.DataFrame,
    labels: Labels,
    dimensions: Dimensions,
    transition_info: TransitionInfo,
    endogenous_factors_info: EndogenousFactorsInfo,
    *,
    measurement_models: frozendict[str, MeasurementModel] = frozendict(),
) -> pd.MultiIndex:
    """Generate index for the params_df for optimagic.

    The index has four levels. The first is the parameter category. The second is the
    period in which the parameters are used. The third and fourth are additional
    descriptors that depend on the category. If the fourth level is not really needed,
    it contains an empty string.

    Args:
        update_info: DataFrame with one row per Kalman update needed
            in the likelihood function. See :ref:`update_info`.
        labels: Labels for model quantities.
        dimensions: Dimensional information.
        transition_info: Information about the transition equations.
        endogenous_factors_info: Information about endogenous factors, if any.
        measurement_models: Per-variable observation models; ordered-probit
            measurements add their `"cutpoints"` rows.

    Returns:
        params_index (pd.MultiIndex)

    """
    ind_tups = get_control_params_index_tuples(
        controls=labels.controls, update_info=update_info
    )
    ind_tups += get_loadings_index_tuples(
        factors=labels.latent_factors, update_info=update_info
    )
    ind_tups += get_meas_sds_index_tuples(update_info=update_info)
    ind_tups += get_cutpoints_index_tuples(
        update_info=update_info, measurement_models=measurement_models
    )
    ind_tups += get_shock_sds_index_tuples(
        aug_periods=labels.aug_periods,
        factors=labels.latent_factors,
        has_endogenous_factors=endogenous_factors_info.has_endogenous_factors,
    )
    ind_tups += initial_mean_index_tuples(
        n_mixtures=dimensions.n_mixtures,
        factors=labels.latent_factors,
    )
    ind_tups += get_mixture_weights_index_tuples(n_mixtures=dimensions.n_mixtures)
    ind_tups += get_initial_cholcovs_index_tuples(
        n_mixtures=dimensions.n_mixtures,
        factors=labels.latent_factors,
    )
    ind_tups += get_transition_index_tuples(
        transition_info=transition_info,
        aug_periods=labels.aug_periods,
        has_endogenous_factors=endogenous_factors_info.has_endogenous_factors,
    )
    if endogenous_factors_info.control_function is not None:
        ind_tups += get_investment_eq_index_tuples(
            aug_periods=labels.aug_periods,
            control_function=endogenous_factors_info.control_function,
        )
        ind_tups += get_kappa_index_tuples(
            aug_periods=labels.aug_periods,
            control_function=endogenous_factors_info.control_function,
        )

    return pd.MultiIndex.from_tuples(
        ind_tups,
        names=["category", "aug_period", "name1", "name2"],
    )


def get_control_params_index_tuples(
    controls: tuple[str, ...],
    update_info: pd.DataFrame,
) -> tuple[tuple[str, int, str, str], ...]:
    """Index tuples for control coeffs.

    Args:
        controls: Names of the control variables. Constant not included.
        update_info: DataFrame with one row per Kalman update needed
            in the likelihood function. See :ref:`update_info`.

    """
    ind_tups = []
    for aug_period, meas in update_info.index:
        for cont in controls:
            ind_tups.append(("controls", aug_period, meas, cont))
    return tuple(ind_tups)


def get_loadings_index_tuples(
    factors: tuple[str, ...],
    update_info: pd.DataFrame,
) -> tuple[tuple[str, int, str, str], ...]:
    """Index tuples for loading.

    Args:
        factors: The latent factors of the model.
        update_info: DataFrame with one row per Kalman update needed
            in the likelihood function. See :ref:`update_info`.

    """
    mask = update_info[list(factors)].to_numpy()
    ind_tups = []
    for i, (aug_period, meas) in enumerate(update_info.index):
        for f, factor in enumerate(factors):
            if mask[i, f]:
                ind_tups.append(("loadings", aug_period, meas, factor))
    return tuple(ind_tups)


def get_meas_sds_index_tuples(
    update_info: pd.DataFrame,
) -> tuple[tuple[str, int, str, str], ...]:
    """Index tuples for meas_sd.

    Args:
        update_info: DataFrame with one row per Kalman update needed
            in the likelihood function. See :ref:`update_info`.

    """
    ind_tups = []
    for aug_period, meas in update_info.index:
        ind_tups.append(("meas_sds", aug_period, meas, "-"))
    return tuple(ind_tups)


def get_cutpoints_index_tuples(
    update_info: pd.DataFrame,
    measurement_models: frozendict[str, MeasurementModel],
) -> tuple[tuple[str, int, str, str], ...]:
    """Index tuples for the cutpoints of ordered-probit measurements.

    One row `("cutpoints", aug_period, meas, "cutpoint_k")` for `k = 1..K-1` per
    ordered-probit update. `cutpoint_1` is kept in the index and fixed to 0.

    Args:
        update_info: DataFrame with one row per Kalman update needed
            in the likelihood function. See :ref:`update_info`.
        measurement_models: Per-variable observation models.

    """
    ind_tups = []
    for aug_period, meas in update_info.index:
        model = measurement_models.get(meas)
        if isinstance(model, OrderedProbitMeasurement):
            ind_tups += [
                ("cutpoints", aug_period, meas, f"cutpoint_{k}")
                for k in range(1, model.n_categories)
            ]
    return tuple(ind_tups)


def get_shock_sds_index_tuples(
    aug_periods: tuple[int, ...],
    factors: tuple[str, ...],
    *,
    has_endogenous_factors: bool,
) -> tuple[tuple[str, int, str, str], ...]:
    """Index tuples for shock_sd.

    Args:
        aug_periods: The augmented periods of the model.
        factors: The latent factors of the model.
        has_endogenous_factors: Whether the model has endogenous factors.

    """
    end = -2 if has_endogenous_factors else -1
    ind_tups = []
    for aug_period in aug_periods[:end]:
        for factor in factors:
            ind_tups.append(("shock_sds", aug_period, factor, "-"))
    return tuple(ind_tups)


def get_investment_eq_index_tuples(
    aug_periods: tuple[int, ...],
    control_function: ControlFunctionInfo,
) -> tuple[tuple[str, int, str, str], ...]:
    """Index tuples for the first-stage investment-equation coefficients.

    One canonical block keyed by the investment factor (`name1`). The
    predictor order (`name2`) is the single source of truth shared with the
    prediction DAG node: state predictors, then excluded instruments, then the
    constant. A control function only exists for endogenous models, so the
    rows always live on `aug_periods[:-2]`.

    Args:
        aug_periods: The augmented periods of the model.
        control_function: The resolved control-function configuration.

    """
    inv = control_function.investment_factor
    predictors = (
        *control_function.state_predictors,
        *control_function.instruments,
        "constant",
    )
    ind_tups = []
    for aug_period in aug_periods[:-2]:
        for predictor in predictors:
            ind_tups.append(("investment_eq", aug_period, inv, predictor))
    return tuple(ind_tups)


def get_kappa_index_tuples(
    aug_periods: tuple[int, ...],
    control_function: ControlFunctionInfo,
) -> tuple[tuple[str, int, str, str], ...]:
    """Index tuples for the control-function loadings (kappa).

    Each target factor receives one `("kappa", aug_period, target, term)` row
    per cf regressor term, free per period (a dedicated category, so the
    transition-stage constraints do not touch it). A control function only
    exists for endogenous models, so the rows live on `aug_periods[:-2]`.

    Args:
        aug_periods: The augmented periods of the model.
        control_function: The resolved control-function configuration.

    """
    ind_tups = []
    for aug_period in aug_periods[:-2]:
        for target, terms in control_function.kappa_terms.items():
            for term in terms:
                ind_tups.append(("kappa", aug_period, target, term))
    return tuple(ind_tups)


def initial_mean_index_tuples(
    n_mixtures: int,
    factors: tuple[str, ...],
) -> tuple[tuple[str, int, str, str], ...]:
    """Index tuples for initial_mean.

    Args:
        n_mixtures: Number of elements in the mixture distribution of the factors.
        factors: The latent factors of the model.

    """
    ind_tups = []
    for emf in range(n_mixtures):
        for factor in factors:
            ind_tups.append(("initial_states", 0, f"mixture_{emf}", factor))
    return tuple(ind_tups)


def get_mixture_weights_index_tuples(
    n_mixtures: int,
) -> tuple[tuple[str, int, str, str], ...]:
    """Index tuples for mixture_weight.

    Args:
        n_mixtures: Number of elements in the mixture distribution of the factors.

    """
    ind_tups = []
    for emf in range(n_mixtures):
        ind_tups.append(("mixture_weights", 0, f"mixture_{emf}", "-"))
    return tuple(ind_tups)


def get_initial_cholcovs_index_tuples(
    n_mixtures: int,
    factors: tuple[str, ...],
) -> tuple[tuple[str, int, str, str], ...]:
    """Index tuples for initial_cov.

    Args:
        n_mixtures: Number of elements in the mixture distribution of the factors.
        factors: The latent factors of the model.

    """
    ind_tups = []
    for emf in range(n_mixtures):
        for row, factor1 in enumerate(factors):
            for col, factor2 in enumerate(factors):
                if col <= row:
                    ind_tups.append(
                        (
                            "initial_cholcovs",
                            0,
                            f"mixture_{emf}",
                            f"{factor1}-{factor2}",
                        ),
                    )
    return tuple(ind_tups)


def get_transition_index_tuples(
    transition_info: TransitionInfo,
    aug_periods: tuple[int, ...],
    *,
    has_endogenous_factors: bool,
) -> tuple[tuple[str, int, str, str], ...]:
    """Index tuples for transition equation coefficients.

    Args:
        transition_info: Information about transition equations.
        aug_periods: The augmented periods of the model.
        has_endogenous_factors: Whether the model has endogenous factors.

    """
    end = -2 if has_endogenous_factors else -1
    ind_tups = []
    for factor, names in transition_info.param_names.items():
        for aug_period in aug_periods[:end]:
            for name in names:
                ind_tups.append(("transition", aug_period, factor, name))
    return tuple(ind_tups)
