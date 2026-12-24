"""Functions to process debug output from likelihood function into DataFrames."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from jax import Array

from skillmodels._beartype_conf import DIAGNOSTICS_CONF, entry_point
from skillmodels.common.state_ranges import create_state_ranges
from skillmodels.common.types import ProcessedModel


@entry_point(DIAGNOSTICS_CONF)
def process_debug_data(
    debug_data: Mapping[str, Any],  # noqa: PAN002 - arrays and DataFrames
    model: ProcessedModel,
) -> frozendict[str, Any]:  # noqa: PAN002 - arrays and DataFrames
    """Process the raw debug data into pandas objects that make visualization easy.

    Args:
        debug_data: Dictionary containing the following entries (
        and potentially others which are not modified):
        - filtered_states: Array of shape (n_updates, n_obs,
            n_mixtures, n_states) containing the filtered states after each Kalman
            update.
        - initial_states: Array of shape (n_obs, n_mixtures, n_states)
            with the state estimates before the first Kalman update.
        - residuals: Array of shape (n_updates, n_obs, n_mixtures)
            containing the residuals of a Kalman update.
        - residual_sds: Array of shape (n_updates, n_obs,
            n_mixtures) containing the theoretical standard deviation of the residuals.
        - all_contributions: Array of shape (n_updates, n_obs) with
            the likelihood contributions per update and individual.
        - log_mixture_weights: Array of shape (n_updates, n_obs,
            n_mixtures) containing the log mixture weights after each update.
        - initial_log_mixture_weights: Array of shape (n_obs,
            n_mixtures) containing the log mixture weights before the first
            kalman update.

        model: Processed model dictionary.

    Returns:
        dict: Dictionary with processed debug data. It has the following entries:

        - post_update_states (pd.DataFrame). As pre_update_states but "period" and
            "measurement" identify the last measurement that was incorporated.
        - filtered_states (pd.DataFrame). Tidy DataFrame with filtered states
            after the last update of each period. In a period in which the model has no
            measurement, these are the predicted states. The columns are the factor
            names, "period" and "id". The filtered states are already aggregated over
            mixture distributions. Missing in the (augmented) periods after a
            person's last observation; the state ranges leave these out.
        - state_ranges: The keys are the names of the latent factors.
            The values are DataFrames with the columns "period", "minimum", "maximum".
            Note that this aggregates over mixture distributions.
        - residuals: Tidy DataFrame with residuals of each Kalman update.
            Columns are "residual", "mixture", "period", "measurement" and "id".
            "period" and "measurement" identify the Kalman update to which the residual
            belongs.
        - residual_sds: As residuals but containing the theoretical
            standard deviation of the corresponding residual.
        - all_contributions: Tidy DataFrame with log likelihood
            contribution per individual and Kalman Update. The columns are
            "contribution", "period", "measurement" and "id". "period" and "measurement"
            identify the Kalman Update to which the likelihood contribution corresponds.

    """
    update_info = model.update_info
    factors = model.labels.latent_factors

    post_update_states = _create_post_update_states(
        filtered_states=debug_data["filtered_states"],
        factors=factors,
        update_info=update_info,
    )

    filtered_states = _create_filtered_states(
        filtered_states=debug_data["filtered_states"],
        log_mixture_weights=debug_data["log_mixture_weights"],
        update_info=update_info,
        factors=factors,
        states_without_update=debug_data["states_without_update"],
        log_mixture_weights_without_update=debug_data[
            "log_mixture_weights_without_update"
        ],
        periods_without_update=debug_data["periods_without_update"],
    )

    state_ranges = create_state_ranges(filtered_states=filtered_states, factors=factors)

    residuals = _process_residuals(
        residuals=debug_data["residuals"], update_info=update_info
    )
    residual_sds = _process_residual_sds(
        residual_sds=debug_data["residual_sds"], update_info=update_info
    )

    all_contributions = _process_all_contributions(
        all_contributions=debug_data["all_contributions"],
        update_info=update_info,
    )

    res = {
        "post_update_states": post_update_states,
        "filtered_states": filtered_states,
        "state_ranges": state_ranges,
        "residuals": residuals,
        "residual_sds": residual_sds,
        "all_contributions": all_contributions,
    }

    for key in ["value", "contributions"]:
        if key in debug_data:
            res[key] = debug_data[key]

    return frozendict(res)


def _create_post_update_states(
    filtered_states: Array | np.ndarray,
    factors: tuple[str, ...],
    update_info: pd.DataFrame,
) -> pd.DataFrame:
    to_concat = []
    for (aug_period, meas), data in zip(
        update_info.index, filtered_states, strict=False
    ):
        n_obs, n_mixtures_local, _ = data.shape
        df = _convert_state_array_to_df(arr=data, factor_names=factors)
        df["aug_period"] = aug_period
        df["id"] = np.repeat(np.arange(n_obs), n_mixtures_local)
        df["measurement"] = meas
        to_concat.append(df)

    return pd.concat(to_concat)


def _convert_state_array_to_df(
    arr: Array | np.ndarray,
    factor_names: tuple[str, ...],
) -> pd.DataFrame:
    """Convert a 3d state array into a 2d DataFrame.

    Args:
        arr: Array of shape (n_obs, n_mixtures, n_states)
        factor_names: Names of the latent factors.
    """
    n_obs, n_mixtures, n_states = arr.shape
    df = pd.DataFrame(
        data=np.asarray(arr).reshape(-1, n_states), columns=list(factor_names)
    )
    df["mixture"] = np.full((n_obs, n_mixtures), np.arange(n_mixtures)).flatten()
    return df


def _create_filtered_states(
    filtered_states: Array | np.ndarray,
    log_mixture_weights: Array | np.ndarray,
    update_info: pd.DataFrame,
    factors: tuple[str, ...],
    states_without_update: Array | np.ndarray,
    log_mixture_weights_without_update: Array | np.ndarray,
    periods_without_update: np.ndarray,
) -> pd.DataFrame:
    """Return the mean state of each person after the measurements of each period."""
    is_measurement = (update_info["purpose"] == "measurement").to_numpy()
    update_periods = update_info.index.get_level_values("aug_period").to_numpy()
    last_update = {
        int(period): i for i, period in enumerate(update_periods) if is_measurement[i]
    }
    states = {
        period: (filtered_states[i], log_mixture_weights[i])
        for period, i in last_update.items()
    } | {
        int(period): (states_without_update[i], log_mixture_weights_without_update[i])
        for i, period in enumerate(periods_without_update)
    }

    to_concat = []
    for period, (means, log_weights) in sorted(states.items()):
        weights = np.exp(np.asarray(log_weights))[..., None]
        df = pd.DataFrame((np.asarray(means) * weights).sum(axis=1), columns=factors)
        df["aug_period"] = period
        df["id"] = np.arange(len(df))
        to_concat.append(df)

    return pd.concat(to_concat)


def _process_residuals(
    residuals: Array | np.ndarray | tuple,
    update_info: pd.DataFrame,
) -> pd.DataFrame:
    to_concat = []
    n_obs, n_mixtures = residuals[0].shape
    for (aug_period, meas), data in zip(update_info.index, residuals, strict=False):
        df = pd.DataFrame(np.asarray(data).reshape(-1, 1), columns=["residual"])
        df["mixture"] = np.full((n_obs, n_mixtures), np.arange(n_mixtures)).flatten()
        df["aug_period"] = aug_period
        df["id"] = np.repeat(np.arange(n_obs), n_mixtures)
        df["measurement"] = meas
        to_concat.append(df)
    return pd.concat(to_concat)


def _process_residual_sds(
    residual_sds: Array | np.ndarray,
    update_info: pd.DataFrame,
) -> pd.DataFrame:
    return _process_residuals(residuals=residual_sds, update_info=update_info)


def _process_all_contributions(
    all_contributions: Array | np.ndarray,
    update_info: pd.DataFrame,
) -> pd.DataFrame:
    to_concat = []
    for (period, meas), contribs in zip(
        update_info.index, all_contributions, strict=False
    ):
        df = pd.DataFrame(
            data=np.asarray(contribs).reshape(-1, 1), columns=["contribution"]
        )
        df["measurement"] = meas
        df["aug_period"] = period
        df["id"] = np.arange(len(df))
        to_concat.append(df)
    return pd.concat(to_concat)
