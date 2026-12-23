"""Functions to process and prepare data for model estimation."""

import warnings
from collections.abc import Sequence
from typing import Any, Literal

import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import Array

from skillmodels.common.measurement_models import (
    MeasurementFamily,
    MeasurementModel,
    ObservationEvent,
    OrderedProbitMeasurement,
    TobitMeasurement,
    classify_observations,
    measurement_family_arrays,
)
from skillmodels.common.types import Anchoring, Labels


def process_data(
    df: pd.DataFrame,
    *,
    has_endogenous_factors: bool,
    labels: Labels,
    update_info: pd.DataFrame,
    anchoring_info: Anchoring,
    purpose: Literal["estimation", "anything", "simulation"] = "estimation",
    measurement_models: frozendict[str, MeasurementModel] | None = None,
) -> frozendict[str, Any]:  # noqa: PAN002 - arrays and column names
    """Process the data for estimation.

    Args:
        df: panel dataset in long format. It has a MultiIndex
            where the first level indicates the period and the second the individual.
        has_endogenous_factors: Whether the model includes endogenous factors.
        labels: Dict of lists with labels for the model quantities like
            factors, periods, controls, stagemap and stages. See :ref:`labels`
        update_info: DataFrame with one row per Kalman update needed
            in the likelihood function. See :ref:`update_info`.
        anchoring_info: Information about anchoring. See :ref:`anchoring`
        purpose: Whether the data is used for
            estimation (default, includes measurement data) or not.
        measurement_models: Per-variable observation models. If any update row is
            a probit or Tobit measurement, the measurements stay in float64 and an
            `events` array is returned. The `interval_columns` of a Tobit
            measurement must be columns of `df`.

    Returns a dictionary with keys:
        measurements: Array of shape (n_updates, n_obs) with data on
            observed measurements. NaN if the measurement was not observed. Only
            returned if estimation==True. float64 if a measurement is limited,
            else float32.
        events: Array of shape (n_updates, n_obs) with the int8
            `ObservationEvent` of each measurement, decided from the float64 data
            and bounds. Only returned for estimation with a limited measurement.
        interval_bounds: float64 array of shape (n_updates, n_obs, 2) with the
            lower and the upper end of the latent interval of each observation
            known only by an interval, NaN elsewhere. Only returned for estimation
            with a Tobit measurement that has `interval_columns`.
        controls: Array of shape (n_periods, n_obs, n_controls) with
            observed control variables for the measurement equations.
        observed_factors: Array of shape
            (n_periods, n_obs, n_observed_factors) with data on the observed factors.
            Where a factor listed in `labels.missing_observed_factor_moments` is
            missing, it holds the fill mean.
        missing_observed_factors: Names of the observed factors with fill moments
            that are missing somewhere in the data (estimation only; else empty).
        observed_factor_vars: Array of shape
            (n_periods, n_obs, len(missing_observed_factors)) with the fill
            variance where the factor is missing and 0 where it is observed.

    """
    df = pre_process_data(df=df, periods=labels.periods)
    df["constant"] = 1
    out = {}

    df = _add_copies_of_anchoring_outcome(df=df, anchoring_info=anchoring_info)
    interval_columns = {
        name: model.interval_columns
        for name, model in (measurement_models or {}).items()
        if isinstance(model, TobitMeasurement) and model.interval_columns is not None
    }
    if has_endogenous_factors:
        df = _augment_data_for_endogenous_factors(
            df=df,
            labels=labels,
            update_info=update_info,
            interval_columns=frozendict(interval_columns),
        )
    else:
        df.index = df.index.set_names(["id", "aug_period"])

    variables = tuple(update_info.index.get_level_values("variable"))
    families, lowers, uppers = measurement_family_arrays(
        measurement_models or frozendict(), variables
    )
    n_categories = tuple(
        model.n_categories
        if isinstance(
            model := (measurement_models or {}).get(var), OrderedProbitMeasurement
        )
        else None
        for var in variables
    )
    is_limited = families != int(MeasurementFamily.GAUSSIAN)
    has_limited = purpose == "estimation" and bool(is_limited.any())
    _check_data(
        df=df,
        update_info=update_info,
        labels=labels,
        purpose=purpose,
        limited_measurements=frozenset(
            update_info.index.get_level_values("variable")[is_limited]
        ),
        interval_columns=frozendict(interval_columns),
    )
    n_obs = int(len(df) / len(labels.aug_periods))
    has_intervals = has_limited and bool(interval_columns)
    if has_limited:
        # Validate the support of every submitted value, including rows that are
        # set to missing below because of missing controls.
        submitted = _generate_measurements_array(
            df=df, update_info=update_info, n_obs=n_obs
        )
        events = _generate_events_array(
            measurements=submitted,
            families=families,
            lowers=lowers,
            uppers=uppers,
            n_categories=n_categories,
            update_info=update_info,
            labels=labels,
            interval_bounds=_generate_interval_bounds_array(
                df=df,
                update_info=update_info,
                n_obs=n_obs,
                interval_columns=frozendict(interval_columns),
            )
            if has_intervals
            else None,
        )
        _fail_if_uncensored_values_are_constant(submitted, events, update_info)
    # The control mask applies to measurements only. Extract transition inputs
    # from the validated rows before that mask can erase values or moments.
    missing = tuple(
        f
        for f in labels.observed_factors
        if purpose == "estimation"
        and f in labels.missing_observed_factor_moments
        and df[f].isna().any()
    )
    out["missing_observed_factors"] = missing
    out["observed_factor_vars"] = _generate_observed_factor_vars_array(
        df=df, labels=labels, n_obs=n_obs, factors=missing
    )
    # Keep filled predictors separate from the raw measurement columns.
    predictors = df.copy(deep=False) if missing else df
    for factor in missing:
        mean_col, _ = labels.missing_observed_factor_moments[factor]
        predictors[factor] = df[factor].fillna(df[mean_col])
    out["observed_factors"] = _generate_observed_factor_array(
        df=predictors, labels=labels, n_obs=n_obs
    )
    del predictors

    df = _handle_controls_with_missings(
        df=df,
        controls=labels.controls,
        update_info=update_info,
        interval_columns=frozendict(interval_columns),
    )
    out["controls"] = _generate_controls_array(df=df, labels=labels, n_obs=n_obs)

    if purpose == "estimation":
        measurements = _generate_measurements_array(
            df=df, update_info=update_info, n_obs=n_obs
        )
        if has_limited:
            interval_bounds = (
                _generate_interval_bounds_array(
                    df=df,
                    update_info=update_info,
                    n_obs=n_obs,
                    interval_columns=frozendict(interval_columns),
                )
                if has_intervals
                else None
            )
            out["events"] = jnp.asarray(
                _generate_events_array(
                    measurements=measurements,
                    families=families,
                    lowers=lowers,
                    uppers=uppers,
                    n_categories=n_categories,
                    update_info=update_info,
                    labels=labels,
                    interval_bounds=interval_bounds,
                )
            )
            if interval_bounds is not None:
                out["interval_bounds"] = jnp.asarray(interval_bounds, dtype="float64")
            out["measurements"] = jnp.asarray(measurements, dtype="float64")
        else:
            out["measurements"] = jnp.array(measurements, dtype="float32")
    return frozendict(out)


def pre_process_data(
    df: pd.DataFrame,
    periods: Sequence[int],
) -> pd.DataFrame:
    """Balance panel data in long format, drop unnecessary periods and set index.

    Args:
        df: panel dataset in long format. It has a MultiIndex
            where the first level indicates the period and the second
            the individual.
        periods: The periods to keep in the balanced panel.

    Returns:
        balanced: balanced panel. It has a MultiIndex. The first
            enumerates individuals. The second level counts periods, starting at 0.

    """
    df = df.sort_index()
    df["__old_id__"] = df.index.get_level_values(0)
    df["__old_period__"] = df.index.get_level_values(1)

    # replace existing codes for periods and
    df.index.names = ["id", "period"]
    for level in [0, 1]:
        # df.index is a MultiIndex but typed as Index
        df.index = df.index.set_levels(range(len(df.index.levels[level])), level=level)  # ty: ignore[missing-attribute]

    # create new index
    ids = sorted(df.index.get_level_values("id").unique())
    new_index = pd.MultiIndex.from_product([ids, periods], names=["id", "period"])

    # set new index
    return df.reindex(new_index)


def _get_period_data_for_endogenous_factors(
    aug_period: int,
    period: int,
    df: pd.DataFrame,
    labels: Labels,
    update_info: pd.DataFrame,
    interval_columns: frozendict[str, tuple[str, str]] | None = None,
) -> pd.DataFrame:
    meas = _get_period_measurements(update_info=update_info, aug_period=aug_period)
    meas = _with_interval_columns(meas, interval_columns)
    controls = labels.controls
    observed = labels.observed_factors
    # `_check_data` reports absent moment columns where they are needed.
    moment_cols = [
        col
        for cols in labels.missing_observed_factor_moments.values()
        for col in cols
        if col in df.columns
    ]

    # Several factor mappings may share a physical moment column, or reuse a
    # column already selected above. Preserve its first position, not duplicates.
    columns = list(
        dict.fromkeys(
            [
                "id",
                *meas,
                *controls,
                *observed,
                *moment_cols,
                "period",
                "__old_id__",
                "__old_period__",
            ]
        )
    )
    out = df.query(f"period == {period}")[columns]
    out["aug_period"] = aug_period
    return out


def _augment_data_for_endogenous_factors(
    df: pd.DataFrame,
    labels: Labels,
    update_info: pd.DataFrame,
    interval_columns: frozendict[str, tuple[str, str]] | None = None,
) -> pd.DataFrame:
    """Make room for endogenous factors by doubling up the periods.

    Endogeneity means that current states influence the factor. Typically, this comes
    as an investment equation. We make that look like a transition for skillmodels'
    internal machinery.

    """
    df = df.reset_index()
    # Make sure dataset is balanced
    n_ids = df["id"].nunique()
    n_periods = df["period"].nunique()
    if n_ids * n_periods != df.shape[0]:
        raise ValueError("Dataset is not balanced: n_ids * n_periods != n_rows")
    if set(df["period"]) != set(labels.aug_periods_to_periods.values()):
        raise ValueError("Periods in data don't match expected periods")

    out = pd.concat(
        [
            _get_period_data_for_endogenous_factors(
                aug_period=aug_period,
                period=period,
                df=df,
                update_info=update_info,
                labels=labels,
                interval_columns=interval_columns,
            )
            for aug_period, period in labels.aug_periods_to_periods.items()
        ]
    )
    return out.set_index(["id", "aug_period"]).sort_index()


def _add_copies_of_anchoring_outcome(
    df: pd.DataFrame,
    anchoring_info: Anchoring,
) -> pd.DataFrame:
    df = df.copy()
    for factor in anchoring_info.factors:
        outcome = anchoring_info.outcomes[factor]
        df[f"{outcome}_{factor}"] = df[outcome]
    return df


def _check_data(  # noqa: C901
    df: pd.DataFrame,
    update_info: pd.DataFrame,
    labels: Labels,
    purpose: Literal["estimation", "anything", "simulation"],
    limited_measurements: frozenset[str] = frozenset(),
    interval_columns: frozendict[str, tuple[str, str]] | None = None,
) -> None:
    """Raise if variables are missing or Gaussian measurements have no variance.

    A constant probit or Tobit sample (all ones, all censored) is valid data. The
    interval columns of a measurement are required wherever it is.
    """
    var_report = pd.DataFrame(index=update_info.index[:0], columns=["problem"])
    for aug_period in labels.aug_periods:
        period_data = df.query(f"aug_period == {aug_period}")
        for cont in labels.controls:
            if cont not in period_data.columns or period_data[cont].isna().all():
                var_report.loc[(aug_period, cont), "problem"] = "Variable is missing"

        if purpose == "estimation":
            for meas in _get_period_measurements(
                update_info=update_info, aug_period=aug_period
            ):
                for col in (interval_columns or {}).get(meas, ()):
                    if col not in period_data.columns:
                        var_report.loc[(aug_period, col), "problem"] = (
                            "Variable is missing"
                        )
                if meas not in period_data.columns:
                    var_report.loc[(aug_period, meas), "problem"] = (
                        "Variable is missing"
                    )
                elif (
                    meas not in limited_measurements
                    and len(period_data[meas].dropna().unique()) == 1
                ):
                    var_report.loc[(aug_period, meas), "problem"] = (
                        "Variable has no variance"
                    )

        for factor in labels.observed_factors:
            moments = (
                labels.missing_observed_factor_moments.get(factor)
                if purpose == "estimation"
                else None
            )
            problems = _observed_factor_problems(period_data, factor, moments)
            for var, problem in problems.items():
                var_report.loc[(aug_period, var), "problem"] = problem

    var_report = var_report.to_string() if len(var_report) > 0 else ""

    if var_report:
        raise ValueError(var_report)


def _observed_factor_problems(
    period_data: pd.DataFrame, factor: str, moments: tuple[str, str] | None
) -> frozendict[str, str]:
    """Map variables to problems with an observed factor and its fill moments.

    Without `moments`, any missing value is a problem. With `moments`, missing
    values need a finite fill mean and a finite, non-negative fill variance.
    """
    if factor not in period_data.columns:
        return frozendict({factor: "Variable is missing"})
    missing = period_data[factor].isna()
    if moments is None:
        return frozendict({factor: "Variable has missings"} if missing.any() else {})
    absent = [col for col in moments if col not in period_data.columns]
    if absent:
        return frozendict(dict.fromkeys(absent, "Variable is missing"))
    mean, var = (period_data.loc[missing, col] for col in moments)
    if mean.isna().any() or var.isna().any():
        return frozendict(
            {factor: f"Variable has missings without fill moments {moments}"}
        )
    if not (np.isfinite(mean) & np.isfinite(var) & (var >= 0)).all():
        return frozendict(
            {
                factor: f"Variable has missings with infinite fill moments {moments} "
                "or a negative fill variance"
            }
        )
    return frozendict({})


def _handle_controls_with_missings(
    df: pd.DataFrame,
    controls: tuple[str, ...],
    update_info: pd.DataFrame,
    interval_columns: frozendict[str, tuple[str, str]] | None = None,
) -> pd.DataFrame:
    aug_periods = update_info.index.get_level_values(0).unique().tolist()
    problematic_index = df.index[:0]
    for aug_period in aug_periods:
        period_data = df.query(f"aug_period == {aug_period}")
        control_data = period_data[list(controls)]
        meas = _get_period_measurements(update_info=update_info, aug_period=aug_period)
        meas_data = period_data[list(_with_interval_columns(meas, interval_columns))]
        problem = control_data.isna().any(axis=1) & meas_data.notna().any(axis=1)
        problematic_index = problematic_index.union(period_data[problem].index)

    if len(problematic_index) > 0:
        old_names = df.loc[problematic_index][["__old_id__", "__old_period__"]]
        msg = "Set measurements to NaN because there are NaNs in the controls for:\n{}"
        msg = msg.format(list(map(tuple, old_names.to_numpy().tolist())))
        warnings.warn(msg, stacklevel=2)
        df = df.copy()
        df.loc[problematic_index] = np.nan
    return df


def _with_interval_columns(
    measurements: tuple[str, ...],
    interval_columns: frozendict[str, tuple[str, str]] | None,
) -> tuple[str, ...]:
    intervals = interval_columns or frozendict()
    return (
        *measurements,
        *(col for m in measurements for col in intervals.get(m, ())),
    )


def _get_period_measurements(
    update_info: pd.DataFrame,
    aug_period: int,
) -> tuple[str, ...]:
    if aug_period in update_info.index:
        measurements = list(update_info.loc[aug_period].index)
    else:
        measurements = []
    return tuple(measurements)


def _generate_measurements_array(
    df: pd.DataFrame,
    update_info: pd.DataFrame,
    n_obs: int,
) -> np.ndarray:
    arr = np.zeros((len(update_info), n_obs))
    for k, (aug_period, var) in enumerate(update_info.index):
        arr[k] = df.query(f"aug_period == {aug_period}")[var].to_numpy(dtype=float)
    return arr


def _generate_interval_bounds_array(
    df: pd.DataFrame,
    update_info: pd.DataFrame,
    n_obs: int,
    interval_columns: frozendict[str, tuple[str, str]],
) -> np.ndarray:
    """Return the `(lower, upper)` interval ends of each update row and person."""
    arr = np.full((len(update_info), n_obs, 2), np.nan)
    for k, (aug_period, var) in enumerate(update_info.index):
        if var in interval_columns:
            arr[k] = df.query(f"aug_period == {aug_period}")[
                list(interval_columns[var])
            ].to_numpy(dtype=float)
    return arr


def _fail_if_uncensored_values_are_constant(
    measurements: np.ndarray, events: np.ndarray, update_info: pd.DataFrame
) -> None:
    """Raise if a Tobit measurement has one repeated value, uncensored, in a period."""
    for row, codes, key in zip(measurements, events, update_info.index, strict=True):
        observed = codes != ObservationEvent.MISSING
        is_uncensored = (codes[observed] == ObservationEvent.DENSITY).all()
        if is_uncensored and observed.sum() > 1 and np.ptp(row[observed]) == 0:
            msg = f"The uncensored measurement {key} has no variance."
            raise ValueError(msg)


def _generate_events_array(
    measurements: np.ndarray,
    families: np.ndarray,
    lowers: np.ndarray,
    uppers: np.ndarray,
    n_categories: tuple[int | None, ...],
    update_info: pd.DataFrame,
    labels: Labels,
    interval_bounds: np.ndarray | None = None,
) -> np.ndarray:
    """Classify each float64 measurement of each update row into its event."""
    events = []
    for k, (aug_period, var) in enumerate(update_info.index):
        try:
            row = classify_observations(
                measurements[k],
                MeasurementFamily(int(families[k])),
                float(lowers[k]),
                float(uppers[k]),
                n_categories=n_categories[k],
                interval_bounds=None if interval_bounds is None else interval_bounds[k],
            )
        except ValueError as error:
            period = labels.aug_periods_to_periods[aug_period]
            msg = f"Measurement '{var}', period {period}: {error}"
            raise ValueError(msg) from error
        events.append(row)
    return np.stack(events)


def _generate_controls_array(
    df: pd.DataFrame,
    labels: Labels,
    n_obs: int,
) -> Array:
    arr = np.zeros((len(labels.aug_periods), n_obs, len(labels.controls)))
    for aug_period in labels.aug_periods:
        arr[aug_period] = df.query(f"aug_period == {aug_period}")[
            list(labels.controls)
        ].to_numpy()
    return jnp.array(arr, dtype="float32")


def _generate_observed_factor_vars_array(
    df: pd.DataFrame,
    labels: Labels,
    n_obs: int,
    factors: tuple[str, ...],
) -> Array:
    arr = np.zeros((len(labels.aug_periods), n_obs, len(factors)))
    for aug_period in labels.aug_periods:
        period_data = df.query(f"aug_period == {aug_period}")
        for k, factor in enumerate(factors):
            var_col = labels.missing_observed_factor_moments[factor][1]
            arr[aug_period, :, k] = np.where(
                period_data[factor].isna(), period_data[var_col], 0.0
            )
    # The endogenous guard must distinguish every positive variance from zero.
    return jnp.asarray(arr)


def _generate_observed_factor_array(
    df: pd.DataFrame,
    labels: Labels,
    n_obs: int,
) -> Array:
    arr = np.zeros((len(labels.aug_periods), n_obs, len(labels.observed_factors)))
    for aug_period in labels.aug_periods:
        arr[aug_period] = df.query(f"aug_period == {aug_period}")[
            list(labels.observed_factors)
        ].to_numpy()
    return jnp.array(arr, dtype="float32")
