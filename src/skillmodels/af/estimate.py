"""Main driver for the AF estimation procedure."""

from collections.abc import Sequence
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import optimagic as om
import pandas as pd
from jax import Array

from skillmodels._beartype_conf import ESTIMATION_CONF, entry_point
from skillmodels.af.initial_period import estimate_initial_period
from skillmodels.af.params import get_measurements_per_factor
from skillmodels.af.step_layout import (
    HistoricalParams,
    fail_if_spearman_unsupported_on_adapter,
)
from skillmodels.af.transition_period import estimate_transition_period
from skillmodels.af.types import (
    AFEstimationOptions,
    AFEstimationResult,
    AFPeriodResult,
    ConditionalDistribution,
)
from skillmodels.af.validate import (
    fail_if_unsupported_kappa_params,
    validate_af_model,
)
from skillmodels.amn.estimate import estimate_amn
from skillmodels.common.fixed_constraint import fail_if_invalid_fixed_params
from skillmodels.common.measurement_models import (
    OrderedProbitMeasurement,
    TobitMeasurement,
    classify_observations,
    resolve_measurement_family,
)
from skillmodels.common.model_spec import ModelSpec
from skillmodels.common.process_model import process_model
from skillmodels.common.selector import as_multi_index


@entry_point(ESTIMATION_CONF)
def estimate_af(
    model_spec: ModelSpec,
    data: pd.DataFrame,
    options: AFEstimationOptions | None = None,
    start_params: pd.DataFrame | None = None,
    fixed_params: pd.DataFrame | None = None,
    constraints: Sequence[om.constraints.Constraint] | None = None,
) -> AFEstimationResult:
    """Estimate a latent factor model using the Antweiler-Freyberger method.

    Sequential period-by-period MLE with Halton quadrature for numerical
    integration, following Antweiler and Freyberger (2025).

    The procedure estimates one period at a time:
    - Step 0: Fit initial distribution and measurement params for period 0
    - Step t (t >= 1): Estimate transition and measurement params using the
      estimated distribution from previous periods

    With observed factors, the Step-0 objective is the JOINT likelihood of the
    period-0 latent measurements and the observed factors (a single Gaussian
    mixture over both) -- a deliberate extension that also models the marginal of
    the observed factors, not the paper's conditional likelihood given observed
    factors. It coincides with the conditional estimand when that joint mixture is
    correctly specified (see `af.likelihood.af_loglike_initial` for the estimand
    and its assumption).

    Args:
        model_spec: Model specification (same as for CHS estimation).
        data: Dataset in long format with MultiIndex (id, period).
        options: AF-specific estimation options. If None, uses defaults.
        start_params: Optional starting parameter values. If provided, any
            matching index entries override the heuristic defaults. Uses the
            same 4-level MultiIndex as CHS params (category, period, name1,
            name2). Unmatched entries keep their heuristic values.
        fixed_params: Optional DataFrame with a "value" column pinning
            specified parameters to fixed values. Bounds are clamped equal
            to the value so the optimizer excludes them. Used, e.g., to pin
            time-invariant latent factors to identity transitions with zero
            shocks (same convention as CHS augmented periods).
        constraints: Optional list of optimagic Constraint objects. Only
            `om.EqualityConstraint` entries that select via
            `skillmodels.common.constraints.select_by_loc` are honoured.
            Two regimes:
            * **Cross-period**: members straddle multiple AF steps. Once
              any member is estimated in an earlier step, every other
              member (in not-yet-estimated periods) is pinned to that
              value via `fixed_params`.
            * **Within-step**: all members lie in the same step's
              params index (e.g. `investment_sds` at period t-1 and
              `meas_sds` at period t both live in step t). The constraint
              is forwarded verbatim to that step's `om.minimize` so the
              optimizer enforces equality during fitting.
            Other constraint types are ignored (AF's per-period MLE
            handles model-implied within-period constraints internally).

    Return:
        AFEstimationResult with per-period results and combined parameters.

    Scope:
        The investment equation is supported, but production shocks are
        assumed independent of investment shocks (kappa_t = 0 in the
        control-function form eta_theta,t = kappa_t*eta_I,t + eps_C,t).
        Endogenous investment (kappa_t != 0) is not implemented; passing
        parameters in a "kappa"/"kappa_t" category raises
        NotImplementedError.

    """
    jax.config.update("jax_enable_x64", val=True)

    if options is None:
        options = AFEstimationOptions()
    af_options = options

    fail_if_invalid_fixed_params(fixed_params)
    _validate_af_inputs(
        data,
        model_spec,
        fixed_params,
        tuple(constraints or ()),
        start_params,
        af_options,
    )
    processed_model = process_model(model_spec)

    # If AMN-based starts are requested, run the full AMN three-stage
    # estimator upfront and overlay its parameter estimates onto the
    # caller-supplied `start_params` (user values win on overlap).
    # After this the per-period MLE proceeds with `start_params_strategy
    # = "constant"` internally so the within-period Spearman pre-pass is
    # skipped (AMN's values are already in the optimizer's starting
    # neighbourhood).
    if af_options.start_params_strategy == "amn":
        amn_result = estimate_amn(
            model_spec=model_spec, data=data, for_start_values=True
        )
        amn_start = amn_result.params[["value"]]
        if start_params is not None:
            user_idx = start_params.index
            amn_start = amn_start.drop(
                index=amn_start.index.intersection(user_idx),
                errors="ignore",
            )
            start_params = pd.concat([amn_start, start_params]).sort_index()
        else:
            start_params = amn_start
        af_options = AFEstimationOptions(
            n_halton_points=af_options.n_halton_points,
            n_halton_points_shock=af_options.n_halton_points_shock,
            optimizer_algorithm=af_options.optimizer_algorithm,
            optimizer_options=dict(af_options.optimizer_options),
            two_stage=af_options.two_stage,
            coarse_fraction=af_options.coarse_fraction,
            stability_floor=af_options.stability_floor,
            n_obs_per_batch=af_options.n_obs_per_batch,
            start_params_strategy="constant",
            keep_conditional_distributions=(af_options.keep_conditional_distributions),
            n_halton_points_posterior_summary=(
                af_options.n_halton_points_posterior_summary
            ),
            bounds_distance=af_options.bounds_distance,
        )

    # Extract data arrays per period
    n_periods = processed_model.dimensions.n_periods
    factors = processed_model.labels.latent_factors
    controls_names = processed_model.labels.controls
    observed_factors = processed_model.labels.observed_factors

    # Identify endogenous (investment) factors
    endog_info = processed_model.endogenous_factors_info
    endogenous_factors = tuple(
        f
        for f in factors
        if f in endog_info.factor_info and endog_info.factor_info[f].is_endogenous
    )
    state_factors = tuple(f for f in factors if f not in endogenous_factors)

    # Align the full per-observation payload to one ID order on the adapter path, so the
    # mixed-calendar measurement rows pair with the right individual's controls and
    # latent payload (and reject an unbalanced panel that AF cannot positionally align).
    data = _maybe_align_adapter_panel(
        data, n_periods, model_spec, endogenous_factors, state_factors
    )

    period_data = _extract_period_data(
        data,
        n_periods,
        factors,
        controls_names,
        model_spec,
        observed_factors=observed_factors,
    )

    frames_by_period = _frames_by_period_from_data(data, n_periods)

    equality_groups = _extract_equality_groups(tuple(constraints or ()))
    step_constraints = constraints

    # Step 0: Initial period
    period_0_result, cond_dist = estimate_initial_period(
        model_spec=model_spec,
        processed_model=processed_model,
        measurements=period_data[0]["measurements"],
        controls=period_data[0]["controls"],
        af_options=af_options,
        state_factors=state_factors,
        start_params=start_params,
        fixed_params=fixed_params,
        observed_factors=observed_factors,
        observed_factor_values=period_data[0].get("observed_factors"),
        user_constraints=tuple(step_constraints or ()),
    )

    period_results: list[AFPeriodResult] = [period_0_result]
    conditional_dists: list[ConditionalDistribution] = [cond_dist]
    fixed_params = _propagate_equality_groups(
        period_results=tuple(period_results),
        fixed_params=fixed_params,
        equality_groups=equality_groups,
    )

    # Steps 1..T-1: Transition periods
    for t in range(1, n_periods):
        measurements_pt = get_measurements_per_factor(
            frozendict(model_spec.factors), period=t
        )
        if not measurements_pt:
            break

        prev_period_params = period_results[-1].params
        # The cumulative registry feeds the calendar adapter's fixed importance
        # block (source skills + static-persistent period-0 rows). Build it whenever
        # the layout path is active (reconstructed investment or static factors).
        needs_historical = any(
            (spec.is_endogenous and not spec.has_initial_distribution)
            or spec.af_state_role == "static_persistent"
            for spec in model_spec.factors.values()
        )
        historical = (
            HistoricalParams.from_param_frames(tuple(r.params for r in period_results))
            if needs_historical
            else None
        )

        period_t_result, cond_dist = estimate_transition_period(
            period=t,
            model_spec=model_spec,
            processed_model=processed_model,
            measurements=period_data[t]["measurements"],
            controls=period_data[t]["controls"],
            prev_measurements=period_data[t - 1]["measurements"],
            prev_controls=period_data[t - 1]["controls"],
            prev_period_params=prev_period_params,
            prev_distribution=cond_dist,
            frames_by_period=frames_by_period,
            historical=historical,
            af_options=af_options,
            endogenous_factors=endogenous_factors,
            observed_factors=observed_factors,
            observed_factor_data=period_data.get(t - 1, {}).get(
                "observed_factors", None
            ),
            start_params=start_params,
            fixed_params=fixed_params,
            user_constraints=tuple(step_constraints or ()),
        )
        period_results.append(period_t_result)
        conditional_dists.append(cond_dist)
        fixed_params = _propagate_equality_groups(
            period_results=tuple(period_results),
            fixed_params=fixed_params,
            equality_groups=equality_groups,
        )

    # Combine parameters from all periods
    all_params = pd.concat([r.params for r in period_results])

    # Return arrays on-device so a subsequent call to `estimate_af` can
    # reuse the JAX/XLA compilation cache (otherwise every sim in a
    # sweep recompiles every per-period likelihood + gradient).
    # Callers that need host residency (pickling, plotting, sending
    # across processes) should call `result.to_numpy()`, which drops
    # `samples_per_component` and clears caches as a side effect.
    if af_options.keep_conditional_distributions:
        conditional_dists_out = tuple(conditional_dists)
    else:
        conditional_dists_out = ()

    period_means = tuple(float(r.loglikelihood) for r in period_results)
    return AFEstimationResult(
        period_results=tuple(period_results),
        params=all_params,
        model_spec=model_spec,
        conditional_distributions=conditional_dists_out,
        success=all(r.success for r in period_results),
        loglikelihood=float(sum(period_means)),
        sequential_criterion=float(sum(period_means)),
        period_mean_criteria=period_means,
    )


def _frames_by_period_from_data(
    data: pd.DataFrame, n_periods: int
) -> frozendict[int, pd.DataFrame]:
    """Build per-period individual-ID-indexed frames for the calendar adapter.

    The adapter pairs each individual's destination-skill and source-investment rows by
    ID across periods, so the frames are kept ID-indexed rather than positionally
    concatenated. Level 1 is the period level (level 0 is the individual ID).
    """
    available_periods = set(data.index.get_level_values(1))
    return frozendict(
        {
            p: cast("pd.DataFrame", data.xs(p, level=1))
            for p in range(n_periods)
            if p in available_periods
        }
    )


def _align_adapter_panel(data: pd.DataFrame, n_periods: int) -> pd.DataFrame:
    """Canonicalise a balanced panel to one ID-sorted order for the adapter path.

    The calendar adapter sources mixed-calendar measurements on a sorted individual-ID
    intersection, while controls, observed factors, the period-0 conditional
    distribution, and the chain-link payloads are consumed positionally in input-row
    order. Sorting by `(id, period)` puts every per-observation array in the same ID
    order so the measurement row for an individual is paired with that same
    individual's controls and latent payload.

    AF aligns periods positionally, so the panel must be balanced: every individual
    must appear in every period. Raise otherwise.
    """
    period_level = str(data.index.names[1])
    period_values = data.index.get_level_values(period_level)
    present = [p for p in range(n_periods) if bool((period_values == p).any())]
    id_sets = {p: set(data.xs(p, level=period_level).index) for p in present}
    reference = id_sets[present[0]]
    for p in present[1:]:
        if id_sets[p] != reference:
            diff = sorted(reference.symmetric_difference(id_sets[p]))
            msg = (
                "AF calendar adapter requires a balanced panel: the individual set in "
                f"period {p} differs from period {present[0]} (e.g. {diff[:5]}). "
                "Provide every individual in every period."
            )
            raise ValueError(msg)
    return data.sort_index()


def _fail_if_measurements_have_invalid_values(
    data: pd.DataFrame, model_spec: ModelSpec
) -> None:
    """Check the values of probit and Tobit measurements in the periods of the model."""
    for name, model in model_spec.measurement_models.items():
        if name not in data:
            msg = f"The data have no column for the measurement '{name}'."
            raise ValueError(msg)
        used = {
            period
            for factor in model_spec.factors.values()
            for period, names in enumerate(factor.measurements)
            if name in names
        }
        rows = data.index.get_level_values(1).isin(used)
        # Raises an error for values that the measurement cannot have.
        classify_observations(
            data.loc[rows, name].to_numpy(dtype=float),
            *resolve_measurement_family(model),
        )


def _validate_af_inputs(
    data: pd.DataFrame,
    model_spec: ModelSpec,
    fixed_params: pd.DataFrame | None,
    constraints: tuple[om.constraints.Constraint, ...] | None,
    start_params: pd.DataFrame | None,
    af_options: AFEstimationOptions,
) -> None:
    """Reject unsupported AF input combinations before any fitting begins."""
    ordered = sorted(
        name
        for name, model in model_spec.measurement_models.items()
        if isinstance(model, OrderedProbitMeasurement)
    )
    if ordered:
        msg = (
            f"AF estimation of ordered-probit measurements {ordered} is not supported."
        )
        raise NotImplementedError(msg)
    with_intervals = sorted(
        name
        for name, model in model_spec.measurement_models.items()
        if isinstance(model, TobitMeasurement) and model.interval_columns is not None
    )
    if with_intervals:
        msg = (
            f"AF estimation of Tobit measurements with interval observations "
            f"{with_intervals} is not supported."
        )
        raise NotImplementedError(msg)
    _fail_if_measurements_have_invalid_values(data, model_spec)
    missing = [
        factor
        for factor in model_spec.missing_observed_factor_moments
        if data[factor].isna().any()
    ]
    if missing:
        msg = (
            "AF does not integrate missing observed factors out of the likelihood; "
            f"missing values in {missing}. Use CHS or complete the data."
        )
        raise NotImplementedError(msg)
    fail_if_spearman_unsupported_on_adapter(
        model_spec, af_options.start_params_strategy
    )
    validate_af_model(model_spec, fixed_params, constraints)
    fail_if_unsupported_kappa_params(start_params, fixed_params, constraints)


def _maybe_align_adapter_panel(
    data: pd.DataFrame,
    n_periods: int,
    model_spec: ModelSpec,
    endogenous_factors: tuple[str, ...],
    state_factors: tuple[str, ...],
) -> pd.DataFrame:
    """Canonicalise the panel when the source/destination calendar adapter is active.

    The adapter path is taken for a reconstructed endogenous factor
    (`has_initial_distribution=False`) or any static-persistent state factor. Plain AF
    models are returned unchanged.
    """
    reconstructed_endog = any(
        not model_spec.factors[f].has_initial_distribution for f in endogenous_factors
    )
    uses_layout = reconstructed_endog or any(
        model_spec.factors[f].af_state_role == "static_persistent"
        for f in state_factors
    )
    return _align_adapter_panel(data, n_periods) if uses_layout else data


def _extract_period_data(
    data: pd.DataFrame,
    n_periods: int,
    _factors: tuple[str, ...],
    controls_names: tuple[str, ...],
    model_spec: ModelSpec,
    observed_factors: tuple[str, ...] = (),
) -> frozendict[int, frozendict[str, Array]]:
    """Extract measurement, control, and observed factor arrays per period.

    Return:
        Dict mapping period -> {"measurements": Array, "controls": Array,
        "observed_factors": Array (if any)}.

    """
    period_data: dict[int, frozendict[str, Array]] = {}

    idx_names = data.index.names
    period_col = str(idx_names[1])

    for t in range(n_periods):
        measurements_pt = get_measurements_per_factor(
            frozendict(model_spec.factors), period=t
        )
        if not measurements_pt:
            continue

        all_measures: list[str] = []
        seen: set[str] = set()
        for measures in measurements_pt.values():
            for m in measures:
                if m not in seen:
                    seen.add(m)
                    all_measures.append(m)

        period_mask = data.index.get_level_values(period_col) == t
        period_df = data.loc[period_mask]

        meas_cols = [c for c in all_measures if c in period_df.columns]
        meas_array = jnp.array(
            period_df[meas_cols].to_numpy(dtype=np.float64, na_value=np.nan),
        )

        ctrl_arrays = []
        for ctrl in controls_names:
            if ctrl == "constant":
                ctrl_arrays.append(np.ones(len(period_df)))
            elif ctrl in period_df.columns:
                ctrl_arrays.append(period_df[ctrl].to_numpy(dtype=np.float64))
            else:
                ctrl_arrays.append(np.zeros(len(period_df)))
        ctrl_array = jnp.array(np.column_stack(ctrl_arrays))

        entry: dict[str, Array] = {
            "measurements": meas_array,
            "controls": ctrl_array,
        }

        if observed_factors:
            entry["observed_factors"] = _extract_observed_factors(
                period_df, observed_factors
            )

        period_data[t] = frozendict(entry)

    return frozendict(period_data)


def _extract_observed_factors(
    period_df: pd.DataFrame,
    observed_factors: tuple[str, ...],
) -> Array:
    """Extract observed factor values from a period's DataFrame."""
    obs_arrays = [
        period_df[of].to_numpy(dtype=np.float64)
        if of in period_df.columns
        else np.zeros(len(period_df))
        for of in observed_factors
    ]
    return jnp.array(np.column_stack(obs_arrays))


def _extract_equality_groups(
    constraints: tuple[om.constraints.Constraint, ...] | None,
) -> tuple[pd.MultiIndex, ...]:
    """Pull cross-period equality groups out of an optimagic constraints list.

    Honours `om.EqualityConstraint` instances whose selector is built via
    `functools.partial(skillmodels.common.constraints.select_by_loc, loc=...)`.
    The `loc` keyword lists the params that must be equal — those are the
    equality groups returned here.
    """
    if not constraints:
        return ()
    groups: list[pd.MultiIndex] = []
    for c in constraints:
        if not isinstance(c, om.EqualityConstraint):
            continue
        selector = c.selector
        keywords = getattr(selector, "keywords", None)
        if not keywords or "loc" not in keywords:
            continue
        loc = as_multi_index(keywords["loc"])
        if loc is not None and len(loc) > 1:
            groups.append(loc)
    return tuple(groups)


def _propagate_equality_groups(
    *,
    period_results: tuple[AFPeriodResult, ...],
    fixed_params: pd.DataFrame | None,
    equality_groups: tuple[pd.MultiIndex, ...],
) -> pd.DataFrame | None:
    """Propagate just-estimated values to all members of cross-period equality groups.

    For each equality group: if any member is in the union of
    `period_results[*].params`, pin every other member of the group
    (that is not already pinned by `fixed_params`) to that member's
    estimated value via additions to `fixed_params`. Subsequent
    periods' MLEs see those entries as fixed, enforcing equality
    across the chain.
    """
    if not equality_groups:
        return fixed_params

    estimated = pd.concat([r.params for r in period_results])
    if "value" in estimated.columns:
        estimated_series = estimated["value"]
    else:
        estimated_series = estimated.iloc[:, 0]

    if fixed_params is None or len(fixed_params) == 0:
        index_names = ["category", "period", "name1", "name2"]
        running = pd.DataFrame(
            {"value": []},
            index=pd.MultiIndex.from_tuples([], names=index_names),
        )
    else:
        running = fixed_params.copy()

    new_locs: list[tuple] = []
    new_values: list[float] = []
    for group in equality_groups:
        in_estimated = [loc for loc in group if loc in estimated_series.index]
        if not in_estimated:
            continue
        anchor_value = float(estimated_series.loc[in_estimated[0]])
        for loc in group:
            if loc in running.index:
                continue
            new_locs.append(loc)
            new_values.append(anchor_value)
    if not new_locs:
        return running

    addition = pd.DataFrame(
        {"value": new_values},
        index=pd.MultiIndex.from_tuples(new_locs, names=running.index.names),
    )
    return pd.concat([running, addition])
