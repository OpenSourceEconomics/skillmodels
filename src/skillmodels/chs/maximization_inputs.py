"""Functions to create inputs for optimization of the log-likelihood."""

import functools
import warnings
from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optimagic as om
import pandas as pd
from jax import Array
from numpy.typing import NDArray
from scipy.special import ndtri

import skillmodels.chs.likelihood as lf
import skillmodels.chs.likelihood_debug as lfd
from skillmodels._beartype_conf import ESTIMATION_CONF, entry_point
from skillmodels.amn.estimate import estimate_amn
from skillmodels.amn.mixture_em import InsufficientCompleteCasesError
from skillmodels.amn.start_values import (
    get_amn_start_params,
    get_spearman_start_params,
)
from skillmodels.amn.types import AMNEstimationOptions, AMNEstimationResult
from skillmodels.chs.halfline import LimitedUpdates, get_limited_updates
from skillmodels.chs.kalman_filters import (
    calculate_sigma_scaling_factor_and_weights,
    is_all_linear,
    kalman_predict,
    linear_kalman_predict,
)
from skillmodels.chs.options import CHSEstimationOptions
from skillmodels.chs.process_debug_data import process_debug_data
from skillmodels.common.constraints import (
    FixedConstraintWithValue,
    add_bounds,
    align_index_names,
    enforce_fixed_constraints,
    get_constraints,
    get_cutpoint_constraints,
    get_probit_scale_constraints,
    order_start_cutpoints,
    project_to_probability_constraints,
)
from skillmodels.common.measurement_models import (
    GaussianMeasurement,
    MeasurementModel,
    OrderedProbitMeasurement,
    ProbitMeasurement,
    TobitMeasurement,
)
from skillmodels.common.model_spec import ModelSpec, Normalizations
from skillmodels.common.params_index import get_params_index
from skillmodels.common.parse_params import create_parsing_info
from skillmodels.common.process_data import process_data
from skillmodels.common.process_model import process_model
from skillmodels.common.types import ParsingInfo, ProcessedModel

jax.config.update("jax_enable_x64", True)  # noqa: FBT003

# The per-observation data, with the observations on axis 1.
_SLICED_DATA = (
    "measurements",
    "controls",
    "observed_factors",
    "observed_factor_vars",
    "events",
    "interval_bounds",
)


@entry_point(ESTIMATION_CONF)
def get_maximization_inputs(  # noqa: C901, PLR0915
    model_spec: ModelSpec,
    data: pd.DataFrame,
    *,
    chs_options: CHSEstimationOptions,
    fixed_params: pd.DataFrame | None = None,
) -> frozendict[str, Any]:  # noqa: PAN002 - values of unrelated types
    """Create inputs for optimagic's maximize function.

    Args:
        model_spec: The model specification. See: :ref:`model_specs`
        data: Dataset in long format.
        chs_options: CHS-specific tuning parameters. Its `start_params_strategy`
            decides how the `params_template` values are seeded; pass
            `CHSEstimationOptions(start_params_strategy="none")` when only the
            likelihood functions or the bare template are needed, since the
            `"amn"` strategy runs a full AMN estimation.
        fixed_params: Optional DataFrame with a ``"value"`` column pinning
            specified parameters to fixed values. Uses the same 4-level
            MultiIndex as the returned ``params_template``. Each matching
            entry becomes a `FixedConstraintWithValue` in the returned
            constraints list, so optimagic holds the parameter at the given
            value during optimization. When a fix overlaps a
            `ProbabilityConstraint` selector (e.g., a gamma of a ``log_ces``
            transition), optimagic's fold machinery keeps the remaining free
            entries on the implied simplex (see
            ``optimagic.ProbabilityConstraint``).

    Returns a dictionary with keys:
        loglike: A jax jitted function that takes an optimagic-style
            params dataframe as only input and returns a dict with entries:
            - "value": The scalar log likelihood
            - "contributions": An array with the log likelihood per observation
        debug_loglike: Similar to loglike, with the following differences:
            - It is not jitted and thus faster on the first call and debuggable
            - It will add intermediate results as additional entries in the returned
              dictionary. Those can be used for debugging and plotting.
        gradient: The gradient of the scalar log likelihood
            function with respect to the parameters.
        loglike_and_gradient: Combination of loglike and
            loglike_gradient that is faster than calling the two functions separately.
        scores: The derivatives of the per-observation log likelihoods, an array
            with one row per observation and one column per parameter. The rows are
            in the order of ``loglikeobs``, the columns in that of
            ``params_template``, whatever the order of the parameters passed in.
            Warns if entries are not finite.
        constraints: List of optimagic constraints that are implied by the
            model specification, extended by any user-supplied ``fixed_params``.
        params_template: Parameter DataFrame with correct index and
            bounds. The value column is empty except for the fixed constraints, which
            are set including the bounds.
        data_aug: DataFrame with augmented data. If model contains
            endogenous factors, we double up the number of periods in order to add

    """
    _fail_if_unsupported_measurements(model_spec)
    processed_model = process_model(model_spec)
    p_index = get_params_index(
        update_info=processed_model.update_info,
        labels=processed_model.labels,
        dimensions=processed_model.dimensions,
        transition_info=processed_model.transition_info,
        endogenous_factors_info=processed_model.endogenous_factors_info,
        measurement_models=frozendict(model_spec.measurement_models),
    )

    parsing_info = create_parsing_info(
        params_index=p_index,
        update_info=processed_model.update_info,
        labels=processed_model.labels,
        anchoring=processed_model.anchoring,
        has_endogenous_factors=processed_model.endogenous_factors_info.has_endogenous_factors,
    )
    processed_data = process_data(
        df=data,
        has_endogenous_factors=processed_model.endogenous_factors_info.has_endogenous_factors,
        labels=processed_model.labels,
        update_info=processed_model.update_info,
        anchoring_info=processed_model.anchoring,
        purpose="estimation",
        measurement_models=frozendict(model_spec.measurement_models),
    )
    limited_updates = get_limited_updates(
        update_info=processed_model.update_info,
        measurement_models=frozendict(model_spec.measurement_models),
        params_index=p_index,
    )
    events = processed_data.get("events")
    interval_bounds = processed_data.get("interval_bounds")

    # A physical observed input is repeated in both endogenous half-steps.
    # Marginalizing it separately in each half drops its posterior/cross-covariance.
    # Until it is carried jointly, reject uncertain inputs in prediction periods.
    # The final two augmented rows have no outgoing transition.
    if processed_model.endogenous_factors_info.has_endogenous_factors and np.any(
        np.asarray(processed_data["observed_factor_vars"][:-2]) > 0
    ):
        msg = (
            "CHS endogenous half-steps require a "
            "persistent joint missing-observed-factor state for "
            "positive-variance missing inputs. "
            "This combination is not yet supported; zero-variance fills and "
            "complete observed factors remain supported."
        )
        raise NotImplementedError(msg)

    # Possibly-missing observed factors augment the sigma-point input.
    sigma_scaling_factor, sigma_weights = calculate_sigma_scaling_factor_and_weights(
        n_states=processed_model.dimensions.n_latent_factors
        + len(processed_data["missing_observed_factors"]),
        kappa=chs_options.sigma_points_scale,
    )

    partialed_get_jnp_params_vec = functools.partial(
        _get_jnp_params_vec,
        target_index=p_index,
    )

    partialed_loglikes = {}
    for n, fun in {
        "ll": lf.log_likelihood,
        "llo": lf.log_likelihood_obs,
        "debug_ll": lfd.log_likelihood,
    }.items():
        partialed_loglikes[n] = _partial_some_log_likelihood(
            fun=fun,
            parsing_info=parsing_info,
            measurements=processed_data["measurements"],
            controls=processed_data["controls"],
            observed_factors=processed_data["observed_factors"],
            observed_factor_vars=processed_data["observed_factor_vars"],
            missing_observed_factors=processed_data["missing_observed_factors"],
            model=processed_model,
            sigma_weights=sigma_weights,
            sigma_scaling_factor=sigma_scaling_factor,
            chs_options=chs_options,
            events=events,
            limited_updates=limited_updates,
            interval_bounds=interval_bounds,
        )

    _jitted_loglike = jax.jit(partialed_loglikes["ll"])
    _jitted_loglikeobs = jax.jit(partialed_loglikes["llo"])
    _gradient = jax.jit(jax.grad(partialed_loglikes["ll"]))

    def _person_loglike(params_vec: Array, *person_data: Array | None) -> Array:
        # Observations are independent, so the gradient of one observation's
        # log-likelihood, vmapped over observations, gives all scores in about the
        # time of one gradient.
        return partialed_loglikes["llo"](
            params_vec,
            **{
                key: None if value is None else value[:, None]
                for key, value in zip(_SLICED_DATA, person_data, strict=True)
            },
        )[0]

    _person_scores = jax.jit(
        jax.vmap(jax.grad(_person_loglike), in_axes=(None, *[1] * len(_SLICED_DATA)))
    )

    def _data_slices() -> Iterator[frozendict[str, Array | None]]:
        """Yield the per-observation data in `chs_options.split_dataset` slices."""
        data = {
            "measurements": processed_data["measurements"],
            "controls": processed_data["controls"],
            "observed_factors": processed_data["observed_factors"],
            "observed_factor_vars": processed_data["observed_factor_vars"],
            "events": events,
            "interval_bounds": interval_bounds,
        }
        n_obs = data["measurements"].shape[1]
        step = int(n_obs / chs_options.split_dataset)
        for i in range(chs_options.split_dataset):
            stop = n_obs if i == chs_options.split_dataset - 1 else (i + 1) * step
            yield frozendict(
                {
                    key: None if value is None else value[:, i * step : stop]
                    for key, value in data.items()
                }
            )

    def loglike(params: pd.DataFrame) -> float:
        params_vec = partialed_get_jnp_params_vec(params)
        return float(_jitted_loglike(params_vec))

    def loglikeobs(params: pd.DataFrame) -> NDArray[np.floating]:
        params_vec = partialed_get_jnp_params_vec(params)
        return np.array(_jitted_loglikeobs(params_vec))

    def loglike_and_gradient(
        params: pd.DataFrame,
    ) -> tuple[float, NDArray[np.floating]]:
        params_vec = partialed_get_jnp_params_vec(params)
        crit = float(_jitted_loglike(params_vec))
        _grad = jnp.zeros_like(params_vec)
        for data_slice in _data_slices():
            _grad += _gradient(params_vec, **data_slice)
        grad = np.array(_grad)
        if not (np.isfinite(crit) and np.isfinite(grad).all()):
            # Raise rather than return, so `error_handling="continue"` can replace
            # the point by a penalty that rejects the step.
            msg = (
                f"The log-likelihood ({crit}) or its gradient "
                f"({int((~np.isfinite(grad)).sum())} entries) is non-finite."
            )
            raise FloatingPointError(msg)
        return crit, grad

    def scores(params: pd.DataFrame) -> NDArray[np.floating]:
        """Return the derivatives of the per-observation log-likelihoods.

        Rows are observations, columns the parameters in the order of `p_index`.
        """
        params_vec = partialed_get_jnp_params_vec(params)
        out = np.concatenate(
            [
                np.array(
                    _person_scores(
                        params_vec, *(data_slice[key] for key in _SLICED_DATA)
                    )
                )
                for data_slice in _data_slices()
            ]
        )
        n_bad = int((~np.isfinite(out).all(axis=1)).sum())
        if n_bad:
            warnings.warn(
                f"The scores of {n_bad} observations are not finite.",
                UserWarning,
                stacklevel=2,
            )
        return out

    def debug_loglike(params: pd.DataFrame) -> frozendict[str, Any]:  # noqa: PAN002 - values of unrelated types
        params_vec = partialed_get_jnp_params_vec(params)
        jax_output = partialed_loglikes["debug_ll"](params_vec)
        out = {key: np.array(value) for key, value in jax_output.items()}
        debug_data = frozendict(out | {"value": float(jax_output["value"])})
        return process_debug_data(debug_data=debug_data, model=processed_model)

    constraints = get_constraints(
        dimensions=processed_model.dimensions,
        labels=processed_model.labels,
        anchoring_info=processed_model.anchoring,
        update_info=processed_model.update_info,
        normalizations=processed_model.normalizations,
        endogenous_factors_info=processed_model.endogenous_factors_info,
        bounds_distance=chs_options.bounds_distance,
    )

    probit_scale_constraints = get_probit_scale_constraints(
        update_info=processed_model.update_info,
        measurement_models=frozendict(model_spec.measurement_models),
    )
    cutpoint_constraints = get_cutpoint_constraints(
        update_info=processed_model.update_info,
        measurement_models=frozendict(model_spec.measurement_models),
        # Categories without probability have no finite gradient, so the distance
        # stays positive even with `robust_bounds=False`.
        min_distance=max(chs_options.bounds_distance, 1e-6),
    )
    constraints = (
        *constraints,
        *probit_scale_constraints,
        *cutpoint_constraints,
    )

    if fixed_params is not None:
        fixed_constraints = _build_fixed_constraints_from_params(
            fixed_params, params_index=p_index
        )
        _fail_if_normalizations_are_fixed_elsewhere(
            fixed_constraints,
            normalizations=(*probit_scale_constraints, *cutpoint_constraints),
        )
        constraints = (*constraints, *fixed_constraints)

    params_template = pd.DataFrame(columns=["value"], index=p_index)
    params_template = add_bounds(
        params=params_template,
        bounds_distance=chs_options.bounds_distance,
    )
    params_template = enforce_fixed_constraints(
        params_template=params_template,
        constraints=constraints,
    )
    if not params_template.index.equals(p_index):
        raise ValueError("params_template index is not equal to p_index")
    # The generic SD lower bound does not apply to the fixed probit scale.
    probit_locs = [c.loc for c in probit_scale_constraints]
    params_template.loc[
        params_template.index.isin(probit_locs), "lower_bound"
    ] = -np.inf

    # The seeding heuristics are Gaussian; they see a working model in which the
    # limited measurements are Gaussian. Their values are start values only.
    seed_spec, seed_data = (
        (model_spec, data)
        if limited_updates is None
        else _get_gaussian_working_model(
            model_spec=model_spec,
            processed_model=processed_model,
            data=data,
            measurements=np.asarray(processed_data["measurements"], dtype=float),
            interval_bounds=None
            if interval_bounds is None
            else np.asarray(interval_bounds),
        )
    )
    strategy = chs_options.start_params_strategy
    if strategy == "spearman":
        params_template = get_spearman_start_params(
            model_spec=seed_spec,
            data=seed_data,
            params_template=params_template,
        )
    elif strategy == "amn":
        amn_result = _estimate_amn_for_chs_seeding(model_spec=seed_spec, data=seed_data)
        params_template = get_amn_start_params(
            model_spec=seed_spec,
            data=seed_data,
            params_template=params_template,
            amn_params=amn_result.params,
        )
    if strategy in ("spearman", "amn"):
        params_template = _seed_probit_start_values(
            params_template=params_template,
            measurements=np.asarray(processed_data["measurements"], dtype=float),
            update_info=processed_model.update_info,
            measurement_models=frozendict(model_spec.measurement_models),
            constraints=constraints,
            min_distance=chs_options.bounds_distance,
        )
    scale_constraints: list[om.constraints.Constraint] = [
        *probit_scale_constraints,
        *cutpoint_constraints,
    ]
    params_template = enforce_fixed_constraints(
        params_template=params_template, constraints=tuple(scale_constraints)
    )

    params_template = project_to_probability_constraints(
        params_template=params_template, constraints=constraints
    )
    if strategy in ("spearman", "amn"):
        _fail_if_start_params_incomplete(params_template)

    return frozendict(
        {
            "loglike": loglike,
            "loglikeobs": loglikeobs,
            "debug_loglike": debug_loglike,
            "loglike_and_gradient": loglike_and_gradient,
            "scores": scores,
            # A list, because optimagic refuses a tuple of constraints.
            "constraints": list(constraints),
            "params_template": params_template,
        }
    )


def _seed_probit_start_values(
    params_template: pd.DataFrame,
    measurements: np.ndarray,
    update_info: pd.DataFrame,
    measurement_models: frozendict[str, MeasurementModel],
    constraints: tuple[om.constraints.Constraint, ...],
    min_distance: float,
) -> pd.DataFrame:
    """Seed cutpoints and intercepts of (ordered) probit updates from category shares.

    With a unit-variance latent index around the intercept `mu` and `c_1 = 0`,
    `P(y <= k - 1) = Phi(c_k - mu)` gives `mu = -Phi^{-1}(F_0)` and
    `c_k = Phi^{-1}(F_{k-1}) - Phi^{-1}(F_0)`, where `F_j` is the observed share of
    codes `<= j`. Shares are clipped away from 0 and 1 and the cutpoints are kept
    strictly increasing, so empty categories still give a feasible start. Fixed
    parameters, such as a normalized intercept, keep their fixed values, and the free
    cutpoints move if they are not in order with the fixed ones.
    """
    out = params_template.copy()
    has_probit = False
    for row, (aug_period, var) in enumerate(update_info.index):
        model = measurement_models.get(var)
        if isinstance(model, OrderedProbitMeasurement):
            n_cat = model.n_categories
        elif isinstance(model, ProbitMeasurement):
            n_cat = 2
        else:
            continue
        has_probit = True
        values = measurements[row][~np.isnan(measurements[row])]
        if len(values) == 0:
            # Without data, start from equal shares.
            values = np.arange(n_cat)
        half_obs = 0.5 / len(values)
        shares = np.array([np.mean(values <= j) for j in range(n_cat - 1)])
        quantiles = ndtri(np.clip(shares, half_obs, 1 - half_obs))
        cutpoints = quantiles - quantiles[0]
        min_gap = max(0.05, 2 * min_distance)
        for k in range(1, n_cat - 1):
            cutpoints[k] = max(cutpoints[k], cutpoints[k - 1] + min_gap)
        if isinstance(model, OrderedProbitMeasurement):
            locs = [
                ("cutpoints", aug_period, var, f"cutpoint_{k}") for k in range(1, n_cat)
            ]
            out["value"] = out["value"].fillna(pd.Series(cutpoints, index=locs))
        out.loc[("controls", aug_period, var, "constant"), "value"] = -quantiles[0]
    if not has_probit:
        return params_template
    out = enforce_fixed_constraints(params_template=out, constraints=constraints)
    return order_start_cutpoints(out, constraints)


def _fail_if_unsupported_measurements(model_spec: ModelSpec) -> None:
    """Reject a probit or Tobit outcome used for anchoring.

    Anchoring maps a factor to the scale of the outcome, which a binary or censored
    outcome does not have.
    """
    if model_spec.anchoring is None:
        return
    limited_anchors = sorted(
        {
            outcome
            for outcome in model_spec.anchoring.outcomes.values()
            if not isinstance(
                model_spec.measurement_model(outcome), GaussianMeasurement
            )
        }
    )
    if limited_anchors:
        msg = (
            f"CHS anchoring requires Gaussian outcomes, but {limited_anchors} are "
            "probit, Tobit, or ordered-probit measurements."
        )
        raise NotImplementedError(msg)


def _get_gaussian_working_model(
    model_spec: ModelSpec,
    processed_model: ProcessedModel,
    data: pd.DataFrame,
    measurements: np.ndarray,
    interval_bounds: np.ndarray | None,
) -> tuple[ModelSpec, pd.DataFrame]:
    """Return the Gaussian model and the data that seed a limited model.

    An observation known only by an interval takes the mean of its finite ends.

    A limited measurement with the same value for all persons in a period is valid,
    but has no moments that could seed its parameters. The working model leaves it out
    in that period, so its parameters get the neutral start values.
    """
    if interval_bounds is not None:
        finite = np.isfinite(interval_bounds)
        n_finite = finite.sum(axis=2)
        totals = np.where(finite, interval_bounds, 0.0).sum(axis=2)
        measurements = np.where(
            n_finite > 0, totals / np.maximum(n_finite, 1), measurements
        )
        data = data.copy()
        for name, model in model_spec.measurement_models.items():
            if isinstance(model, TobitMeasurement) and model.interval_columns:
                ends = data[list(model.interval_columns)]
                centres = ends.where(np.isfinite(ends)).mean(axis=1)
                data[name] = data[name].fillna(centres)

    periods = processed_model.labels.aug_periods_to_periods
    constant = {
        (periods[aug_period], var)
        for (aug_period, var), values in zip(
            processed_model.update_info.index, measurements, strict=True
        )
        if len(np.unique(values[~np.isnan(values)])) <= 1
    }

    def without_constant(per_period: tuple[Mapping[str, float], ...]) -> tuple:  # noqa: IMM001 - field of a record of the user
        return tuple(
            {var: x for var, x in values.items() if (period, var) not in constant}
            for period, values in enumerate(per_period)
        )

    factors = {}
    for name, factor in model_spec.factors.items():
        norms = factor.normalizations
        factors[name] = replace(
            factor,
            measurements=tuple(
                tuple(var for var in variables if (period, var) not in constant)
                for period, variables in enumerate(factor.measurements)
            ),
            normalizations=norms
            and Normalizations(
                loadings=without_constant(norms.loadings),
                intercepts=without_constant(norms.intercepts),
            ),
        )
    return model_spec._replace(factors=factors, measurement_models={}), data


def _fail_if_normalizations_are_fixed_elsewhere(
    fixed_constraints: tuple[FixedConstraintWithValue, ...],
    normalizations: tuple[om.constraints.Constraint, ...],
) -> None:
    """Raise if `fixed_params` contradicts the scale or location of a latent index."""
    normalized = {
        c.loc: c.value
        for c in normalizations
        if isinstance(c, FixedConstraintWithValue)
    }
    conflicts = [
        (c.loc, c.value)
        for c in fixed_constraints
        if c.loc in normalized and c.value != normalized[c.loc]
    ]
    if conflicts:
        msg = (
            "The measurement-error SD of a probit or ordered-probit measurement is "
            "fixed to 1 and its first cutpoint to 0, but fixed_params pins "
            f"{conflicts}."
        )
        raise ValueError(msg)


def _estimate_amn_for_chs_seeding(
    model_spec: ModelSpec,
    data: pd.DataFrame,
) -> AMNEstimationResult:
    """Estimate AMN to seed CHS, falling back to the missing-data EM if needed.

    Tries the fast complete-case Stage-1 mixture (the standalone default). On an
    unbalanced panel with too few complete cases it retries explicitly with the
    missing-data EM under a seed-sized budget (one restart, capped iterations,
    capped rows). The fallback lives here, in the seeding caller, rather than
    inside `estimate_amn`, so the standalone estimator keeps one honest interface
    -- complete-case by default, raising when that is infeasible.

    `linearize_control_function=True` fits only the linear `cf` term even for
    higher-order (translog) kappa bases; the higher-order kappa terms then take
    their small start defaults.
    """
    # Cap the Stage-2 minimum-distance iterations: with the exact JAX gradient
    # each step is cheap, but a seed does not need full convergence, and the
    # cap bounds the cost on a large factor-period block.
    seed_md_options = frozendict({"stopping_maxiter": 500})
    try:
        return estimate_amn(
            model_spec=model_spec,
            data=data,
            options=AMNEstimationOptions(
                mixture_em_method="complete_case",
                optimizer_options=seed_md_options,
            ),
            linearize_control_function=True,
            for_start_values=True,
        )
    except InsufficientCompleteCasesError:
        warnings.warn(
            "AMN start-value seeding: too few complete cases for the complete-case "
            "Stage-1 mixture (unbalanced panel). Falling back to the missing-data "
            "EM under a seed-sized budget (1 restart, <=100 iterations, <=3000 "
            "rows).",
            RuntimeWarning,
            stacklevel=2,
        )
        return estimate_amn(
            model_spec=model_spec,
            data=data,
            options=AMNEstimationOptions(
                mixture_em_method="missing_data",
                em_n_init=1,
                em_max_iter=100,
                mixture_em_max_rows=3000,
                optimizer_options=seed_md_options,
                # This fit only seeds estimate_chs, which re-fits every parameter
                # from the data; the row cap can drop every observation of a rare
                # measurement, so tolerate never-observed columns with a neutral
                # seed rather than crashing the seeding step.
                allow_never_observed_measurements=True,
            ),
            linearize_control_function=True,
            for_start_values=True,
        )


def _fail_if_start_params_incomplete(params_template: pd.DataFrame) -> None:
    """Fail early if a seeded start point has any missing or non-finite value.

    A `"spearman"` or `"amn"` strategy must hand the optimiser a complete, finite
    start point. optimagic otherwise rejects it with an opaque error downstream,
    so surface the exact offending parameter rows here, where the seeding ran.
    """
    value = params_template["value"].to_numpy(dtype=float)
    bad_mask = ~np.isfinite(value)
    if bad_mask.any():
        bad = params_template.index[bad_mask]
        shown = ", ".join(str(tuple(loc)) for loc in bad[:10])
        more = "" if len(bad) <= 10 else f" (+{len(bad) - 10} more)"
        msg = (
            f"Start-value seeding left {len(bad)} parameter(s) without a finite "
            f"value: {shown}{more}. This start point is infeasible for "
            "estimation; check start_params_strategy and the model spec."
        )
        raise ValueError(msg)


def _build_fixed_constraints_from_params(
    fixed_params: pd.DataFrame,
    params_index: pd.MultiIndex,
) -> tuple[FixedConstraintWithValue, ...]:
    """Convert a user-provided ``fixed_params`` DataFrame into constraints.

    Each matching row becomes a ``FixedConstraintWithValue`` so optimagic
    can treat user fixes uniformly with model-implied fixes (normalisations,
    anchoring, augmented periods, ...). Entries whose index is not in
    ``params_index`` are ignored.

    Users typically key `fixed_params` by the public-facing `period`
    level name, while `params_index` uses `aug_period` internally.
    `MultiIndex.intersection` silently returns an empty index when
    the operands' level names differ, so the level names are
    normalised first via `align_index_names`.
    """
    aligned = align_index_names(fixed_params, target_names=tuple(params_index.names))
    common = params_index.intersection(aligned.index)
    return tuple(
        FixedConstraintWithValue(
            loc=idx,
            value=float(aligned.loc[idx, "value"]),
        )
        for idx in common
    )


def _partial_some_log_likelihood(
    fun: Callable,
    parsing_info: ParsingInfo,
    measurements: Array,
    controls: Array,
    observed_factors: Array,
    observed_factor_vars: Array,
    missing_observed_factors: tuple[str, ...],
    model: ProcessedModel,
    sigma_weights: Array,
    sigma_scaling_factor: Array,
    chs_options: CHSEstimationOptions,
    events: Array | None,
    limited_updates: LimitedUpdates | None,
    interval_bounds: Array | None = None,
) -> Callable:
    update_info = model.update_info
    iteration_periods, iteration_to_update = _get_iterations(
        update_info.index.get_level_values("aug_period").to_numpy()
    )
    is_measurement_iteration = (update_info["purpose"] == "measurement").to_numpy()[
        iteration_to_update
    ] | (iteration_to_update < 0)
    _aug_periods = pd.Series(iteration_periods)
    is_predict_iteration = ((_aug_periods - _aug_periods.shift(-1)) == -1).to_numpy()
    # iteration_to_period is used as an indexer to loop over arrays of different lengths
    # in a jax.lax.scan. It needs to work for arrays of length n_aug_periods and not
    # raise IndexErrors on tracer arrays of length n_aug_periods - 1 (i.e.
    # n_transitions). To achieve that, we replace the last aug_period by -1. If there
    # are endogenous factors, the last aug_period is found at index -2 (there should not
    # be measurements for endogenous factors in the "second half" of the last period).
    # Augmented-period timing: real period p -> even aug_period 2p (states half)
    # and odd 2p+1 (endogenous half). The investment level and its first-stage
    # prediction are produced at the same odd aug_period, so cf is a same-period
    # residual; transition[t] steps t->t+1, so cf formed at odd t enters theta at
    # t+1. With endogenous factors the terminal aug_period is aug_periods[-2],
    # dropping the non-existent final production transition rather than applying
    # one into a non-existent period.
    last_aug_period = (
        model.labels.aug_periods[-2]
        if parsing_info.has_endogenous_factors
        else model.labels.aug_periods[-1]
    )
    iteration_to_period = _aug_periods.replace(last_aug_period, -1).to_numpy()
    if max(iteration_to_period) >= last_aug_period:
        raise ValueError("Unexpected iteration_to_period configuration")

    # A control function makes the production equation non-linear in the raw
    # states (cf is a non-linear function of the latent states), so the linear
    # fast-path would silently bypass the cf DAG node. Force the unscented path.
    has_control_function = model.endogenous_factors_info.control_function is not None
    missing_observed_indices = tuple(
        model.labels.observed_factors.index(f) for f in missing_observed_factors
    )
    if is_all_linear(model.transition_info.function_names) and not has_control_function:
        constant_factor_indices = frozenset(
            i
            for i, f in enumerate(model.labels.latent_factors)
            if model.transition_info.function_names[f] == "constant"
        )
        predict_func = functools.partial(
            linear_kalman_predict,
            model.transition_info.func,
            latent_factors=model.labels.latent_factors,
            constant_factor_indices=constant_factor_indices,
            n_all_factors=model.dimensions.n_all_factors,
            missing_observed_indices=missing_observed_indices,
        )
    else:
        predict_func = functools.partial(
            kalman_predict,
            model.transition_info.func,
            missing_observed_indices=missing_observed_indices,
            local_kappa=chs_options.sigma_points_scale,
        )

    return functools.partial(
        fun,
        parsing_info=parsing_info,
        measurements=measurements,
        controls=controls,
        predict_func=predict_func,
        sigma_scaling_factor=sigma_scaling_factor,
        sigma_weights=sigma_weights,
        dimensions=model.dimensions,
        labels=model.labels,
        chs_estimation_options=chs_options,
        iteration_to_update=iteration_to_update,
        is_measurement_iteration=is_measurement_iteration,
        is_predict_iteration=is_predict_iteration,
        iteration_to_period=iteration_to_period,
        observed_factors=observed_factors,
        observed_factor_vars=observed_factor_vars,
        events=events,
        limited_updates=limited_updates,
        interval_bounds=interval_bounds,
    )


def _get_iterations(
    update_periods: NDArray[np.integer],
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return the period and the update of each iteration of the filter.

    Periods without any measurement get one iteration without an update, marked by -1.
    Otherwise the transition out of these periods would be skipped. Periods after the
    last update do not matter for the likelihood and get no iteration.
    """
    iterations = [
        (period, update)
        for period in range(update_periods.max() + 1)
        for update in np.flatnonzero(update_periods == period).tolist() or [-1]
    ]
    periods, updates = np.array(iterations).T
    return periods, updates


def _get_jnp_params_vec(params: pd.DataFrame, target_index: pd.MultiIndex) -> Array:
    if set(params.index) != set(target_index):
        additional_entries = params.index.difference(target_index).tolist()
        missing_entries = target_index.difference(params.index).tolist()
        msg = "Invalid params DataFrame. "
        if additional_entries:
            msg += f"Your params have additional entries: {additional_entries}. "
        if missing_entries:
            msg += f"Your params have missing entries: {missing_entries}. "
        raise ValueError(msg)

    dtype = params["value"].dtype
    if not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
        msg = f"The value column of params must be numeric, but has dtype {dtype}."
        raise TypeError(msg)
    return jnp.array(params.reindex(target_index)["value"].to_numpy(dtype=float))
