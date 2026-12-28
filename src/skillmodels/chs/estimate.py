"""One-call driver for the CHS Kalman-MLE estimator.

`estimate_chs` is a thin wrapper over `get_maximization_inputs`,
`optimagic.maximize` and `estimagic.estimate_ml`, giving CHS the same
`estimate_*(model_spec, data, options, ...) -> ...EstimationResult` surface as
`estimate_af` and `estimate_amn`. The result carries full ML inference: standard
errors, covariances, summaries. `get_maximization_inputs` stays public as the
power-user escape hatch for callers who want to drive the optimiser themselves.
"""

import contextlib
import dataclasses
from collections.abc import Generator, Sequence
from typing import Any

import numpy as np
import optimagic as om
import pandas as pd
from estimagic import LikelihoodResult, estimate_ml
from optimagic.algorithms import ALL_ALGORITHMS, AVAILABLE_ALGORITHMS
from optimagic.exceptions import InvalidConstraintError
from optimagic.typing import AggregationLevel
from scipy import optimize

from skillmodels._beartype_conf import ESTIMATION_CONF, entry_point
from skillmodels.chs.maximization_inputs import get_maximization_inputs
from skillmodels.chs.options import CHSEstimationOptions
from skillmodels.chs.types import CHSEstimationResult
from skillmodels.common.constraints import (
    FixedConstraintWithValue,
    enforce_fixed_constraints,
    get_linear_restrictions,
    get_probit_scale_constraints,
    order_start_cutpoints,
    project_start_to_linear_equalities,
)
from skillmodels.common.identification import (
    fail_if_initial_state_unanchored,
    warn_if_overrestricted,
)
from skillmodels.common.measurement_models import (
    MeasurementFamily,
    MeasurementModel,
    ObservationEvent,
    OrderedProbitMeasurement,
    TobitMeasurement,
    classify_observations,
    resolve_measurement_family,
)
from skillmodels.common.model_spec import ModelSpec
from skillmodels.common.process_data import pre_process_data
from skillmodels.common.process_model import process_model
from skillmodels.common.types import to_plain_dict


@entry_point(ESTIMATION_CONF)
def estimate_chs(
    model_spec: ModelSpec,
    data: pd.DataFrame,
    options: CHSEstimationOptions | None = None,
    start_params: pd.DataFrame | None = None,
    fixed_params: pd.DataFrame | None = None,
    constraints: Sequence[om.constraints.Constraint] | None = None,
    lower_bounds: pd.Series | None = None,
    upper_bounds: pd.Series | None = None,
    *,
    require_initial_anchors: bool = True,
) -> CHSEstimationResult:
    """Estimate a latent factor model by Cunha-Heckman-Schennach Kalman MLE.

    Args:
        model_spec: Model specification (same object the other estimators
            consume).
        data: Dataset in long format with MultiIndex (id, period).
        options: CHS-specific tuning parameters, including the
            `optimizer_algorithm` / `optimizer_options` driving the
            `optimagic.maximize` call and the `start_params_strategy`
            seeding the `params_template`. Defaults to
            `CHSEstimationOptions()`.
        start_params: Optional starting values. Entries whose index matches
            the `params_template` overwrite the seeded `value` column;
            unmatched template entries keep their seeded values. Uses the
            standard 4-level MultiIndex (category, period, name1, name2).
        fixed_params: Optional DataFrame with a `"value"` column pinning
            parameters; forwarded to `get_maximization_inputs`, which turns
            each into a `FixedConstraintWithValue` so `optimagic` holds it
            fixed.
        constraints: Optional extra `optimagic` constraints, appended to the
            model-implied constraints from `get_maximization_inputs`.
        lower_bounds: Optional lower bounds, indexed like the `params_template`,
            that replace the template's bounds for those parameters: a floor on
            a measurement SD that would otherwise collapse, or `-inf` to drop a
            bound (optimagic counts each bound on a parameter in a
            `LinearConstraint` as one more linear constraint; for this reason,
            `cutpoint_2` is the only cutpoint that can have bounds). Start values
            below them are raised onto them.
        upper_bounds: Optional upper bounds, the counterpart of `lower_bounds`
            (e.g. `0` to restrict a loading's sign). Start values above them
            are lowered onto them.
        require_initial_anchors: When True (the default), run the
            estimator-agnostic period-0 anchor check
            (`fail_if_initial_state_unanchored`) and raise `ValueError` if the
            initial latent distribution has no scale or location anchor. Set
            False only for models that are
            intentionally location-under-identified -- e.g. the original CHS
            replication convention, where the initial latent mean is a free
            parameter seeded to 0 rather than pinned by an intercept
            normalization. When True it also emits a `UserWarning`
            (`warn_if_overrestricted`) for any period-0 orbit direction pinned
            more than once, since such surplus pins are testable restrictions
            rather than free normalizations.

    Return:
        `CHSEstimationResult` with the estimated `params`, the `success`
        flag, the maximised `loglikelihood`, the raw optimagic
        `optimize_result`, and the estimagic `likelihood_result` carrying ML
        inference (`.se()` / `.cov()` / `.summary()`).

    """
    options = options or CHSEstimationOptions()
    _fail_if_algorithm_is_unsupported(options.optimizer_algorithm)
    if require_initial_anchors:
        fail_if_initial_state_unanchored(
            model_spec, fixed_params, tuple(constraints or ())
        )
        warn_if_overrestricted(model_spec, fixed_params, tuple(constraints or ()))

    max_inputs = get_maximization_inputs(
        model_spec=model_spec,
        data=data,
        chs_options=options,
        fixed_params=fixed_params,
    )

    start = max_inputs["params_template"].copy()
    if start_params is not None:
        overlay = start_params["value"].reindex(start.index)
        start.loc[overlay.notna(), "value"] = overlay[overlay.notna()]

    _fail_if_unknown_parameters(start.index, lower_bounds, upper_bounds)
    if lower_bounds is not None:
        replacement = lower_bounds.reindex(start.index)
        locs = replacement.dropna().index
        start.loc[locs, "lower_bound"] = replacement[locs]
        start.loc[locs, "value"] = np.maximum(
            start.loc[locs, "value"], start.loc[locs, "lower_bound"]
        )

    if upper_bounds is not None:
        replacement = upper_bounds.reindex(start.index)
        locs = replacement.dropna().index
        start.loc[locs, "upper_bound"] = replacement[locs]
        start.loc[locs, "value"] = np.minimum(
            start.loc[locs, "value"], start.loc[locs, "upper_bound"]
        )

    scales = _fail_if_bounds_exclude_probit_scale(start, model_spec)
    all_constraints = (*max_inputs["constraints"], *(constraints or ()))
    pins = _limited_pins(start, scales, tuple(constraints or ()))
    _fail_if_empty_category_is_unidentified(model_spec, data, start, all_constraints)

    # Write every `FixedConstraintWithValue`'s target into the start vector.
    # optimagic's plain "fixed" constraint pins a parameter at its *start* value,
    # so a user constraint's `.value` only takes effect once enforced here. User
    # `constraints=` are merged only now; `get_maximization_inputs` enforced just
    # the internal (model-implied / `fixed_params`) constraints, so without this
    # a user-supplied fixed parameter would be silently held at its seed instead
    # of the requested value.
    start = enforce_fixed_constraints(start, all_constraints)

    # Reconcile connected ties and linear equalities in one set of coordinates.
    start = _reconcile_start(start, all_constraints, pins)
    # A model pin overrides an implicit robust floor, but never a bound that
    # the caller explicitly supplied. Check even when no projection was needed.
    if lower_bounds is not None:
        lower = lower_bounds.reindex(start.index).dropna()
        if (start.loc[lower.index, "value"] < lower).any():
            raise ValueError("The reconciled start violates a supplied lower bound.")
    if upper_bounds is not None:
        upper = upper_bounds.reindex(start.index).dropna()
        if (start.loc[upper.index, "value"] > upper).any():
            raise ValueError("The reconciled start violates a supplied upper bound.")

    # Default to OPG/jacobian-based inference (`hessian=False`): the numerical
    # Hessian costs O(n_params**2) Kalman passes and is prohibitive on real
    # models. The OPG uses the AD scores, which cost about one gradient; a
    # numerical Jacobian costs about n_params likelihood evaluations. Both are
    # overridable via `options.estimate_ml_options`.
    estimate_ml_kwargs: dict[str, Any] = {  # noqa: PAN002 - options of estimagic
        "hessian": False,
        "jacobian": max_inputs["scores"],
        **to_plain_dict(options.estimate_ml_options),
    }
    if estimate_ml_kwargs["jacobian"] is max_inputs["scores"]:
        # The scores need more memory than the gradient. Compute them once here, so
        # that a lack of memory shows before the optimization and not after it.
        max_inputs["scores"](start)

    bounds = om.Bounds(lower=start["lower_bound"], upper=start["upper_bound"])

    with _explain_limit_of_cutpoint_constraints(start.index):
        optimize_result = om.maximize(
            fun=om.mark.likelihood(max_inputs["loglikeobs"]),
            fun_and_jac=max_inputs["loglike_and_gradient"],
            params=start[["value"]],
            algorithm=options.optimizer_algorithm,
            algo_options=to_plain_dict(options.optimizer_options) or None,
            bounds=bounds,
            constraints=list(all_constraints),
            error_handling=options.error_handling,
            logging=estimate_ml_kwargs.pop("logging", None),
            log_options=estimate_ml_kwargs.pop("log_options", None),
        )
    res = estimate_ml(
        loglike=max_inputs["loglikeobs"],
        params=optimize_result.params,
        optimize_options=False,
        bounds=bounds,
        constraints=[_allow_rounding_error(c) for c in all_constraints],
        **estimate_ml_kwargs,
    )
    res = _with_score_matrix(res)
    res = dataclasses.replace(res, _optimize_result=optimize_result)

    loglikelihood = float(max_inputs["loglike"](res.params))

    return CHSEstimationResult(
        model_spec=model_spec,
        params=res.params,
        success=bool(optimize_result.success),
        loglikelihood=loglikelihood,
        optimize_result=optimize_result,
        likelihood_result=res,
    )


def _with_score_matrix(result: LikelihoodResult) -> LikelihoodResult:
    """Return `result` with a matrix of scores, also if there is only one person.

    optimagic flattens a derivative with one row when it converts the constraints.
    """
    scores = result._internal_jacobian  # noqa: SLF001
    if scores is None or scores.ndim > 1:
        return result
    return dataclasses.replace(result, _internal_jacobian=scores[None, :])


def _fail_if_algorithm_is_unsupported(algorithm: str) -> None:
    """Raise unless `algorithm` is an optimagic algorithm for scalar functions."""
    if algorithm not in ALL_ALGORITHMS:
        msg = f"optimagic has no algorithm '{algorithm}'."
        raise ValueError(msg)
    if ALL_ALGORITHMS[algorithm].algo_info.solver_type != AggregationLevel.SCALAR:
        msg = (
            f"The algorithm '{algorithm}' exploits a least-squares or likelihood "
            "structure, which `estimate_chs` does not provide. Use an algorithm for "
            "scalar functions, such as 'scipy_lbfgsb' or 'fides'."
        )
        raise ValueError(msg)
    if algorithm not in AVAILABLE_ALGORITHMS:
        msg = f"The package for the optimagic algorithm '{algorithm}' is not installed."
        raise ValueError(msg)


@contextlib.contextmanager
def _explain_limit_of_cutpoint_constraints(params_index: pd.Index) -> Generator[None]:
    """Name the rules for cutpoints if optimagic refuses the constraints.

    optimagic admits at most as many linear constraints as parameters in them, and the
    smallest distances between the cutpoints already reach this limit.
    """
    try:
        yield
    except InvalidConstraintError as error:
        if "Too many linear constraints" not in str(
            error
        ) or "cutpoints" not in params_index.get_level_values(0):
            raise
        msg = (
            "optimagic cannot combine these constraints with the smallest distances "
            "between the cutpoints of an ordered probit. If you tie a cutpoint across "
            "periods, tie all lower cutpoints of the same periods, too. Bounds are "
            "possible for `cutpoint_2` only; fix other cutpoints instead."
        )
        raise ValueError(msg) from error


def _reconcile_start(
    start: pd.DataFrame,
    constraints: tuple[om.constraints.Constraint, ...],
    pins: pd.Series,
) -> pd.DataFrame:
    """Move the start values to a point that satisfies ties and linear constraints."""
    # The means of tied cutpoints can lie beyond a neighbouring cutpoint.
    start = project_start_to_linear_equalities(start, constraints)
    ordered_start = order_start_cutpoints(start, constraints)
    if ordered_start is not start:
        start = project_start_to_linear_equalities(ordered_start, constraints)
    if len(pins) and not start.loc[pins.index, "value"].eq(pins).all():
        raise ValueError("Start projection changed a probit scale or first cutpoint.")
    return start


def _limited_pins(
    start: pd.DataFrame,
    scales: pd.Index,
    constraints: tuple[om.constraints.Constraint, ...],
) -> pd.Series:
    """Check all explicit overrides, including selectors spanning several pins."""
    targets = pd.DataFrame({"value": np.nan}, index=start.index)
    cut = (start.index.get_level_values(0) == "cutpoints") & (
        start.index.get_level_values(3) == "cutpoint_1"
    )
    targets.loc[cut, "value"] = 0.0
    targets.loc[start.index.isin(scales), "value"] = 1.0
    pins = targets["value"].dropna()
    if pins.empty:
        return pins
    rows = start.loc[pins.index]
    if (rows["lower_bound"] > pins).any() or (rows["upper_bound"] < pins).any():
        msg = "Bounds exclude a normalized probit scale or first cutpoint."
        raise ValueError(msg)
    for constraint in constraints:
        if isinstance(constraint, FixedConstraintWithValue):
            selected = np.asarray(constraint.selector(targets), dtype=float)
            if np.any(np.isfinite(selected) & (selected != constraint.value)):
                msg = "A fixed value conflicts with the probit scale or first cutpoint."
                raise ValueError(msg)
    return pins


def _fail_if_empty_category_is_unidentified(
    model_spec: ModelSpec,
    data: pd.DataFrame,
    params: pd.DataFrame,
    constraints: tuple[om.constraints.Constraint, ...],
) -> None:
    """Raise if the data do not determine the cutpoints of an empty category.

    If a category has no observations in a period, the cutpoints and the intercept of
    that period may be able to move in a direction in which no observed category gets
    less probability, at any value of the factors. Then they drift, collapse to their
    smallest distance, or are arbitrary. Fixed values, ties, linear constraints and
    finite bounds can rule out all such directions.

    A probit that is constant in a period and a Tobit whose observations are all at the
    same bound are the same problem with two categories: the intercept drifts.

    The check covers cutpoints and intercepts, at given values of all other parameters.
    """
    models = model_spec.measurement_models
    if not models:
        return
    processed_model = process_model(model_spec)
    labels = processed_model.labels
    panel = pre_process_data(df=data, periods=labels.periods)
    panel = panel.dropna(subset=[c for c in labels.controls if c in panel.columns])
    period_of_row = panel.index.get_level_values(1)

    observed = {
        (aug_period, var): _observed_categories(
            panel[period_of_row == labels.aug_periods_to_periods[aug_period]],
            var,
            models[var],
        )
        for aug_period, var in processed_model.update_info.index
        if var in models
        and resolve_measurement_family(models[var])[0] != MeasurementFamily.GAUSSIAN
    }
    empty = {
        key: tuple(k for k in range(_n_categories(models[key[1]])) if k not in codes)
        for key, codes in observed.items()
    }
    if not any(empty.values()):
        return

    row = pd.Series(range(len(params)), index=params.index)
    positions = {
        (aug_period, var): tuple(
            int(row[loc])
            for loc in (
                ("controls", aug_period, var, "constant"),
                *(
                    ("cutpoints", aug_period, var, f"cutpoint_{k}")
                    for k in range(1, _n_categories(models[var]))
                    if isinstance(models[var], OrderedProbitMeasurement)
                ),
            )
        )
        for aug_period, var in observed
    }
    can_move = _can_move_without_loss(
        params, constraints, frozendict(observed), frozendict(positions)
    )
    problems = [
        f"  - '{var}', period {labels.aug_periods_to_periods[aug_period]}: "
        + (
            (
                "no observation below the upper bound",
                "no observation above the lower bound",
            )[category]
            if isinstance(models[var], TobitMeasurement)
            else f"category {category}"
        )
        for (aug_period, var), categories in empty.items()
        if categories and can_move[list(positions[aug_period, var])].any()
        for category in categories
    ]
    if problems:
        msg = (
            "The data do not determine the cutpoints or the intercept of these "
            "measurements, which have no observations in a category or are all "
            "censored at the same bound:\n"
            + "\n".join(problems)
            + "\nTie all free cutpoints, and if necessary the intercept, to those of a "
            "period in which the category is observed (`om.EqualityConstraint`), fix "
            "them, merge categories, or drop the measurement from the period."
        )
        raise ValueError(msg)


def _n_categories(model: MeasurementModel) -> int:
    """Return the number of categories; the two of a Tobit are its censored sides."""
    return model.n_categories if isinstance(model, OrderedProbitMeasurement) else 2


def _observed_categories(
    data: pd.DataFrame, var: str, model: MeasurementModel
) -> frozenset[int]:
    """Return the categories with observations.

    An uncensored value and a finite interval of a Tobit are in both.
    """
    if not isinstance(model, TobitMeasurement):
        return frozenset(int(v) for v in data[var].dropna().astype(float).unique())
    events = classify_observations(
        data[var].to_numpy(dtype=float, na_value=np.nan),
        *resolve_measurement_family(model),
        interval_bounds=None
        if model.interval_columns is None
        else data[list(model.interval_columns)].to_numpy(dtype=float, na_value=np.nan),
    )
    categories = frozendict(
        {
            ObservationEvent.LOWER_TAIL: (0,),
            ObservationEvent.UPPER_TAIL: (1,),
            ObservationEvent.DENSITY: (0, 1),
            ObservationEvent.INTERVAL: (0, 1),
            ObservationEvent.MISSING: (),
        }
    )
    return frozenset(
        k for e in np.unique(events) for k in categories[ObservationEvent(e)]
    )


def _can_move_without_loss(
    params: pd.DataFrame,
    constraints: tuple[om.constraints.Constraint, ...],
    observed: frozendict[tuple[int, str], frozenset[int]],
    positions: frozendict[tuple[int, str], tuple[int, ...]],
) -> np.ndarray:
    """Return which intercepts and cutpoints can move without a loss of likelihood.

    `positions` has the rows of the intercept `a` and of the cutpoints `c_1, c_2, ...`
    of each measurement. Category `k` has the latent interval `(c_k - a, c_{k+1} - a]`.
    A direction is free of loss if the interval of no observed category gets smaller at
    either end. The smallest distance of the cutpoints of a measurement in a period does
    not count as a restriction: it only stops the collapse of an empty category.
    """
    columns = np.array(sorted({i for rows in positions.values() for i in rows}))
    column = {position: j for j, position in enumerate(columns)}

    rows, lower, upper = [], [], []
    for key, codes in observed.items():
        intercept, *cutpoints = (column[i] for i in positions[key])
        # A probit and a Tobit have one boundary, which is not a parameter.
        for k, cutpoint in enumerate(cutpoints or [None]):
            row = np.zeros(len(columns))
            if cutpoint is not None:
                row[cutpoint] += 1.0
            row[intercept] -= 1.0
            rows.append(row)
            # The boundary is the upper end of category k and the lower end of k + 1.
            lower.append(0.0 if k in codes else -np.inf)
            upper.append(0.0 if k + 1 in codes else np.inf)
    for r in get_linear_restrictions(params, constraints):
        is_within_measurement = r.is_cutpoint_distance and any(
            np.isin(r.positions, own).all() for own in positions.values()
        )
        if is_within_measurement or not np.isin(r.positions, columns).any():
            continue
        row = np.zeros(len(params))
        np.add.at(row, r.positions, r.weights)
        rows.append(row[columns])
        lower.append(0.0 if np.isfinite(r.lower) else -np.inf)
        upper.append(0.0 if np.isfinite(r.upper) else np.inf)

    bounds = params.iloc[columns]
    box = optimize.Bounds(
        np.where(np.isfinite(bounds["lower_bound"]), 0.0, -1.0),
        np.where(np.isfinite(bounds["upper_bound"]), 0.0, 1.0),
    )
    restrictions = optimize.LinearConstraint(np.array(rows), lower, upper)
    out = np.zeros(len(params), dtype=bool)
    for key, codes in observed.items():
        if len(codes) > max(len(positions[key]) - 1, 1):
            continue
        for position in positions[key]:
            for sign in (1.0, -1.0):
                objective = np.zeros(len(columns))
                objective[column[position]] = -sign
                solution = optimize.milp(
                    c=objective, constraints=restrictions, bounds=box
                )
                out[position] |= -solution.fun > 1e-6
    return out


def _allow_rounding_error(
    constraint: om.constraints.Constraint,
) -> om.constraints.Constraint:
    """Loosen the bounds of a linear constraint by more than the rounding error.

    estimagic checks the constraints at the estimates without a tolerance. Without
    this, an estimate at such a bound raises an error after the optimization.
    """
    if not isinstance(constraint, om.LinearConstraint):
        return constraint
    lower, upper = constraint.lower_bound, constraint.upper_bound
    return dataclasses.replace(
        constraint,
        lower_bound=None if lower is None else lower - 1e-8 * max(1.0, abs(lower)),
        upper_bound=None if upper is None else upper + 1e-8 * max(1.0, abs(upper)),
    )


def _fail_if_bounds_exclude_probit_scale(
    start: pd.DataFrame, model_spec: ModelSpec
) -> pd.Index:
    """Check the unit error SD bounds and return the normalized rows."""
    locs = [
        c.loc
        for c in get_probit_scale_constraints(
            update_info=process_model(model_spec).update_info,
            measurement_models=frozendict(model_spec.measurement_models),
        )
    ]
    bounds = start[start.index.isin(locs)]
    bad = bounds[(bounds["lower_bound"] > 1.0) | (bounds["upper_bound"] < 1.0)]
    if len(bad) > 0:
        msg = (
            "The measurement-error SD of a probit measurement is fixed to 1, but the "
            f"bounds exclude 1 for {list(bad.index)}."
        )
        raise ValueError(msg)
    return bounds.index


def _fail_if_unknown_parameters(
    params_index: pd.Index,
    lower_bounds: pd.Series | None,
    upper_bounds: pd.Series | None,
) -> None:
    """Raise if bounds are given for parameters that the model does not have."""
    for name, bounds in (("lower", lower_bounds), ("upper", upper_bounds)):
        if bounds is not None and not bounds.index.isin(params_index).all():
            unknown = list(bounds.index[~bounds.index.isin(params_index)])
            msg = f"`{name}_bounds` contains parameters not in the model: {unknown}"
            raise KeyError(msg)
