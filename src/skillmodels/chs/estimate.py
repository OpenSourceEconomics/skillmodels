"""One-call driver for the CHS Kalman-MLE estimator.

`estimate_chs` is a thin wrapper over `get_maximization_inputs`,
`optimagic.maximize` and `estimagic.estimate_ml`, giving CHS the same
`estimate_*(model_spec, data, options, ...) -> ...EstimationResult` surface as
`estimate_af` and `estimate_amn`. The result carries full ML inference: standard
errors, covariances, summaries. `get_maximization_inputs` stays public as the
power-user escape hatch for callers who want to drive the optimiser themselves.
"""

import dataclasses

import numpy as np
import optimagic as om
import pandas as pd
from beartype import beartype
from estimagic import estimate_ml
from optimagic.algorithms import ALL_ALGORITHMS
from optimagic.typing import AggregationLevel

from skillmodels._beartype_conf import ESTIMATION_CONF
from skillmodels.chs.maximization_inputs import get_maximization_inputs
from skillmodels.chs.options import CHSEstimationOptions
from skillmodels.chs.types import CHSEstimationResult
from skillmodels.common.constraints import (
    enforce_fixed_constraints,
    get_fixed_and_tied_positions,
    get_probit_scale_constraints,
    project_start_to_linear_equalities,
    reconcile_start_to_equality,
)
from skillmodels.common.identification import (
    fail_if_initial_state_unanchored,
    warn_if_overrestricted,
)
from skillmodels.common.measurement_models import OrderedProbitMeasurement
from skillmodels.common.model_spec import ModelSpec
from skillmodels.common.process_data import pre_process_data
from skillmodels.common.process_model import process_model
from skillmodels.common.types import to_plain_dict


@beartype(conf=ESTIMATION_CONF)
def estimate_chs(
    model_spec: ModelSpec,
    data: pd.DataFrame,
    options: CHSEstimationOptions | None = None,
    start_params: pd.DataFrame | None = None,
    fixed_params: pd.DataFrame | None = None,
    constraints: list[om.constraints.Constraint] | None = None,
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
            `LinearConstraint` as one more linear constraint). Start values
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
        fail_if_initial_state_unanchored(model_spec, fixed_params, constraints)
        warn_if_overrestricted(model_spec, fixed_params, constraints)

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

    _fail_if_bounds_exclude_probit_scale(start, model_spec)
    all_constraints = [*max_inputs["constraints"], *(constraints or [])]
    _fail_if_empty_category_is_unidentified(model_spec, data, start, all_constraints)

    # Write every `FixedConstraintWithValue`'s target into the start vector.
    # optimagic's plain "fixed" constraint pins a parameter at its *start* value,
    # so a user constraint's `.value` only takes effect once enforced here. User
    # `constraints=` are merged only now; `get_maximization_inputs` enforced just
    # the internal (model-implied / `fixed_params`) constraints, so without this
    # a user-supplied fixed parameter would be silently held at its seed instead
    # of the requested value.
    start = enforce_fixed_constraints(start, all_constraints)

    # `estimate_ml` (via `om.minimize`) raises `InvalidParamsError` if the start
    # point violates any equality constraint. Seeding strategies (AMN/Spearman)
    # and user start_params fill each member independently, so pool each equality
    # group's seeded value onto the constraint surface -- honouring any fixed
    # member's enforced value so the line above is not averaged away.
    start = reconcile_start_to_equality(start, all_constraints)
    start = project_start_to_linear_equalities(start, all_constraints)

    # Default to OPG/jacobian-based inference (`hessian=False`): the numerical
    # Hessian costs O(n_params**2) Kalman passes and is prohibitive on real
    # models. The OPG uses the AD scores, which cost about one gradient; a
    # numerical Jacobian costs about n_params likelihood evaluations. Both are
    # overridable via `options.estimate_ml_options`.
    estimate_ml_kwargs = {
        "hessian": False,
        "jacobian": max_inputs["scores"],
        **to_plain_dict(options.estimate_ml_options),
    }
    if estimate_ml_kwargs["jacobian"] is max_inputs["scores"]:
        # The scores need more memory than the gradient. Compute them once here, so
        # that a lack of memory shows before the optimization and not after it.
        max_inputs["scores"](start)

    bounds = om.Bounds(lower=start["lower_bound"], upper=start["upper_bound"])

    optimize_result = om.maximize(
        fun=om.mark.likelihood(max_inputs["loglikeobs"]),
        fun_and_jac=max_inputs["loglike_and_gradient"],
        params=start[["value"]],
        algorithm=options.optimizer_algorithm,
        algo_options=to_plain_dict(options.optimizer_options) or None,
        bounds=bounds,
        constraints=all_constraints,
        error_handling=options.error_handling,
        logging=estimate_ml_kwargs.pop("logging", None),
    )
    res = estimate_ml(
        loglike=max_inputs["loglikeobs"],
        params=optimize_result.params,
        optimize_options=False,
        bounds=bounds,
        constraints=[_allow_rounding_error(c) for c in all_constraints],
        **estimate_ml_kwargs,
    )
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


def _fail_if_empty_category_is_unidentified(
    model_spec: ModelSpec,
    data: pd.DataFrame,
    params: pd.DataFrame,
    constraints: list[om.constraints.Constraint],
) -> None:
    """Raise if the data do not determine the cutpoints of an empty category.

    A category without observations in a period needs cutpoints that are fixed or tied
    to a period in which the category is observed. Otherwise the estimates drift: the
    last cutpoint grows without bound, neighbouring cutpoints collapse, or, for the
    first category, the intercept grows together with all cutpoints. Two-category
    measurements are not checked, as they are probits.
    """
    ordered = {
        var: model.n_categories
        for var, model in model_spec.measurement_models.items()
        if isinstance(model, OrderedProbitMeasurement) and model.n_categories > 2
    }
    if not ordered:
        return
    processed_model = process_model(model_spec)
    labels = processed_model.labels
    panel = pre_process_data(df=data, periods=labels.periods)
    panel = panel.dropna(subset=[c for c in labels.controls if c in panel.columns])
    period_of_row = panel.index.get_level_values(1)

    observed = {
        (aug_period, var): set(
            panel.loc[
                period_of_row == labels.aug_periods_to_periods[aug_period], var
            ].dropna()
        )
        for aug_period, var in processed_model.update_info.index
        if var in ordered
    }
    is_fixed, group = get_fixed_and_tied_positions(params, constraints)

    def is_determined(loc: tuple[str, int, str, str], category: int) -> bool:
        tied = group == group[params.index.get_loc(loc)]
        return bool(is_fixed[tied].any()) or any(
            category in observed.get((aug_period, var), set())
            for _, aug_period, var, _ in params.index[tied]
        )

    problems = []
    for (aug_period, var), codes in observed.items():
        n_categories = ordered[var]
        cutpoints = [
            ("cutpoints", aug_period, var, f"cutpoint_{k}")
            for k in range(1, n_categories)
        ]
        for category in set(range(n_categories)) - codes:
            if category == 0:
                location = [("controls", aug_period, var, "constant"), *cutpoints[1:]]
                ok = any(is_determined(loc, category) for loc in location)
            else:
                ok = all(
                    is_determined(loc, category)
                    for loc in cutpoints[category - 1 : category + 1]
                )
            if not ok:
                period = labels.aug_periods_to_periods[aug_period]
                problems.append(f"  - '{var}', period {period}: category {category}")
    if problems:
        msg = (
            "The data do not determine the cutpoints of these ordered-probit "
            "categories, which have no observations:\n"
            + "\n".join(problems)
            + "\nTie the cutpoints to those of a period in which the category is "
            "observed (`om.EqualityConstraint`), fix them, or merge categories."
        )
        raise ValueError(msg)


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
) -> None:
    """Raise if user bounds exclude the unit error SD of a probit measurement."""
    locs = [
        c.loc
        for c in get_probit_scale_constraints(
            update_info=process_model(model_spec).update_info,
            measurement_models=model_spec.measurement_models,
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
