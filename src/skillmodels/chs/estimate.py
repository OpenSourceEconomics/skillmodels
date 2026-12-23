"""One-call driver for the CHS Kalman-MLE estimator.

`estimate_chs` is a thin wrapper over `get_maximization_inputs`,
`optimagic.maximize` and `estimagic.estimate_ml`, giving CHS the same
`estimate_*(model_spec, data, options, ...) -> ...EstimationResult` surface as
`estimate_af` and `estimate_amn`. The result carries full ML inference: standard
errors, covariances, summaries. `get_maximization_inputs` stays public as the
power-user escape hatch for callers who want to drive the optimiser themselves.
"""

import dataclasses
from collections.abc import Sequence
from typing import Any

import numpy as np
import optimagic as om
import pandas as pd
from estimagic import estimate_ml
from optimagic.algorithms import ALL_ALGORITHMS, AVAILABLE_ALGORITHMS
from optimagic.typing import AggregationLevel

from skillmodels._beartype_conf import ESTIMATION_CONF, entry_point
from skillmodels.chs.maximization_inputs import get_maximization_inputs
from skillmodels.chs.options import CHSEstimationOptions
from skillmodels.chs.types import CHSEstimationResult
from skillmodels.common.constraints import (
    enforce_fixed_constraints,
    project_start_to_linear_equalities,
)
from skillmodels.common.identification import (
    fail_if_initial_state_unanchored,
    warn_if_overrestricted,
)
from skillmodels.common.model_spec import ModelSpec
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

    all_constraints = (*max_inputs["constraints"], *(constraints or ()))

    # Write every `FixedConstraintWithValue`'s target into the start vector.
    # optimagic's plain "fixed" constraint pins a parameter at its *start* value,
    # so a user constraint's `.value` only takes effect once enforced here. User
    # `constraints=` are merged only now; `get_maximization_inputs` enforced just
    # the internal (model-implied / `fixed_params`) constraints, so without this
    # a user-supplied fixed parameter would be silently held at its seed instead
    # of the requested value.
    start = enforce_fixed_constraints(start, all_constraints)

    # Reconcile connected ties and linear equalities in one set of coordinates.
    start = project_start_to_linear_equalities(start, all_constraints)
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
    if algorithm not in AVAILABLE_ALGORITHMS:
        msg = f"The package for the optimagic algorithm '{algorithm}' is not installed."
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
