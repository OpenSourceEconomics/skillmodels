"""Constraint objects for a model specification."""

import functools
import itertools
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import optimagic as om
import pandas as pd
from scipy import optimize, sparse
from scipy.sparse import csgraph

import skillmodels.common.transition_functions as t_f_module
from skillmodels._typing import ParamsKey, ReadOnlyArray, read_only
from skillmodels.common.fixed_constraint import FixedConstraintWithValue
from skillmodels.common.measurement_models import (
    MeasurementModel,
    OrderedProbitMeasurement,
    ProbitMeasurement,
)
from skillmodels.common.params_index import get_investment_eq_index_tuples
from skillmodels.common.selector import (
    align_index_names,
    as_row_keys,
    select_by_loc,
)
from skillmodels.common.types import (
    Anchoring,
    ControlFunctionInfo,
    Dimensions,
    EndogenousFactorsInfo,
    Labels,
    MeasurementType,
    Normalizations,
)

__all__ = [
    "FixedConstraintWithValue",
    "add_bounds",
    "align_index_names",
    "collect_fixed_locs",
    "enforce_fixed_constraints",
    "filter_within_step_constraints",
    "get_constraints",
    "project_to_probability_constraints",
    "reconcile_start_to_equality",
    "select_by_loc",
]


def _equality_constraint_loc(c: om.constraints.Constraint) -> pd.MultiIndex | None:
    """Return the `loc` MultiIndex of a `select_by_loc`-style EqualityConstraint.

    Returns `None` for any other constraint type or selector shape, so
    callers can `continue` past unrecognised entries without nested
    guard clauses.
    """
    if not isinstance(c, om.EqualityConstraint):
        return None
    keywords = getattr(c.selector, "keywords", None)
    if not keywords:
        return None
    return _as_multi_index(keywords.get("loc"))


def _as_multi_index(loc: object) -> pd.MultiIndex | None:  # noqa: PAN001 - loc of a selector of the user
    """Return a `loc` that lists full parameter names as a `MultiIndex`."""
    if isinstance(loc, pd.MultiIndex):
        return loc
    loc = as_row_keys(loc)
    if isinstance(loc, list) and loc and all(isinstance(tup, tuple) for tup in loc):
        return pd.MultiIndex.from_tuples(loc)
    return None


def _pairwise_equality_locs(
    c: om.constraints.Constraint,
) -> tuple[pd.MultiIndex, ...] | None:
    """Return the aligned `select_by_loc` locs of a `PairwiseEqualityConstraint`.

    Each selector ties its members element-wise to the others, so the returned
    `MultiIndex`es are equal length and position `k` forms one equality group.
    Returns `None` for any other constraint type or selector shape.
    """
    if not isinstance(c, om.PairwiseEqualityConstraint):
        return None
    selectors = getattr(c, "selectors", None)
    if not selectors:
        return None
    locs: list[pd.MultiIndex] = []
    for sel in selectors:
        keywords = getattr(sel, "keywords", None)
        loc = _as_multi_index(keywords.get("loc") if keywords else None)
        if loc is None:
            return None
        locs.append(loc)
    if len({len(loc) for loc in locs}) != 1:
        return None
    return tuple(locs)


def filter_within_step_constraints(
    user_constraints: tuple[om.constraints.Constraint, ...] | None,
    params_index: pd.Index,
) -> tuple[om.constraints.Constraint, ...]:
    """Return user equality constraints fully contained in `params_index`.

    Used by AF's per-step optimizers to forward only those user-supplied
    `om.EqualityConstraint` objects whose `select_by_loc` `loc` MultiIndex
    is a subset of the current step's params index. Cross-period
    equalities (whose members straddle multiple steps) are handled
    separately by `_propagate_equality_groups` in
    `skillmodels.af.estimate`.
    """
    if not user_constraints:
        return ()
    idx_set = set(params_index)
    out: list[om.constraints.Constraint] = []
    for c in user_constraints:
        loc = _equality_constraint_loc(c)
        if loc is not None and all(tup in idx_set for tup in loc):
            out.append(c)
    return tuple(out)


def _fixed_loc_values(
    constraints: tuple[om.constraints.Constraint, ...],
) -> frozendict[ParamsKey, float]:
    """Map every `FixedConstraintWithValue.loc` tuple to its target `value`.

    The companion of `collect_fixed_locs` that keeps the value, so the
    equality reconciler can pool a group onto a fixed member's value
    rather than the group mean. Handles the same `loc` shapes
    (single 4-tuple, list/tuple of 4-tuples, `pd.MultiIndex`); string
    `loc`s are skipped as in `collect_fixed_locs`.
    """
    out: dict[ParamsKey, float] = {}
    for c in constraints:
        if not isinstance(c, FixedConstraintWithValue) or c.value is None:
            continue
        value = float(c.value)
        loc = c.loc
        if isinstance(loc, pd.MultiIndex):
            for tup in loc:
                out[tuple(tup)] = value
        elif isinstance(loc, tuple) and loc and not isinstance(loc[0], tuple):
            out[loc] = value
        elif isinstance(loc, (list, tuple)):
            for sub in loc:
                if isinstance(sub, tuple):
                    out[sub] = value
    return frozendict(out)


def _pooled_equality_value(
    members: tuple[ParamsKey, ...],
    params: pd.DataFrame,
    fixed_values: frozendict[ParamsKey, float],
) -> float:
    """Return the shared value an equality group's members must take.

    If any member is fixed (via a `FixedConstraintWithValue`), the group
    must take that fixed value -- averaging would move the fixed
    coordinate off its target. Conflicting fixed values within one group
    are infeasible and raise. Otherwise the group is averaged.
    """
    fixed = {fixed_values[m] for m in members if m in fixed_values}
    if len(fixed) > 1:
        msg = (
            f"Conflicting fixed values in an equality group: {sorted(fixed)}. "
            "Members tied by equality cannot be fixed to different values."
        )
        raise ValueError(msg)
    if fixed:
        return next(iter(fixed))
    return float(params["value"].reindex(members).mean())


def reconcile_start_to_equality(
    params: pd.DataFrame,
    equality_constraints: tuple[om.constraints.Constraint, ...],
) -> pd.DataFrame:
    """Pool each equality group's `value` so the start point satisfies it.

    `om.minimize` raises `InvalidParamsError` when an equality
    constraint is violated at the starting point. For each
    `om.EqualityConstraint` and each element-wise group of an
    `om.PairwiseEqualityConstraint` (e.g. the time-invariance ties on
    controls / loadings / meas_sds across periods), set every member's
    `value` to a single shared value: the value of a fixed member if the
    group contains a `FixedConstraintWithValue` (so a previously enforced
    fix is not averaged away), otherwise the group mean. Conflicting
    fixed values within one group raise. Returns a copy; `params` is not
    modified.
    """
    if not equality_constraints:
        return params
    out = params.copy()
    fixed_values = _fixed_loc_values(equality_constraints)
    for c in equality_constraints:
        loc = _equality_constraint_loc(c)
        if loc is not None and all(tup in out.index for tup in loc):
            members = list(loc)
            out.loc[members, "value"] = _pooled_equality_value(
                tuple(members), out, fixed_values
            )
            continue
        pairwise = _pairwise_equality_locs(c)
        if pairwise is None:
            continue
        for group in zip(*pairwise, strict=True):
            members = [m for m in group if m in out.index]
            if len(members) > 1:
                out.loc[members, "value"] = _pooled_equality_value(
                    tuple(members), out, fixed_values
                )
    return out


def project_start_to_linear_equalities(
    params: pd.DataFrame,
    constraints: tuple[om.constraints.Constraint, ...],
) -> pd.DataFrame:
    """Pool CHS equality components, then project onto the linear equations.

    Apply fixed values before calling. Pool each tied group within its common
    interval, using its pinned value if present. Starting from this point,
    minimize squared displacement across the original coordinates. As before,
    reject an affine projection outside the box even if a different point fits.
    """
    linear = [
        c
        for c in constraints
        if isinstance(c, om.LinearConstraint) and c.value is not None
    ]
    ties = [group for c in constraints for group in _tied_positions(c, params)]
    if not linear and not ties:
        return params

    fixed = np.zeros(len(params), dtype=bool)
    for c in constraints:
        if isinstance(c, om.FixedConstraint):
            fixed[_selected_positions(c.selector, params)] = True
    group = _component_indices(len(params), tuple(ties))
    x, pinned, bounds = _pool_components(params, group, fixed)
    if not linear:
        return params.assign(value=x[group])

    # In a group of k coordinates, changing the shared parameter by d costs
    # k*d**2. Solve in sqrt(k)*d, eliminating pinned components altogether.
    a = np.zeros((len(linear), len(x)))
    b = np.empty(len(linear))
    for i, constraint in enumerate(linear):
        selected = _selected_positions(constraint.selector, params)
        weights = np.asarray(constraint.weights, dtype=float)
        np.add.at(a[i], group[selected], weights)
        b[i] = constraint.value
    projected = _project_components(x, a, b, pinned, group, bounds)
    out = params.assign(value=projected[group])
    _fail_if_outside_bounds(out[~fixed])
    return out


def _component_indices(size: int, ties: tuple[tuple[int, ...], ...]) -> np.ndarray:
    """Number connected equality groups, including singleton parameters."""
    pairs = [pair for members in ties for pair in itertools.pairwise(members)]
    rows, columns = np.array(pairs, dtype=int).reshape(-1, 2).T
    graph = sparse.coo_array((np.ones(len(pairs)), (rows, columns)), (size, size))
    return csgraph.connected_components(graph, directed=False)[1]


def _pool_components(
    params: pd.DataFrame, group: np.ndarray, fixed: np.ndarray
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Intersect free members' bounds and propagate all pins transitively."""
    values = params["value"].to_numpy(dtype=float)
    counts = np.bincount(group)
    start = np.bincount(group, weights=values) / counts
    pinned = np.zeros(len(counts), dtype=bool)
    for i in np.flatnonzero(fixed):
        j = group[i]
        if pinned[j] and start[j] != values[i]:
            raise ValueError("Conflicting fixed values in an equality group.")
        pinned[j] = True
        start[j] = values[i]

    # A model pin (e.g. zero shock SD) overrides a generic robust floor.
    # The driver checks explicit user replacements separately, including pins.
    lower = np.full(len(start), -np.inf)
    upper = np.full(len(start), np.inf)
    if {"lower_bound", "upper_bound"} <= set(params.columns):
        lo = params["lower_bound"].to_numpy(dtype=float)
        hi = params["upper_bound"].to_numpy(dtype=float)
        np.maximum.at(lower, group[~fixed], lo[~fixed])
        np.minimum.at(upper, group[~fixed], hi[~fixed])
        conflict = (lower > upper) | (pinned & ((start < lower) | (start > upper)))
        if conflict.any():
            raise ValueError("Equality groups or fixed values violate the bounds.")
        tied = (counts > 1) & ~pinned
        start[tied] = np.clip(start[tied], lower[tied], upper[tied])
    return start, pinned, (lower, upper)


def _project_components(
    x: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    pinned: np.ndarray,
    group: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """Solve the weighted affine projection with row equilibration."""
    free = ~pinned & np.any(a != 0, axis=0)
    cost = np.sqrt(np.bincount(group)[free])
    reduced = a[:, free] / cost
    scale = np.max(np.abs(reduced), axis=1, initial=0.0)
    active = scale > 0
    new = x.copy()
    if active.any():
        matrix = reduced[active] / scale[active, None]
        rhs = (b[active] - a[active] @ x) / scale[active]
        step = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
        new[free] += step / cost

    # Snap a tiny overshoot only if the resulting point also passes the
    # equation check below. Leave larger violations for the bounds diagnostic.
    roundoff = 32 * np.finfo(float).eps * max(a.shape)
    clipped = np.clip(new, *bounds)
    near = np.abs(clipped - new) <= roundoff * (np.abs(x) + np.abs(new))
    new[near] = clipped[near]

    # Check every equation, even those with no free component. Scale the
    # residual by roundoff in this row, never by a fixed unit of measurement.
    error = np.abs(a @ new - b)
    size = np.abs(b) + np.abs(a) @ (np.abs(x) + np.abs(new))
    allowance = roundoff * size
    if not (
        np.isfinite(new).all()
        and np.isfinite(allowance).all()
        and np.all(error <= allowance)
    ):
        msg = (
            "No start point satisfies the linear constraints together with the "
            "fixed and equality constraints to working precision."
        )
        raise ValueError(msg)
    return new


def _fail_if_outside_bounds(moved: pd.DataFrame) -> None:
    """Reject an out-of-bounds free start even if the affine step was zero."""
    if not {"lower_bound", "upper_bound"} <= set(moved.columns):
        return
    inside = moved["value"].between(moved["lower_bound"], moved["upper_bound"])
    if not inside.all():
        msg = (
            "The start values closest to the given ones that satisfy the linear "
            f"constraints violate the bounds of {list(moved.index[~inside])}. Pass "
            "`start_params` that satisfy the linear constraints."
        )
        raise ValueError(msg)


def _selected_positions(selector: Callable, params: pd.DataFrame) -> np.ndarray:
    """Return the row positions in `params` that an optimagic selector picks."""
    positions = pd.DataFrame(
        {"value": np.arange(len(params), dtype=float)}, index=params.index
    )
    return np.asarray(selector(positions), dtype=float).ravel().astype(int)


def _tied_positions(
    constraint: om.constraints.Constraint, params: pd.DataFrame
) -> tuple[tuple[int, ...], ...]:
    """Return the groups of row positions that `constraint` holds equal."""
    if isinstance(constraint, om.EqualityConstraint):
        return (tuple(_selected_positions(constraint.selector, params).tolist()),)
    if isinstance(constraint, om.PairwiseEqualityConstraint):
        members = [
            _selected_positions(s, params).tolist() for s in constraint.selectors
        ]
        return tuple(zip(*members, strict=True))
    return ()


@dataclass(frozen=True)
class LinearRestriction:
    """The restriction `lower <= weights @ values[positions] <= upper`."""

    positions: ReadOnlyArray
    """Row positions in the params DataFrame."""
    weights: ReadOnlyArray
    """One weight for each position."""
    lower: float
    """Lower limit, `-inf` if there is none."""
    upper: float
    """Upper limit, equal to `lower` for an equation."""
    is_cutpoint_distance: bool = False
    """Whether this is only the smallest distance between two cutpoints."""


def get_linear_restrictions(
    params: pd.DataFrame, constraints: tuple[om.constraints.Constraint, ...]
) -> tuple[LinearRestriction, ...]:
    """Return fixed values, ties and linear constraints as linear restrictions.

    A `om.FixedConstraint` without a value holds the parameter at its value in
    `params`. Constraints of other types are left out.
    """
    out = []
    for c in constraints:
        if isinstance(c, om.FixedConstraint):
            selected = _selected_positions(c.selector, params)
            value = getattr(c, "value", None)
            values = (
                params["value"].to_numpy(dtype=float)[selected]
                if value is None
                else np.full(len(selected), float(value))
            )
            out += [
                LinearRestriction(read_only(np.array([i])), read_only(np.ones(1)), v, v)
                for i, v in zip(selected, values, strict=True)
            ]
        elif isinstance(c, om.LinearConstraint):
            selected = _selected_positions(c.selector, params)
            weights = np.broadcast_to(
                np.asarray(c.weights, dtype=float), selected.shape
            )
            lower = -np.inf if c.lower_bound is None else float(c.lower_bound)
            upper = np.inf if c.upper_bound is None else float(c.upper_bound)
            if c.value is not None:
                lower = upper = float(c.value)
            is_distance = (
                sorted(weights) == [-1.0, 1.0]
                and np.isposinf(upper)
                and set(params.index[selected].get_level_values(0)) == {"cutpoints"}
            )
            out.append(
                LinearRestriction(
                    read_only(selected),
                    read_only(weights),
                    lower,
                    upper,
                    bool(is_distance),
                )
            )
        else:
            out += [
                LinearRestriction(
                    read_only(np.array(pair)),
                    read_only(np.array([1.0, -1.0])),
                    0.0,
                    0.0,
                )
                for tie in _tied_positions(c, params)
                for pair in itertools.pairwise(tie)
            ]
    return tuple(out)


def order_start_cutpoints(
    params: pd.DataFrame, constraints: tuple[om.constraints.Constraint, ...]
) -> pd.DataFrame:
    """Move start cutpoints that are too close together or in the wrong order.

    Return `params` unchanged if the cutpoints satisfy all restrictions on their
    distance. Otherwise, solve a linear program for the closest point (sum of absolute
    changes) that also satisfies the bounds and every fixed value, tie and linear
    constraint linked to a cutpoint. Fixed parameters may lie outside their bounds.
    """
    values = params["value"].to_numpy(dtype=float)
    restrictions = get_linear_restrictions(params, constraints)
    distances = [r for r in restrictions if r.is_cutpoint_distance]
    if not distances or all(
        not r.weights @ values[r.positions] < r.lower for r in distances
    ):
        return params

    block = set(np.concatenate([r.positions for r in distances]).tolist())
    linked: list[LinearRestriction] = []
    while len(new := [r for r in restrictions if block & {*r.positions}]) > len(linked):
        linked = new
        block.update(*(r.positions.tolist() for r in linked))
    columns = np.array(sorted(block))
    n = len(columns)
    matrix = np.zeros((len(linked), n))
    for row, r in zip(matrix, linked, strict=True):
        np.add.at(row, np.searchsorted(columns, r.positions), r.weights)
    lower = np.array([r.lower for r in linked])
    upper = np.array([r.upper for r in linked])
    is_distance = np.array([r.is_cutpoint_distance for r in linked])

    is_fixed = np.array([len(r.positions) == 1 and r.lower == r.upper for r in linked])
    fixed = np.any(matrix[is_fixed] != 0, axis=0)
    box = np.column_stack([np.full(n, -np.inf), np.full(n, np.inf)])
    if {"lower_bound", "upper_bound"} <= set(params.columns):
        limits = params[["lower_bound", "upper_bound"]].to_numpy(dtype=float)
        box[~fixed] = limits[columns][~fixed]

    # Minimize sum(u) subject to -u <= x - start <= u and the restrictions. Prefer
    # cutpoints that are clearly apart to cutpoints at their smallest distance.
    eye = sparse.eye_array(n)
    start = values[columns]
    for wide in (np.maximum(0.05, 2 * lower), lower):
        solution = optimize.milp(
            c=np.repeat([0.0, 1.0], n),
            constraints=[
                optimize.LinearConstraint(
                    np.hstack([matrix, np.zeros_like(matrix)]),
                    np.where(is_distance, wide, lower),
                    upper,
                ),
                optimize.LinearConstraint(sparse.hstack([eye, -eye]), -np.inf, start),
                optimize.LinearConstraint(sparse.hstack([eye, eye]), start, np.inf),
            ],
            bounds=optimize.Bounds(
                np.append(box[:, 0], np.zeros(n)),
                np.append(box[:, 1], np.full(n, np.inf)),
            ),
        )
        if solution.x is not None:
            new_values = values.copy()
            new_values[columns] = np.where(fixed, start, solution.x[:n])
            return params.assign(value=new_values)
    names = list(
        params.index[np.unique(np.concatenate([r.positions for r in distances]))]
    )
    msg = (
        "No increasing cutpoints satisfy the bounds, fixed values, ties and linear "
        f"constraints together. The cutpoints are {names}."
    )
    raise ValueError(msg)


def collect_fixed_locs(
    constraints: tuple[om.constraints.Constraint, ...],
) -> frozenset[ParamsKey]:
    """Flatten every `FixedConstraintWithValue.loc` into a single set of tuples.

    Used by `project_to_probability_constraints` to decide which
    entries of a `ProbabilityConstraint` group are already pinned by
    an overlapping `FixedConstraintWithValue` and therefore must not
    be touched by the rescaling step.

    Handles every shape that `FixedConstraintWithValue.loc` permits
    per its type annotation: a single 4-tuple (`("loadings", 0, ...)`),
    a `tuple` / `list` of 4-tuples (used by the anchoring
    constraints), and a `pd.MultiIndex` (the type annotation allows
    it; the runtime needs to follow). String `loc`s (like
    `"mixture_weights"`) are deliberately skipped: they refer to
    a category prefix in the params index, not to a single
    parameter, and never belong to a probability fold.
    """
    fixed_locs: set[ParamsKey] = set()
    for c in constraints:
        if not isinstance(c, FixedConstraintWithValue):
            continue
        loc = c.loc
        if isinstance(loc, pd.MultiIndex):
            fixed_locs.update(tuple(t) for t in loc)
        elif isinstance(loc, tuple) and loc and not isinstance(loc[0], tuple):
            fixed_locs.add(loc)
        elif isinstance(loc, (list, tuple)):
            fixed_locs.update(sub for sub in loc if isinstance(sub, tuple))
    return frozenset(fixed_locs)


def project_to_probability_constraints(
    params_template: pd.DataFrame,
    constraints: tuple[om.constraints.Constraint, ...],
) -> pd.DataFrame:
    """Project starting values onto each `ProbabilityConstraint`'s simplex.

    Spearman / AMN seeding does not know about probability folds: the
    seeded entries don't sum to one. Walk every `ProbabilityConstraint`
    whose selector is the `select_by_loc(loc=list_of_tuples)` form and
    rescale its free members so they sum to `1 - sum(fixed_values)`.
    Entries also bound by a `FixedConstraintWithValue` keep their
    pinned value; only the remaining (free) entries are rescaled.
    Groups where the free entries sum to zero are left untouched --
    the user is on the hook for supplying a feasible start in that
    degenerate case.
    """
    fixed_locs = collect_fixed_locs(constraints)

    out = params_template.copy()
    for c in constraints:
        if not isinstance(c, om.ProbabilityConstraint):
            continue
        keywords = getattr(c.selector, "keywords", None)
        loc = as_row_keys(keywords.get("loc")) if keywords else None
        if not isinstance(loc, list):
            continue

        free_loc = [tup for tup in loc if tup not in fixed_locs]
        pinned_loc = [tup for tup in loc if tup in fixed_locs]
        if not free_loc:
            continue
        try:
            free_values = out.loc[free_loc, "value"]
        except KeyError:
            continue
        free_total = float(free_values.sum())
        if free_total <= 0 or not np.isfinite(free_total):
            continue

        pinned_total = float(out.loc[pinned_loc, "value"].sum()) if pinned_loc else 0.0
        target = max(0.0, 1.0 - pinned_total)
        if abs(free_total - target) < 1e-12:
            continue

        out.loc[free_loc, "value"] = free_values * (target / free_total)
    return out


def get_constraints(
    dimensions: Dimensions,
    labels: Labels,
    anchoring_info: Anchoring,
    update_info: pd.DataFrame,
    normalizations: frozendict[str, Normalizations],
    endogenous_factors_info: EndogenousFactorsInfo,
    bounds_distance: float,
) -> tuple[om.constraints.Constraint, ...]:
    """Generate constraints implied by the model specification.

    Args:
        dimensions: Dimensional information like n_states, n_periods, n_controls,
            n_mixtures. See :ref:`dimensions`.
        labels: Dict of lists with labels for the model quantities like
            factors, periods, controls, stagemap and stages. See :ref:`labels`
        anchoring_info: Information about anchoring. See :ref:`anchoring`
        update_info: DataFrame with one row per Kalman update needed
            in the likelihood function. See :ref:`update_info`.
        normalizations: Nested dictionary with information on normalized factor
            loadings and intercepts for each factor. See :ref:`normalizations`.
        endogenous_factors_info: Information about endogenous factors in the model.
        bounds_distance: Distance from zero/one used for soft-pinning shock
            standard deviations in carry-forward augmented periods.

    Returns:
        List of optimagic constraint objects.

    """
    constraints: list[om.constraints.Constraint] = []

    constraints += _get_normalization_constraints(
        normalizations=normalizations, factors=labels.latent_factors
    )
    constraints += _get_mixture_weights_constraints(dimensions.n_mixtures)
    constraints += _get_stage_constraints(
        stagemap=labels.aug_stagemap,
        stages=labels.aug_stages,
    )
    constraints += _get_constant_factors_constraints(
        labels=labels, endogenous_factors_info=endogenous_factors_info
    )
    constraints += _get_initial_states_constraints(
        n_mixtures=dimensions.n_mixtures,
        factors=labels.latent_factors,
    )
    constraints += _get_transition_constraints(
        labels=labels, endogenous_factors_info=endogenous_factors_info
    )
    constraints += _get_anchoring_constraints(
        update_info=update_info,
        controls=labels.controls,
        anchoring_info=anchoring_info,
        periods=labels.aug_periods,
    )
    if endogenous_factors_info.has_endogenous_factors:
        constraints += _get_constraints_for_augmented_periods(
            labels=labels,
            endogenous_factors_info=endogenous_factors_info,
            bounds_distance=bounds_distance,
        )

    return tuple(constraints)


def get_probit_scale_constraints(
    update_info: pd.DataFrame,
    measurement_models: frozendict[str, MeasurementModel],
) -> tuple[FixedConstraintWithValue, ...]:
    """Fix the measurement-error SD of every (ordered) probit measurement update to 1.

    A probit or ordered-probit measurement keeps its `meas_sds` row so the
    parameter index stays aligned with the update rows; the row is a fixed
    parameter, and the CHS likelihood uses a unit error SD for these updates
    regardless of its value.

    Args:
        update_info: DataFrame with one row per Kalman update, indexed by
            `(aug_period, variable)`.
        measurement_models: Per-variable observation models.

    Return:
        One `FixedConstraintWithValue` per probit or ordered-probit update row.

    """
    return tuple(
        FixedConstraintWithValue(loc=("meas_sds", aug_period, var, "-"), value=1.0)
        for aug_period, var in update_info.index
        if isinstance(
            measurement_models.get(var), ProbitMeasurement | OrderedProbitMeasurement
        )
    )


def get_cutpoint_constraints(
    update_info: pd.DataFrame,
    measurement_models: frozendict[str, MeasurementModel],
    min_distance: float,
) -> tuple[om.constraints.Constraint, ...]:
    """Fix the first cutpoint of every ordered-probit update to 0 and order the rest.

    Per update row `(aug_period, var)` with `K` categories:

    - `("cutpoints", aug_period, var, "cutpoint_1")` is fixed to 0, which
      normalizes the location of the latent index against the free intercept;
    - for `K >= 3`, the cutpoints `cutpoint_1, ..., cutpoint_{K-1}` increase
      by at least `min_distance`. Equal neighbours give a category without
      probability: the likelihood of its observations is zero and the gradient is not
      finite.

    Ties across periods are not imposed; add them as equality constraints.

    Args:
        update_info: DataFrame with one row per Kalman update, indexed by
            `(aug_period, variable)`.
        measurement_models: Per-variable observation models.
        min_distance: Smallest distance between neighbouring cutpoints.

    Return:
        The fixed and linear constraints of all ordered-probit update rows.

    """
    constraints: list[om.constraints.Constraint] = []
    for aug_period, var in update_info.index:
        model = measurement_models.get(var)
        if not isinstance(model, OrderedProbitMeasurement):
            continue
        locs = [
            ("cutpoints", aug_period, var, f"cutpoint_{k}")
            for k in range(1, model.n_categories)
        ]
        constraints.append(FixedConstraintWithValue(loc=locs[0], value=0.0))
        constraints.extend(
            om.LinearConstraint(
                selector=functools.partial(select_by_loc, loc=list(pair)),
                weights=np.array([-1.0, 1.0]),
                lower_bound=min_distance,
            )
            for pair in itertools.pairwise(locs)
        )
    return tuple(constraints)


def add_bounds(params: pd.DataFrame, bounds_distance: float) -> pd.DataFrame:
    """Add bounds for standard deviations to params.

    Lower and upper bounds are set to (minus) infinity; lower bounds for standard
    deviation-like parameters are set to *bounds_distance*. Note that the latter will be
    overridden for parameters where fixed constraints are imposed.

    Args:
        params: see :ref:`params`.
        bounds_distance: set standard deviation-like to this amount.

    Returns:
        Modified copy of params

    """
    df = params.copy()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="indexing past lexsort depth may impact performance.",
        )
        if "lower_bound" not in df.columns:
            df["lower_bound"] = -np.inf
        if "upper_bound" not in df.columns:
            df["upper_bound"] = np.inf

        df.loc["meas_sds", "lower_bound"] = bounds_distance
        df.loc["shock_sds", "lower_bound"] = bounds_distance

        cholcov_index = df.query("category == 'initial_cholcovs'").index.tolist()
        ind_tups = [tup for tup in cholcov_index if _is_diagonal_entry(tup)]
        df.loc[ind_tups, "lower_bound"] = bounds_distance

    return df


def _is_diagonal_entry(ind_tup: ParamsKey) -> bool:
    name2 = str(ind_tup[-1])
    middle_pos = int(len(name2) // 2)
    if (
        len(name2) % 2 == 0
        or name2[middle_pos] != "-"
        or name2[:middle_pos] != name2[middle_pos + 1 :]
    ):
        is_diag = False
    else:
        is_diag = True
    return is_diag


def _get_normalization_constraints(
    normalizations: frozendict[str, Normalizations],
    factors: tuple[str, ...],
) -> tuple[om.constraints.Constraint, ...]:
    """List of constraints to enforce normalizations.

    Args:
        normalizations: Mapping from factor name to Normalizations instance.
        factors: Tuple of factor names to process.

    Returns:
        List of constraint objects.

    """
    periods = range(len(normalizations[factors[0]].loadings))

    constraints: list[om.constraints.Constraint] = []
    for factor in factors:
        for period in periods:
            for meas, normval in normalizations[factor].loadings[period].items():
                loc = ("loadings", period, meas, factor)
                constraints.append(FixedConstraintWithValue(loc=loc, value=normval))
            for meas, normval in normalizations[factor].intercepts[period].items():
                loc = ("controls", period, meas, "constant")
                constraints.append(FixedConstraintWithValue(loc=loc, value=normval))

    return tuple(constraints)


def _get_mixture_weights_constraints(
    n_mixtures: int,
) -> tuple[om.constraints.Constraint, ...]:
    """Constrain mixture weights to be between 0 and 1 and sum to 1."""
    loc = "mixture_weights"
    if n_mixtures == 1:
        return (FixedConstraintWithValue(loc=loc, value=1.0),)
    return (
        om.ProbabilityConstraint(selector=functools.partial(select_by_loc, loc=loc)),
    )


def _get_stage_constraints(
    stagemap: tuple[int, ...],
    stages: tuple[int, ...],
) -> tuple[om.constraints.Constraint, ...]:
    """Equality constraints for transition and shock parameters within stages.

    Args:
        stagemap: map aug_periods to aug_stages
        stages: aug_stages

    Returns:
        List of constraint objects.

    """
    constraints: list[om.constraints.Constraint] = []

    stages_to_periods: dict[int, list[int]] = {stage: [] for stage in stages}
    for aug_period, stage in enumerate(stagemap):
        stages_to_periods[stage].append(aug_period)

    for stage_periods in stages_to_periods.values():
        if len(stage_periods) > 1:
            loc_trans = [("transition", p) for p in stage_periods]
            loc_q = [("shock_sds", p) for p in stage_periods]
            constraints.append(
                om.PairwiseEqualityConstraint(
                    selectors=[
                        functools.partial(select_by_loc, loc=loc) for loc in loc_trans
                    ],
                ),
            )
            constraints.append(
                om.PairwiseEqualityConstraint(
                    selectors=[
                        functools.partial(select_by_loc, loc=loc) for loc in loc_q
                    ],
                ),
            )

    return tuple(constraints)


def _get_constant_factors_constraints(
    labels: Labels,
    endogenous_factors_info: EndogenousFactorsInfo,
) -> tuple[om.constraints.Constraint, ...]:
    """Fix shock variances of constant factors to zero.

    Args:
        labels: Dict of lists with labels for the model quantities like
            factors, periods, controls, stagemap and stages. See :ref:`labels`
        endogenous_factors_info: Information about endogenous factors. Used to
            mirror `get_transition_index_tuples`, which stops at
            `aug_periods[:-2]` when endogenous factors are present (otherwise
            `[:-1]`). The params index has no transition/shock entries at the
            final transition aug-period, so a naive `[:-1]` loop would emit one
            orphan `shock_sds` loc that trips the optimagic selector.

    Returns:
        List of constraint objects.

    """
    last = -2 if endogenous_factors_info.has_endogenous_factors else -1
    transition_augs = labels.aug_periods[:last]
    constraints: list[om.constraints.Constraint] = []
    for f, factor in enumerate(labels.latent_factors):
        if labels.transition_names[f] == "constant":
            for aug_period in transition_augs:
                loc = ("shock_sds", aug_period, factor, "-")
                constraints.append(
                    FixedConstraintWithValue(loc=loc, value=0.0),
                )
    return tuple(constraints)


def _get_initial_states_constraints(
    n_mixtures: int,
    factors: tuple[str, ...],
) -> tuple[om.constraints.Constraint, ...]:
    """Enforce that the x values of the first factor are increasing.

    Otherwise the model would only be identified up to the order of the start factors.

    Args:
        n_mixtures: number of elements in the mixture of normal of the factors.
        factors: the latent factors of the model

    Returns:
        List of constraint objects.

    """
    if n_mixtures > 1:
        locs = [
            ("initial_states", 0, f"mixture_{emf}", factors[0])
            for emf in range(n_mixtures)
        ]
        return (
            om.IncreasingConstraint(
                selector=functools.partial(select_by_loc, loc=locs)
            ),
        )
    return ()


def _get_carry_forward_aug_periods(
    factor: str, endogenous_factors_info: EndogenousFactorsInfo
) -> tuple[int, ...]:
    """Return the augmented periods out of which the factor moves unchanged.

    A state is measured in the first half of a period and changes after the second;
    for an endogenous factor it is the reverse.
    """
    if not endogenous_factors_info.has_endogenous_factors:
        return ()
    carried_from = (
        MeasurementType.STATES
        if endogenous_factors_info.factor_info[factor].is_state
        else MeasurementType.ENDOGENOUS_FACTORS
    )
    meas_types = endogenous_factors_info.aug_periods_to_aug_period_meas_types
    return tuple(k for k, v in meas_types.items() if v == carried_from)


def _get_transition_constraints(
    labels: Labels,
    endogenous_factors_info: EndogenousFactorsInfo,
) -> tuple[om.constraints.Constraint, ...]:
    """Collect possible constraints on transition parameters.

    Args:
        labels: Dict of lists with labels for the model quantities like
            factors, periods, controls, stagemap and stages. See :ref:`labels`
        endogenous_factors_info: Information about endogenous factors in the model.

    Returns:
        List of constraint objects.

    """
    # Transition params (and therefore their simplex/probability folds) live on
    # `aug_periods[:-2]` when endogenous factors split the calendar into augmented
    # periods, else `aug_periods[:-1]`. Mirror `get_transition_index_tuples` exactly
    # so no constraint targets a transition row absent from the params index.
    # Where a factor is carried forward, all its parameters are fixed.
    end = -2 if endogenous_factors_info.has_endogenous_factors else -1
    constraints: list[om.constraints.Constraint] = []
    for f, factor in enumerate(labels.latent_factors):
        tname = labels.transition_names[f]
        carried = _get_carry_forward_aug_periods(factor, endogenous_factors_info)
        for aug_period in labels.aug_periods[:end]:
            if aug_period in carried:
                continue
            funcname = f"constraints_{tname}"
            if func := getattr(t_f_module, funcname, False):
                constraints.append(
                    func(  # ty: ignore[not-callable]
                        factor=factor,
                        factors=labels.all_factors,
                        aug_period=aug_period,
                    )
                )
    return tuple(constraints)


def _get_anchoring_constraints(  # noqa: C901
    update_info: pd.DataFrame,
    controls: tuple[str, ...],
    anchoring_info: Anchoring,
    periods: tuple[int, ...],
) -> tuple[om.constraints.Constraint, ...]:
    """Constraints on anchoring parameters.

    Args:
        update_info: DataFrame with one row per Kalman update needed
            in the likelihood function. See :ref:`update_info`.
        controls: List of control variables
        anchoring_info: Information about anchoring. See :ref:`anchoring`
        periods: Period of the model

    Returns:
        List of constraint objects.

    """
    anchoring_updates = update_info[update_info["purpose"] == "anchoring"].index

    constraints: list[om.constraints.Constraint] = []
    if not anchoring_info.free_constant:
        locs = []
        for period, meas in anchoring_updates:
            locs.append(("controls", period, meas, "constant"))
        if locs:
            loc = tuple(locs)
            constraints.append(
                FixedConstraintWithValue(loc=loc, value=0.0),
            )

    if not anchoring_info.free_controls:
        ind_tups = []
        for period, meas in anchoring_updates:
            for cont in [c for c in controls if c != "constant"]:
                ind_tups.append(("controls", period, meas, cont))
        if ind_tups:
            loc = tuple(ind_tups)
            constraints.append(
                FixedConstraintWithValue(loc=loc, value=0.0),
            )

    if not anchoring_info.free_loadings:
        ind_tups = []
        for period in periods:
            for factor in anchoring_info.factors:
                outcome = anchoring_info.outcomes[factor]
                meas = f"{outcome}_{factor}"
                ind_tups.append(("loadings", period, meas, factor))

        if ind_tups:
            loc = tuple(ind_tups)
            constraints.append(
                FixedConstraintWithValue(loc=loc, value=1.0),
            )

    return tuple(constraints)


def _get_instrument_exclusion_constraints(
    labels: Labels,
    control_function: ControlFunctionInfo,
    endogenous_factors_info: EndogenousFactorsInfo,
) -> tuple[FixedConstraintWithValue, ...]:
    """Pin the instruments' coefficients in the production of all states to 0.

    A built-in transition enumerates a free coefficient for every observed factor
    (incl. the excluded instruments), which would leak the instrument into
    production. Pin those coefficients to 0 on the production (ENDOGENOUS) aug
    periods; on the carry-forward aug periods they are already 0 via the identity
    constraints. Custom transitions are validated separately.
    """
    constraints: list[FixedConstraintWithValue] = []
    production_aug_periods = [
        k
        for k, v in (
            endogenous_factors_info.aug_periods_to_aug_period_meas_types.items()
        )
        if v == MeasurementType.ENDOGENOUS_FACTORS
    ][:-1]
    instruments = set(control_function.instruments)
    for factor, tname in zip(
        labels.latent_factors, labels.transition_names, strict=True
    ):
        if endogenous_factors_info.factor_info[factor].is_endogenous:
            continue
        if not isinstance(tname, str) or tname == "constant":
            continue
        params_enumerator = getattr(t_f_module, f"params_{tname}", None)
        if params_enumerator is None:
            # Custom transition (no built-in `params_<name>` enumerator). The
            # built-in safe-by-construction pinning does not apply; instrument
            # leakage through custom production is validated separately by
            # `check_model`, which raises on it.
            continue
        # Compare enumerations instead of parsing names, whose syntax differs by
        # transition function.
        production_names = params_enumerator(
            tuple(f for f in labels.all_factors if f not in instruments)
        )
        leak_names = [
            name
            for name in params_enumerator(labels.all_factors)
            if name not in production_names
        ]
        constraints.extend(
            FixedConstraintWithValue(
                loc=("transition", aug_period, factor, name2),
                value=0.0,
            )
            for aug_period in production_aug_periods
            for name2 in leak_names
        )
    return tuple(constraints)


def _get_constraints_for_augmented_periods(
    labels: Labels,
    endogenous_factors_info: EndogenousFactorsInfo,
    bounds_distance: float,
) -> tuple[om.constraints.Constraint, ...]:
    """Constraints for augmented periods.

    - Carry forward states from uneven periods to even periods
    - Carry forward endogenous factors even periods to uneven periods
    - Set shock_sds to 0 when carrying anything forward

    Both depend on the transition function.

    Args:
        labels: Dict of lists with labels for the model quantities like
            factors, periods, controls, stagemap and stages. See :ref:`labels`
        endogenous_factors_info: Information about endogenous factors and their
            relationship to augmented periods.
        bounds_distance: Value to pin shock standard deviations to in
            carry-forward augmented periods.

    Returns:
        List of constraint objects.

    """
    constraints: list[om.constraints.Constraint] = []
    for f, factor in enumerate(labels.latent_factors):
        tname = labels.transition_names[f]
        if tname == "constant":
            continue
        aug_periods_to_constrain = _get_carry_forward_aug_periods(
            factor, endogenous_factors_info
        )
        # The last entry of `aug_periods_to_constrain` is the aug-period
        # half of the last calendar period for this factor's meas-type.
        # `get_transition_index_tuples` stops at `aug_periods[:-2]` when
        # endogenous factors are present (or `[:-1]` otherwise), so the
        # params index has no transition entries at that final aug-period
        # for any factor. Emitting identity constraints there would target
        # locs that don't exist and trip the optimagic selector. The
        # shock-sds loop below already uses `[:-1]` for the same reason
        # — keep them symmetric.
        for aug_period in aug_periods_to_constrain[:-1]:
            if func := getattr(t_f_module, f"identity_constraints_{tname}", False):
                constraints += func(  # ty: ignore[not-callable]
                    factor=factor,
                    aug_period=aug_period,
                    all_factors=labels.all_factors,
                )
        for aug_period in aug_periods_to_constrain[:-1]:
            loc = ("shock_sds", aug_period, factor, "-")
            constraints.append(
                FixedConstraintWithValue(
                    loc=loc,
                    value=bounds_distance,
                )
            )

    control_function = endogenous_factors_info.control_function
    if control_function is not None:
        # The control-function loading (kappa) only acts where a target factor's
        # production transition runs. On the target's carry-forward aug periods the
        # base transition is pinned to identity, so kappa must be pinned to 0 there
        # too (otherwise kappa * cf corrupts the carried-forward state). Targets are
        # state factors, so their carry-forward periods are the STATES aug periods,
        # truncated by [:-1] for the same index-range reason as the loops above.
        aug_period_meas_types = (
            endogenous_factors_info.aug_periods_to_aug_period_meas_types
        )
        carry_forward_aug_periods = [
            k for k, v in aug_period_meas_types.items() if v == MeasurementType.STATES
        ][:-1]
        for target in control_function.targets:
            for aug_period in carry_forward_aug_periods:
                for term in control_function.kappa_terms[target]:
                    constraints.append(
                        FixedConstraintWithValue(
                            loc=("kappa", aug_period, target, term),
                            value=0.0,
                        )
                    )

        # With kappa at 0, the first-stage coefficients have no effect there.
        constraints.extend(
            FixedConstraintWithValue(loc=loc, value=0.0)
            for loc in get_investment_eq_index_tuples(
                aug_periods=labels.aug_periods, control_function=control_function
            )
            if loc[1] in carry_forward_aug_periods
        )
        constraints.extend(
            _get_instrument_exclusion_constraints(
                labels=labels,
                control_function=control_function,
                endogenous_factors_info=endogenous_factors_info,
            )
        )

    return tuple(constraints)


def enforce_fixed_constraints(
    params_template: pd.DataFrame,
    constraints: tuple[om.constraints.Constraint, ...],
) -> pd.DataFrame:
    """Enforce fixed constraints on params_template.

    For fixed constraints, we also set the lower and upper bounds to the fixed value.
    This means that any robust bounds will be overridden for fixed parameters.

    Args:
        params_template: see :ref:`params_df`.
        constraints: list of optimagic constraint objects.

    Returns:
        pd.DataFrame: modified copy of params_template
    """
    params = params_template.copy()
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="indexing past lexsort depth may impact performance.",
        )
        for constraint in constraints:
            if isinstance(constraint, FixedConstraintWithValue):
                # `__post_init__` refuses None, which is only the default because the
                # base class has fields with defaults.
                value = float(constraint.value)  # ty: ignore[invalid-argument-type]
                params.loc[as_row_keys(constraint.loc), "value"] = value

    # Setting via loc may expand the index, so reduce to the original index
    return params.loc[params_template.index].astype(float)
