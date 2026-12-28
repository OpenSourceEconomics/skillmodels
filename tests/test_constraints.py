"""Tests for constraints."""

import functools
from typing import Any

import numpy as np
import optimagic as om
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import skillmodels.common.transition_functions as t_f_module
from skillmodels.af.estimate import _extract_equality_groups
from skillmodels.amn.start_values import pool_equality_groups
from skillmodels.chs.maximization_inputs import get_maximization_inputs
from skillmodels.chs.options import CHSEstimationOptions
from skillmodels.common.constraints import (
    FixedConstraintWithValue,
    _get_anchoring_constraints,
    _get_constant_factors_constraints,
    _get_constraints_for_augmented_periods,
    _get_initial_states_constraints,
    _get_mixture_weights_constraints,
    _get_normalization_constraints,
    _get_stage_constraints,
    _get_transition_constraints,
    add_bounds,
    filter_within_step_constraints,
    get_constraints,
    get_probit_scale_constraints,
    project_start_to_linear_equalities,
    reconcile_start_to_equality,
)
from skillmodels.common.measurement_models import (
    ProbitMeasurement,
    TobitMeasurement,
)
from skillmodels.common.model_spec import (
    AnchoringSpec,
    CorrectionSpec,
    FactorSpec,
    ModelSpec,
)
from skillmodels.common.process_model import process_model
from skillmodels.common.selector import select_by_loc
from skillmodels.common.types import (
    Anchoring,
    EndogenousFactorsInfo,
    Labels,
    MeasurementType,
    Normalizations,
)
from skillmodels.test_data.simplest_augmented_model import SIMPLEST_AUGMENTED_MODEL


def test_reconcile_start_to_equality_pools_pairwise_groups():
    """Pairwise-equality groups (e.g. time-invariant controls) are pooled too.

    hc ties a measurement's control / loading / sd across periods via
    `om.PairwiseEqualityConstraint`. A per-period seed (AMN/Spearman) fills each
    member independently and breaks it, so the reconciler must average each
    element-wise group, not only plain `om.EqualityConstraint`s. Regression for
    the `InvalidParamsError` that AMN-seeded time-invariant controls triggered.
    """
    names = ["category", "period", "name1", "name2"]
    index = pd.MultiIndex.from_tuples(
        [("controls", p, "m1", "constant") for p in (0, 1, 2)], names=names
    )
    params = pd.DataFrame({"value": [1.0, 2.0, 3.0]}, index=index)
    locs = [
        pd.MultiIndex.from_tuples([("controls", p, "m1", "constant")], names=names)
        for p in (0, 1, 2)
    ]
    constraint = om.PairwiseEqualityConstraint(
        selectors=[functools.partial(select_by_loc, loc=loc) for loc in locs]
    )

    out = reconcile_start_to_equality(params, (constraint,))

    np.testing.assert_allclose(out["value"].to_numpy(), [2.0, 2.0, 2.0])


@pytest.mark.parametrize("container", [tuple, list, pd.MultiIndex.from_tuples])
def test_equality_constraint_applies_for_every_container_of_names(container) -> None:
    keys = [("loadings", 0, f"y{i}", "fac1") for i in range(3)]
    index = pd.MultiIndex.from_tuples(
        keys, names=["category", "aug_period", "name1", "name2"]
    )
    params = pd.DataFrame({"value": [1.0, 2.0, 3.0]}, index=index)
    constraint = om.EqualityConstraint(
        selector=functools.partial(select_by_loc, loc=container(keys))
    )

    assert filter_within_step_constraints((constraint,), index) == (constraint,)
    assert [len(group) for group in _extract_equality_groups((constraint,))] == [3]
    for pool in (reconcile_start_to_equality, pool_equality_groups):
        np.testing.assert_allclose(pool(params, (constraint,))["value"], 2.0)
    result = om.minimize(
        fun=lambda x: ((x["value"] - params["value"]) ** 2).sum(),
        params=params * 0,
        algorithm="scipy_lbfgsb",
        constraints=constraint,
    )
    np.testing.assert_allclose(result.params["value"], 2.0, atol=1e-4)


@pytest.mark.parametrize("n_periods", [2, 3, 4, 5])
def test_fixed_anchoring_parameters_are_selected_for_any_number_of_periods(
    n_periods,
) -> None:
    """The constraints list the parameters of all periods in a tuple of tuples."""
    model = ModelSpec(
        factors={
            "f": FactorSpec(
                measurements=(("y",),) * n_periods, transition_function="linear"
            )
        },
        anchoring=AnchoringSpec(outcomes={"f": "z"}),
    )
    rng = np.random.default_rng(0)
    index = pd.MultiIndex.from_product(
        [range(9), range(n_periods)], names=["id", "period"]
    )
    data = pd.DataFrame(rng.normal(size=(len(index), 2)), index, ["y", "z"])
    inputs = get_maximization_inputs(
        model, data, chs_options=CHSEstimationOptions(start_params_strategy="none")
    )
    params = inputs["params_template"]
    loadings = params.query("category == 'loadings' and name1 == 'z_f'")["value"]
    assert loadings.tolist() == [1.0] * n_periods
    for constraint in inputs["constraints"]:
        if isinstance(constraint, FixedConstraintWithValue):
            assert (constraint.selector(params) == constraint.value).all()


def test_reconcile_start_to_equality_propagates_fixed_member_value():
    """A fixed member's value propagates to its equality group, not the mean.

    When a pairwise-equality group contains a `FixedConstraintWithValue` member,
    the shared start value must be that fixed value, so that enforcing the fix and
    then reconciling do not fight each other; averaging would move the fixed
    coordinate off its target.
    """
    names = ["category", "period", "name1", "name2"]
    index = pd.MultiIndex.from_tuples(
        [("loadings", p, "m1", "fac1") for p in (0, 1, 2)], names=names
    )
    params = pd.DataFrame({"value": [1.0, 2.0, 9.0]}, index=index)
    locs = [
        pd.MultiIndex.from_tuples([("loadings", p, "m1", "fac1")], names=names)
        for p in (0, 1, 2)
    ]
    pairwise = om.PairwiseEqualityConstraint(
        selectors=[functools.partial(select_by_loc, loc=loc) for loc in locs]
    )
    fixed = FixedConstraintWithValue(loc=("loadings", 2, "m1", "fac1"), value=9.0)

    out = reconcile_start_to_equality(params, (pairwise, fixed))

    np.testing.assert_allclose(out["value"].to_numpy(), [9.0, 9.0, 9.0])


def test_reconcile_start_to_equality_raises_on_conflicting_fixed_members():
    """Two fixed members in one equality group with different values is infeasible."""
    names = ["category", "period", "name1", "name2"]
    index = pd.MultiIndex.from_tuples(
        [("loadings", p, "m1", "fac1") for p in (0, 1)], names=names
    )
    params = pd.DataFrame({"value": [1.0, 2.0]}, index=index)
    locs = [
        pd.MultiIndex.from_tuples([("loadings", p, "m1", "fac1")], names=names)
        for p in (0, 1)
    ]
    pairwise = om.PairwiseEqualityConstraint(
        selectors=[functools.partial(select_by_loc, loc=loc) for loc in locs]
    )
    fixed = [
        FixedConstraintWithValue(loc=("loadings", 0, "m1", "fac1"), value=3.0),
        FixedConstraintWithValue(loc=("loadings", 1, "m1", "fac1"), value=4.0),
    ]

    with pytest.raises(ValueError, match="Conflicting"):
        reconcile_start_to_equality(params, (pairwise, *fixed))


def _corr_model_processed(
    transition_function: str | None = None, targets: tuple[str, ...] = ()
):
    """Process a correction model: an endogenous investment + an instrument."""
    from dataclasses import replace  # noqa: PLC0415

    from skillmodels.common.model_spec import CorrectionSpec  # noqa: PLC0415
    from skillmodels.test_data.model2 import MODEL2  # noqa: PLC0415

    fac3 = MODEL2.factors["fac3"]
    corr = CorrectionSpec(instruments=("inv_z",), targets=targets)
    new_factors = dict(MODEL2.factors) | {
        "fac3": replace(fac3, is_endogenous=True, correction=corr)
    }
    model = MODEL2._replace(factors=new_factors)._replace(stagemap=None)
    model = model._replace(observed_factors=("inv_z",))
    if transition_function is not None:
        model = model.with_transition_functions(
            frozendict(dict.fromkeys(MODEL2.factors, transition_function))
        )
    return process_model(model)


def test_get_constraints_pins_kappa_to_zero_on_carry_forward_periods() -> None:
    processed = _corr_model_processed()
    constraints = get_constraints(
        update_info=processed.update_info,
        labels=processed.labels,
        dimensions=processed.dimensions,
        anchoring_info=processed.anchoring,
        normalizations=processed.normalizations,
        endogenous_factors_info=processed.endogenous_factors_info,
        bounds_distance=1e-8,
    )
    kappa_fixed = [
        c
        for c in constraints
        if isinstance(c, FixedConstraintWithValue)
        and isinstance(c.loc, tuple)
        and c.loc[0] == "kappa"
    ]
    assert kappa_fixed, "kappa must be pinned to 0 on carry-forward periods"
    # All such constraints pin kappa to exactly 0.
    assert all(c.value == 0.0 for c in kappa_fixed)
    # They fall only on the state factors' carry-forward (STATES) aug periods,
    # never on the production (ENDOGENOUS) aug periods where kappa is free.
    meas_types = processed.endogenous_factors_info.aug_periods_to_aug_period_meas_types
    for c in kappa_fixed:
        assert isinstance(c.loc, tuple)
        _category, aug_period, target, _term = c.loc
        assert target in ("fac1", "fac2")
        assert meas_types[aug_period] == MeasurementType.STATES


def test_constant_factor_shock_constraints_only_target_existing_rows() -> None:
    # A constant-transition state factor combined with an endogenous factor must
    # not emit shock-fix constraints at aug periods where the factor does not
    # transition. With endogenous factors the transition index stops at
    # aug_periods[:-2], so a naive aug_periods[:-1] loop emits one orphan
    # ("shock_sds", last_aug, factor, "-") loc that trips the optimagic selector.
    from dataclasses import replace  # noqa: PLC0415

    from skillmodels.common.model_spec import CorrectionSpec  # noqa: PLC0415
    from skillmodels.common.params_index import get_params_index  # noqa: PLC0415
    from skillmodels.test_data.model2 import MODEL2  # noqa: PLC0415

    fac1 = MODEL2.factors["fac1"]
    fac3 = MODEL2.factors["fac3"]
    new_factors = dict(MODEL2.factors) | {
        "fac1": replace(fac1, transition_function="constant"),
        "fac3": replace(
            fac3, is_endogenous=True, correction=CorrectionSpec(instruments=("inv_z",))
        ),
    }
    model = (
        MODEL2._replace(factors=new_factors)
        ._replace(stagemap=None)
        ._replace(observed_factors=("inv_z",))
    )
    processed = process_model(model)
    index = get_params_index(
        update_info=processed.update_info,
        labels=processed.labels,
        dimensions=processed.dimensions,
        transition_info=processed.transition_info,
        endogenous_factors_info=processed.endogenous_factors_info,
    )
    constraints = get_constraints(
        update_info=processed.update_info,
        labels=processed.labels,
        dimensions=processed.dimensions,
        anchoring_info=processed.anchoring,
        normalizations=processed.normalizations,
        endogenous_factors_info=processed.endogenous_factors_info,
        bounds_distance=1e-8,
    )
    shock_fixes = [
        c
        for c in constraints
        if isinstance(c, FixedConstraintWithValue)
        and isinstance(c.loc, tuple)
        and c.loc[0] == "shock_sds"
    ]
    assert shock_fixes, "the constant factor must have its shocks pinned to 0"
    locs = set(index)
    for c in shock_fixes:
        assert c.loc in locs, f"orphan shock constraint {c.loc} not in params index"


def test_transition_simplex_constraints_only_target_existing_rows() -> None:
    # A log_ces (CES) production factor combined with an endogenous factor must not
    # emit a simplex (probability) constraint at the terminal augmented period where
    # the factor does not transition. With endogenous factors the transition index
    # stops at aug_periods[:-2], so a naive aug_periods[:-1] loop in
    # _get_transition_constraints emits an orphan ProbabilityConstraint whose loc is
    # absent from the params index, tripping the optimagic selector at maximize time.
    from dataclasses import replace  # noqa: PLC0415

    from skillmodels.common.model_spec import CorrectionSpec  # noqa: PLC0415
    from skillmodels.common.params_index import get_params_index  # noqa: PLC0415
    from skillmodels.test_data.model2 import MODEL2  # noqa: PLC0415

    fac3 = MODEL2.factors["fac3"]
    new_factors = dict(MODEL2.factors) | {
        "fac3": replace(
            fac3, is_endogenous=True, correction=CorrectionSpec(instruments=("inv_z",))
        ),
    }
    model = (
        MODEL2._replace(factors=new_factors)
        ._replace(stagemap=None)
        ._replace(observed_factors=("inv_z",))
    )
    processed = process_model(model)
    index = get_params_index(
        update_info=processed.update_info,
        labels=processed.labels,
        dimensions=processed.dimensions,
        transition_info=processed.transition_info,
        endogenous_factors_info=processed.endogenous_factors_info,
    )
    constraints = get_constraints(
        update_info=processed.update_info,
        labels=processed.labels,
        dimensions=processed.dimensions,
        anchoring_info=processed.anchoring,
        normalizations=processed.normalizations,
        endogenous_factors_info=processed.endogenous_factors_info,
        bounds_distance=1e-8,
    )
    simplex_locs = []
    for c in constraints:
        if not isinstance(c, om.ProbabilityConstraint):
            continue
        selector = c.selector
        if not isinstance(selector, functools.partial):
            continue
        simplex_locs += [
            tup
            for tup in selector.keywords["loc"]
            if isinstance(tup, tuple) and tup[0] == "transition"
        ]
    assert simplex_locs, "the log_ces factor must have its gammas on a simplex"
    for loc in simplex_locs:
        assert loc in index, (
            f"orphan transition simplex constraint {loc} not in params index"
        )


_LAWS_WITH_PARAMS = sorted(
    name.removeprefix("params_")
    for name in vars(t_f_module)
    if name.startswith("params_") and name != "params_constant"
)


@pytest.mark.parametrize("law", _LAWS_WITH_PARAMS)
def test_no_production_parameter_of_an_instrument_is_free(law) -> None:
    processed = _corr_model_processed(law, targets=("fac1",))
    labels = processed.labels
    constraints = get_constraints(
        update_info=processed.update_info,
        labels=labels,
        dimensions=processed.dimensions,
        anchoring_info=processed.anchoring,
        normalizations=processed.normalizations,
        endogenous_factors_info=processed.endogenous_factors_info,
        bounds_distance=1e-8,
    )
    pinned = {c.loc for c in constraints if isinstance(c, FixedConstraintWithValue)}
    names = getattr(t_f_module, f"params_{law}")(labels.all_factors)

    free = [
        (period, factor, name)
        for period in labels.aug_periods[:-2]
        for factor in ("fac1", "fac2")
        for name in names
        if "inv_z" in name and ("transition", period, factor, name) not in pinned
    ]

    assert not free


@pytest.mark.parametrize("law", _LAWS_WITH_PARAMS)
def test_likelihood_of_endogenous_model_moves_with_each_free_parameter(law) -> None:
    """Neither the instrument nor a parameter without effect may stay free.

    With a zero first-stage coefficient and zero kappa, the instrument has no effect.
    """
    model = ModelSpec(
        factors={
            "skill": FactorSpec(
                measurements=(("x", "x2"),) * 2,
                normalizations=Normalizations(
                    loadings=({"x": 1},) * 2, intercepts=({"x": 0},) * 2
                ),
                transition_function=law,
            ),
            "inv": FactorSpec(
                measurements=(("i", "i2"), ()),
                normalizations=Normalizations(
                    loadings=({"i": 1}, {}), intercepts=({"i": 0}, {})
                ),
                transition_function="linear",
                is_endogenous=True,
                correction=CorrectionSpec(instruments=("z",)),
            ),
        },
        observed_factors=("z",),
    )
    options = CHSEstimationOptions(start_params_strategy="none")
    rng = np.random.default_rng(0)
    index = pd.MultiIndex.from_product([range(30), range(2)], names=["id", "period"])
    data = pd.DataFrame(
        rng.normal(size=(60, 5)), index=index, columns=["x", "x2", "i", "i2", "z"]
    )
    inputs, other = (
        get_maximization_inputs(model, df, chs_options=options)
        for df in (data, data.assign(z=rng.normal(size=60)))
    )
    params = inputs["params_template"]
    fixed = {
        loc
        for c in inputs["constraints"]
        if isinstance(c, FixedConstraintWithValue)
        for loc in ([c.loc] if isinstance(c.loc[0], str) else c.loc)
    }
    free = np.array([loc not in fixed and loc[0] not in fixed for loc in params.index])
    params.loc[free, "value"] = np.linspace(0.3, 0.6, free.sum())
    gradient = inputs["loglike_and_gradient"](params)[1]
    assert np.isfinite(gradient).all()
    assert params.index[free & (gradient == 0)].empty

    params.loc[
        [
            loc
            for loc in params.index
            if loc[0] == "kappa" or (loc[0] == "transition" and loc[2:] == ("inv", "z"))
        ],
        "value",
    ] = 0.0
    assert other["loglike"](params) == pytest.approx(inputs["loglike"](params), 1e-12)


def test_get_constraints_pins_instrument_out_of_production() -> None:
    # Built-in production transitions enumerate a free coefficient for every
    # observed factor, including the excluded instrument; that coefficient must be
    # pinned to 0 on the production (ENDOGENOUS) aug periods so the instrument
    # cannot leak into production.
    processed = _corr_model_processed()
    constraints = get_constraints(
        update_info=processed.update_info,
        labels=processed.labels,
        dimensions=processed.dimensions,
        anchoring_info=processed.anchoring,
        normalizations=processed.normalizations,
        endogenous_factors_info=processed.endogenous_factors_info,
        bounds_distance=1e-8,
    )
    meas_types = processed.endogenous_factors_info.aug_periods_to_aug_period_meas_types
    inst_pins = [
        c
        for c in constraints
        if isinstance(c, FixedConstraintWithValue)
        and isinstance(c.loc, tuple)
        and c.loc[0] == "transition"
        and "inv_z" in c.loc[3]
        and meas_types[c.loc[1]] == MeasurementType.ENDOGENOUS_FACTORS
    ]
    assert inst_pins, "instrument coeffs must be pinned to 0 on production periods"
    assert all(c.value == 0.0 for c in inst_pins)
    for c in inst_pins:
        assert isinstance(c.loc, tuple)
        _category, _aug_period, target, _name2 = c.loc
        assert target in ("fac1", "fac2")


def test_get_constraints_skips_custom_target_transition() -> None:
    # A custom (registered) production transition on a correction target has no
    # built-in `params_<name>` enumerator; the instrument-exclusion guard must
    # skip it (custom-production leakage is validated separately by
    # `check_model`) rather than raise AttributeError.
    from dataclasses import replace  # noqa: PLC0415

    from skillmodels.common.decorators import register_params  # noqa: PLC0415
    from skillmodels.common.model_spec import CorrectionSpec  # noqa: PLC0415
    from skillmodels.test_data.model2 import MODEL2  # noqa: PLC0415

    @register_params(params=("constant", "fac1", "fac2"))
    def custom_prod(fac1, fac2, params):
        return params["constant"] + params["fac1"] * fac1 + params["fac2"] * fac2

    corr = CorrectionSpec(instruments=("inv_z",))
    new_factors = dict(MODEL2.factors) | {
        "fac1": replace(MODEL2.factors["fac1"], transition_function=custom_prod),
        "fac3": replace(MODEL2.factors["fac3"], is_endogenous=True, correction=corr),
    }
    model = (
        MODEL2._replace(factors=new_factors)
        ._replace(stagemap=None)
        ._replace(observed_factors=("inv_z",))
    )
    processed = process_model(model)

    # Must not raise `AttributeError: ... has no attribute 'params_custom_prod'`.
    constraints = get_constraints(
        update_info=processed.update_info,
        labels=processed.labels,
        dimensions=processed.dimensions,
        anchoring_info=processed.anchoring,
        normalizations=processed.normalizations,
        endogenous_factors_info=processed.endogenous_factors_info,
        bounds_distance=1e-8,
    )
    assert constraints


def _to_dict(c: om.constraints.Constraint) -> dict[str, Any]:
    """Convert a constraint object to a comparable dict for testing."""
    if isinstance(c, FixedConstraintWithValue):
        return {"loc": c.loc, "type": "fixed", "value": c.value}
    if isinstance(c, om.PairwiseEqualityConstraint):
        locs = [s.keywords["loc"] for s in c.selectors]  # ty: ignore[missing-attribute]
        return {"loc": locs, "type": "pairwise_equality"}
    if isinstance(c, om.ProbabilityConstraint):
        return {"loc": c.selector.keywords["loc"], "type": "probability"}  # ty: ignore[missing-attribute]
    if isinstance(c, om.IncreasingConstraint):
        return {"loc": c.selector.keywords["loc"], "type": "increasing"}  # ty: ignore[missing-attribute]
    if isinstance(c, om.EqualityConstraint):
        return {"loc": c.selector.keywords["loc"], "type": "equality"}  # ty: ignore[missing-attribute]
    raise TypeError(type(c))


def test_add_bounds() -> None:
    ind_tups = [("shock_sds", i) for i in range(5)] + [
        ("meas_sds", 4),
        ("bla", "blubb"),
        ("meas_sds", "foo"),
        ("initial_cholcovs", "a-b-c"),
        ("initial_cholcovs", "cog-cog"),
    ]
    df = pd.DataFrame(
        index=pd.MultiIndex.from_tuples(ind_tups, names=["category", "name2"]),
    )
    expected = df.copy(deep=True)
    expected["lower_bound"] = [0.1] * 5 + [0.1, -np.inf, 0.1, -np.inf, 0.1]
    expected["upper_bound"] = np.inf

    calculated = add_bounds(df, 0.1)
    assert_frame_equal(calculated, expected)


def test_normalization_constraints() -> None:
    norm = {
        "fac1": Normalizations(
            loadings=({"m1": 2, "m2": 1.5}, {"m1": 3}),
            intercepts=({"m1": 0.5}, {}),
        ),
        "fac2": Normalizations(
            loadings=({"m3": 1}, {}),
            intercepts=({}, {}),
        ),
    }

    expected = [
        {
            "loc": ("loadings", 0, "m1", "fac1"),
            "type": "fixed",
            "value": 2,
        },
        {
            "loc": ("loadings", 0, "m2", "fac1"),
            "type": "fixed",
            "value": 1.5,
        },
        {
            "loc": ("controls", 0, "m1", "constant"),
            "type": "fixed",
            "value": 0.5,
        },
        {
            "loc": ("loadings", 1, "m1", "fac1"),
            "type": "fixed",
            "value": 3,
        },
        {
            "loc": ("loadings", 0, "m3", "fac2"),
            "type": "fixed",
            "value": 1,
        },
    ]

    calculated = _get_normalization_constraints(
        frozendict(norm), factors=("fac1", "fac2")
    )
    as_dicts = [_to_dict(c) for c in calculated]
    assert_list_equal_except_for_order(as_dicts, expected)


def test_mixture_weight_constraints_mixture() -> None:
    calculated = _get_mixture_weights_constraints(n_mixtures=2)
    as_dicts = [_to_dict(c) for c in calculated]
    expected = [{"loc": "mixture_weights", "type": "probability"}]
    assert_list_equal_except_for_order(as_dicts, expected)


def test_mixture_weight_constraints_normal() -> None:
    calculated = _get_mixture_weights_constraints(n_mixtures=1)
    as_dicts = [_to_dict(c) for c in calculated]
    expected = [{"loc": "mixture_weights", "type": "fixed", "value": 1.0}]
    assert_list_equal_except_for_order(as_dicts, expected)


def test_stage_constraints() -> None:
    stages = (0,)
    stagemap = (0, 0, 0)

    expected = [
        {
            "loc": [("transition", 0), ("transition", 1), ("transition", 2)],
            "type": "pairwise_equality",
        },
        {
            "loc": [("shock_sds", 0), ("shock_sds", 1), ("shock_sds", 2)],
            "type": "pairwise_equality",
        },
    ]

    calculated = _get_stage_constraints(stagemap=stagemap, stages=stages)
    as_dicts = [_to_dict(c) for c in calculated]
    assert_list_equal_except_for_order(as_dicts, expected)


def test_stage_constraints_with_endogenous_factors() -> None:
    stages = (0, 1, 2, 3)
    stagemap = (0, 1, 0, 1, 2, 3)
    expected = [
        {
            "loc": [("transition", 0), ("transition", 2)],
            "type": "pairwise_equality",
        },
        {
            "loc": [("transition", 1), ("transition", 3)],
            "type": "pairwise_equality",
        },
        {
            "loc": [("shock_sds", 0), ("shock_sds", 2)],
            "type": "pairwise_equality",
        },
        {
            "loc": [("shock_sds", 1), ("shock_sds", 3)],
            "type": "pairwise_equality",
        },
    ]

    calculated = _get_stage_constraints(stagemap=stagemap, stages=stages)
    as_dicts = [_to_dict(c) for c in calculated]
    assert_list_equal_except_for_order(as_dicts, expected)


def test_constant_factor_constraints() -> None:
    labels = Labels(
        latent_factors=("fac1", "fac2"),
        observed_factors=(),
        controls=("constant",),
        periods=(0, 1, 2),
        stagemap=(0, 0, 0),
        stages=(0,),
        aug_periods=(0, 1, 2),
        aug_periods_to_periods=frozendict({0: 0, 1: 1, 2: 2}),
        aug_stagemap=(0, 0, 0),
        aug_stages=(0,),
        aug_stages_to_stages=frozendict({0: 0}),
        transition_names=("bla", "constant"),
    )

    expected = [
        {"loc": ("shock_sds", 0, "fac2", "-"), "type": "fixed", "value": 0.0},
        {"loc": ("shock_sds", 1, "fac2", "-"), "type": "fixed", "value": 0.0},
    ]

    no_endog = EndogenousFactorsInfo(
        has_endogenous_factors=False,
        aug_periods_to_aug_period_meas_types=frozendict({}),
        aug_periods_from_period=lambda p: (p,),
        factor_info=frozendict({}),
    )
    calculated = _get_constant_factors_constraints(labels, no_endog)
    as_dicts = [_to_dict(c) for c in calculated]
    assert_list_equal_except_for_order(as_dicts, expected)


def test_initial_mean_constraints() -> None:
    nmixtures = 3
    factors = ("fac1", "fac2", "fac3")
    ind_tups = [
        ("initial_states", 0, "mixture_0", "fac1"),
        ("initial_states", 0, "mixture_1", "fac1"),
        ("initial_states", 0, "mixture_2", "fac1"),
    ]

    expected = [{"loc": ind_tups, "type": "increasing"}]

    calculated = _get_initial_states_constraints(nmixtures, factors)
    as_dicts = [_to_dict(c) for c in calculated]
    assert_list_equal_except_for_order(as_dicts, expected)


def test_trans_coeff_constraints() -> None:
    labels = Labels(
        latent_factors=("fac1", "fac2", "fac3"),
        observed_factors=(),
        controls=("constant",),
        periods=(0, 1, 2),
        stagemap=(0, 0, 0),
        stages=(0,),
        aug_periods=(0, 1, 2),
        aug_periods_to_periods=frozendict({0: 0, 1: 1, 2: 2}),
        aug_stagemap=(0, 0, 0),
        aug_stages=(0,),
        aug_stages_to_stages=frozendict({0: 0}),
        transition_names=("log_ces", "bla", "blubb"),
    )

    expected = [
        {
            "loc": [
                ("transition", 0, "fac1", "fac1"),
                ("transition", 0, "fac1", "fac2"),
                ("transition", 0, "fac1", "fac3"),
            ],
            "type": "probability",
        },
        {
            "loc": [
                ("transition", 1, "fac1", "fac1"),
                ("transition", 1, "fac1", "fac2"),
                ("transition", 1, "fac1", "fac3"),
            ],
            "type": "probability",
        },
    ]
    no_endogenous = EndogenousFactorsInfo(
        has_endogenous_factors=False,
        aug_periods_to_aug_period_meas_types=frozendict({}),
        aug_periods_from_period=lambda period: (period,),
        factor_info=frozendict({}),
    )
    calculated = _get_transition_constraints(labels, no_endogenous)
    as_dicts = [_to_dict(c) for c in calculated]
    assert_list_equal_except_for_order(as_dicts, expected)


@pytest.fixture
def anch_uinfo():
    ind_tups = [
        (0, "outcome_f1"),
        (0, "outcome_f2"),
        (0, "m1"),
        (1, "outcome_f1"),
        (1, "outcome_f2"),
        (1, "m1"),
    ]
    uinfo = pd.DataFrame(index=pd.MultiIndex.from_tuples(ind_tups))
    uinfo["purpose"] = ["anchoring", "anchoring", "measurement"] * 2
    return uinfo


@pytest.fixture
def base_anchoring_info():
    return Anchoring(
        anchoring=True,
        factors=("f1", "f2"),
        outcomes=frozendict({"f1": "outcome", "f2": "outcome"}),
        free_controls=True,
        free_constant=True,
        free_loadings=True,
        ignore_constant_when_anchoring=False,
    )


def test_anchoring_constraints_no_constraint_needed(
    anch_uinfo, base_anchoring_info
) -> None:
    calculated = _get_anchoring_constraints(anch_uinfo, (), base_anchoring_info, (0, 1))
    assert calculated == ()


def test_anchoring_constraints_for_constants(anch_uinfo) -> None:
    anchoring_info = Anchoring(
        anchoring=True,
        factors=("f1", "f2"),
        outcomes=frozendict({"f1": "outcome", "f2": "outcome"}),
        free_controls=True,
        free_constant=False,
        free_loadings=True,
        ignore_constant_when_anchoring=False,
    )
    calculated = _get_anchoring_constraints(anch_uinfo, (), anchoring_info, (0, 1))
    as_dicts = [_to_dict(c) for c in calculated]

    expected = [
        {
            "loc": (
                ("controls", 0, "outcome_f1", "constant"),
                ("controls", 0, "outcome_f2", "constant"),
                ("controls", 1, "outcome_f1", "constant"),
                ("controls", 1, "outcome_f2", "constant"),
            ),
            "type": "fixed",
            "value": 0,
        },
    ]

    assert as_dicts == expected


def test_anchoring_constraints_for_controls(anch_uinfo) -> None:
    anchoring_info = Anchoring(
        anchoring=True,
        factors=("f1", "f2"),
        outcomes=frozendict({"f1": "outcome", "f2": "outcome"}),
        free_controls=False,
        free_constant=True,
        free_loadings=True,
        ignore_constant_when_anchoring=False,
    )
    calculated = _get_anchoring_constraints(
        anch_uinfo,
        ("c1", "c2"),
        anchoring_info,
        (0, 1),
    )
    as_dicts = [_to_dict(c) for c in calculated]

    expected = [
        {
            "loc": (
                ("controls", 0, "outcome_f1", "c1"),
                ("controls", 0, "outcome_f1", "c2"),
                ("controls", 0, "outcome_f2", "c1"),
                ("controls", 0, "outcome_f2", "c2"),
                ("controls", 1, "outcome_f1", "c1"),
                ("controls", 1, "outcome_f1", "c2"),
                ("controls", 1, "outcome_f2", "c1"),
                ("controls", 1, "outcome_f2", "c2"),
            ),
            "type": "fixed",
            "value": 0,
        },
    ]

    assert as_dicts == expected


def test_anchoring_constraints_for_loadings(anch_uinfo) -> None:
    anchoring_info = Anchoring(
        anchoring=True,
        factors=("f1", "f2"),
        outcomes=frozendict({"f1": "outcome", "f2": "outcome"}),
        free_controls=True,
        free_constant=True,
        free_loadings=False,
        ignore_constant_when_anchoring=False,
    )
    calculated = _get_anchoring_constraints(anch_uinfo, (), anchoring_info, (0, 1))
    as_dicts = [_to_dict(c) for c in calculated]

    expected = [
        {
            "loc": (
                ("loadings", 0, "outcome_f1", "f1"),
                ("loadings", 0, "outcome_f2", "f2"),
                ("loadings", 1, "outcome_f1", "f1"),
                ("loadings", 1, "outcome_f2", "f2"),
            ),
            "type": "fixed",
            "value": 1,
        },
    ]

    assert as_dicts == expected


def assert_list_equal_except_for_order(list1, list2) -> None:
    for item in list1:
        assert item in list2, f"{item} is in list1 but not in list2"
    for item in list2:
        assert item in list1, f"{item} is in list2 but not in list1"


@pytest.fixture
def simplest_augmented_model():
    return process_model(SIMPLEST_AUGMENTED_MODEL)


def test_get_constraints_with_endogenous_factors(
    simplest_augmented_model,
) -> None:
    constraints = get_constraints(
        update_info=simplest_augmented_model.update_info,
        labels=simplest_augmented_model.labels,
        dimensions=simplest_augmented_model.dimensions,
        anchoring_info=simplest_augmented_model.anchoring,
        normalizations=simplest_augmented_model.normalizations,
        endogenous_factors_info=simplest_augmented_model.endogenous_factors_info,
        bounds_distance=1e-8,
    )
    # Should contain augmented-period constraints
    assert any(
        isinstance(c, FixedConstraintWithValue) and c.value == 1e-08
        for c in constraints
    )


def test_get_constraints_returns_om_objects(simplest_augmented_model) -> None:
    constraints = get_constraints(
        update_info=simplest_augmented_model.update_info,
        labels=simplest_augmented_model.labels,
        dimensions=simplest_augmented_model.dimensions,
        anchoring_info=simplest_augmented_model.anchoring,
        normalizations=simplest_augmented_model.normalizations,
        endogenous_factors_info=simplest_augmented_model.endogenous_factors_info,
        bounds_distance=1e-8,
    )
    assert len(constraints) > 0
    for c in constraints:
        assert isinstance(c, om.constraints.Constraint)


def test_get_constraints_for_augmented_periods(simplest_augmented_model) -> None:
    calculated = _get_constraints_for_augmented_periods(
        labels=simplest_augmented_model.labels,
        endogenous_factors_info=simplest_augmented_model.endogenous_factors_info,
        bounds_distance=1e-8,
    )
    as_dicts = [_to_dict(c) for c in calculated]
    # Only the non-final aug-period of each meas-type should produce
    # identity constraints: `get_transition_index_tuples` truncates
    # transitions at `aug_periods[:-2]` when endogenous factors are
    # present, so emitting fixed constraints at the last STATES- or
    # ENDO-typed aug-period would target locs that don't exist in the
    # params index. Aug 2 (last STATES-typed) and aug 3 (last
    # ENDO-typed) are therefore intentionally absent from the expected
    # list.
    expected = [
        {"loc": ("transition", 0, "fac1", "fac1"), "type": "fixed", "value": 1.0},
        {"loc": ("transition", 0, "fac1", "fac2"), "type": "fixed", "value": 0.0},
        {"loc": ("transition", 0, "fac1", "of"), "type": "fixed", "value": 0.0},
        {"loc": ("transition", 0, "fac1", "constant"), "type": "fixed", "value": 0.0},
        {"loc": ("shock_sds", 0, "fac1", "-"), "type": "fixed", "value": 0.00000001},
        {"loc": ("transition", 1, "fac2", "fac1"), "type": "fixed", "value": 0.0},
        {"loc": ("transition", 1, "fac2", "fac2"), "type": "fixed", "value": 1.0},
        {"loc": ("transition", 1, "fac2", "of"), "type": "fixed", "value": 0.0},
        {"loc": ("transition", 1, "fac2", "constant"), "type": "fixed", "value": 0.0},
        {"loc": ("shock_sds", 1, "fac2", "-"), "type": "fixed", "value": 0.00000001},
    ]
    assert_list_equal_except_for_order(as_dicts, expected)


def test_project_start_to_linear_equalities_fits_a_line() -> None:
    """Second-difference equalities make the start the least-squares line."""
    index = pd.MultiIndex.from_tuples(
        [("meas_sds", t, "alive", "-") for t in range(5)] + [("loadings", 0, "y", "f")],
        names=["category", "aug_period", "name1", "name2"],
    )
    values = np.array([0.2, 0.25, 0.2, 0.35, 0.5, 7.0])
    params = pd.DataFrame({"value": values}, index=index)
    sds = list(index[:5])
    constraints = [
        om.LinearConstraint(
            selector=functools.partial(select_by_loc, loc=sds[t : t + 3]),
            weights=np.array([1.0, -2.0, 1.0]),
            value=0.0,
        )
        for t in range(3)
    ]
    slope, intercept = np.polyfit(np.arange(5), values[:5], deg=1)
    expected = np.append(intercept + slope * np.arange(5), 7.0)
    projected = project_start_to_linear_equalities(params, tuple(constraints))
    np.testing.assert_allclose(projected["value"].to_numpy(), expected, atol=1e-12)


def test_probit_scale_constraints_fix_every_probit_meas_sd_to_one() -> None:
    model = ModelSpec(
        factors={
            "skills": FactorSpec(
                measurements=(("y1", "alive", "hours"),) * 2,
                normalizations=Normalizations(
                    loadings=({"y1": 1},) * 2, intercepts=({"y1": 0},) * 2
                ),
                transition_function="linear",
            ),
        },
        measurement_models={
            "alive": ProbitMeasurement(),
            "hours": TobitMeasurement(lower=0.0),
        },
    )
    update_info = process_model(model).update_info
    constraints = get_probit_scale_constraints(
        update_info=update_info, measurement_models=frozendict(model.measurement_models)
    )
    assert [(c.loc, c.value) for c in constraints] == [
        (("meas_sds", 0, "alive", "-"), 1.0),
        (("meas_sds", 1, "alive", "-"), 1.0),
    ]


def _sds_of_alive(values, *, lower: float = -np.inf) -> tuple[pd.DataFrame, list]:
    index = pd.MultiIndex.from_tuples(
        [("meas_sds", t, "alive", "-") for t in range(len(values))],
        names=["category", "aug_period", "name1", "name2"],
    )
    params = pd.DataFrame(
        {"value": values, "lower_bound": lower, "upper_bound": np.inf}, index=index
    )
    return params, list(index)


def _linear_constraint(selector, *, weights, value) -> om.LinearConstraint:
    return om.LinearConstraint(selector=selector, weights=weights, value=value)


def test_projection_of_start_values_keeps_fixed_parameters() -> None:
    params, locs = _sds_of_alive([0.9, 0.5])
    constraints = [
        FixedConstraintWithValue(loc=locs[0], value=0.9),
        _linear_constraint(lambda p: p["value"], weights=1.0, value=0.0),
    ]
    projected = project_start_to_linear_equalities(params, tuple(constraints))
    np.testing.assert_allclose(projected["value"], [0.9, -0.9])


@pytest.mark.parametrize("pairwise", [True, False])
def test_projection_of_start_values_keeps_equality_groups(pairwise) -> None:
    params, locs = _sds_of_alive([1.0, 1.0, 3.0])
    if pairwise:
        tie = om.PairwiseEqualityConstraint(
            selectors=[functools.partial(select_by_loc, loc=[loc]) for loc in locs[:2]]
        )
    else:
        tie = om.EqualityConstraint(functools.partial(select_by_loc, loc=locs[:2]))
    linear = _linear_constraint(
        lambda p: p["value"].iloc[1:], weights=np.array([1.0, -1.0]), value=0.0
    )
    projected = project_start_to_linear_equalities(params, (tie, linear))["value"]
    assert projected.iloc[0] == pytest.approx(projected.iloc[1])
    assert projected.iloc[1] == pytest.approx(projected.iloc[2])


@pytest.mark.parametrize(
    "selector",
    [
        lambda p: p,
        lambda p: p["value"],
        lambda p: p["value"].droplevel("name2"),
        lambda p: p["value"].to_numpy(),
    ],
)
def test_projection_of_start_values_accepts_the_selectors_of_optimagic(
    selector,
) -> None:
    params, _ = _sds_of_alive([1.0, 2.0])
    constraint = _linear_constraint(selector, weights=1.0, value=5.0)
    projected = project_start_to_linear_equalities(params, (constraint,))
    np.testing.assert_allclose(projected["value"], [2.0, 3.0])


def test_projection_of_start_values_accepts_a_single_parameter() -> None:
    params, locs = _sds_of_alive([1.0, 2.0])
    constraint = _linear_constraint(
        lambda p: p.loc[locs[1], "value"], weights=2.0, value=6.0
    )
    projected = project_start_to_linear_equalities(params, (constraint,))
    np.testing.assert_allclose(projected["value"], [1.0, 3.0])


def test_projection_of_start_values_refuses_to_leave_the_bounds() -> None:
    params, _ = _sds_of_alive([0.1, 2.1], lower=0.001)
    constraint = _linear_constraint(lambda p: p["value"], weights=1.0, value=1.0)
    with pytest.raises(ValueError, match="violate the bounds"):
        project_start_to_linear_equalities(params, (constraint,))


def test_projection_of_start_values_refuses_contradictions() -> None:
    params, locs = _sds_of_alive([1.0, 2.0])
    constraints = [
        *(FixedConstraintWithValue(loc=loc, value=1.0) for loc in locs),
        _linear_constraint(lambda p: p["value"], weights=1.0, value=1.0),
    ]
    with pytest.raises(ValueError, match="No start point"):
        project_start_to_linear_equalities(params, tuple(constraints))
