"""Admission rules of the configuration records and the public entry points."""

import copy
import math
import pickle
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from skillmodels import (
    AFEstimationOptions,
    CHSEstimationOptions,
    CorrectionSpec,
    FactorSpec,
    ModelSpec,
    OrderedProbitMeasurement,
    TobitMeasurement,
)
from skillmodels._beartype_conf import DIAGNOSTICS_CONF, entry_point
from skillmodels.amn.mixture_em import fit_mixture_em
from skillmodels.chs.maximization_inputs import _get_jnp_params_vec
from skillmodels.common.fixed_constraint import (
    FixedConstraintWithValue,
    fail_if_invalid_fixed_params,
)
from skillmodels.common.process_model import process_model
from skillmodels.common.simulate_data import _convert_policy_periods
from skillmodels.common.state_ranges import create_state_ranges
from skillmodels.common.types import Normalizations
from skillmodels.exceptions import (
    DiagnosticsCallError,
    ModelSpecInitializationError,
    OptionsInitializationError,
    SimulationCallError,
)
from skillmodels.test_data.model2 import MODEL2


def test_records_store_one_type_per_field() -> None:
    spec = ModelSpec(
        factors={
            "fac": FactorSpec(measurements=[["y1"], ["y1"]])  # ty: ignore[invalid-argument-type]
        },
        controls=["x"],  # ty: ignore[invalid-argument-type]
        stagemap=[0],  # ty: ignore[invalid-argument-type]
    )
    assert spec.factors["fac"].measurements == (("y1",), ("y1",))
    assert spec.controls == ("x",)
    assert spec.stagemap == (0,)
    assert isinstance(spec.factors, frozendict)
    norm = Normalizations(loadings=[{"y1": 1}], intercepts=[{"y1": 0}])  # ty: ignore
    assert type(norm.loadings[0]["y1"]) is float
    assert isinstance(norm.loadings[0], frozendict)
    assert type(TobitMeasurement(lower=0, upper=1).upper) is float
    options = CHSEstimationOptions(sigma_points_scale=2, optimizer_options={"a": [1]})
    assert type(options.sigma_points_scale) is float
    assert options.optimizer_options == frozendict({"a": (1,)})


@pytest.mark.parametrize(
    ("build", "error"),
    [
        (lambda: TobitMeasurement(lower=True), ModelSpecInitializationError),
        (lambda: TobitMeasurement(lower=np.float64(0)), ModelSpecInitializationError),
        (
            lambda: CorrectionSpec(instruments=("z",), kappa_degree=1.0),  # ty: ignore
            ModelSpecInitializationError,
        ),
        (
            lambda: CorrectionSpec(instruments=("z",), kappa_degree=np.int64(1)),  # ty: ignore
            ModelSpecInitializationError,
        ),
        (
            lambda: OrderedProbitMeasurement(n_categories=3.0),  # ty: ignore
            ModelSpecInitializationError,
        ),
        (
            lambda: OrderedProbitMeasurement(n_categories=np.int64(3)),  # ty: ignore
            ModelSpecInitializationError,
        ),
        (lambda: FactorSpec(measurements=((1,),)), ModelSpecInitializationError),  # ty: ignore
        (lambda: FactorSpec(measurements=(), unknown=1), ModelSpecInitializationError),  # ty: ignore
        (lambda: AFEstimationOptions(n_halton_points=True), OptionsInitializationError),
        (lambda: CHSEstimationOptions(split_dataset=2.0), OptionsInitializationError),  # ty: ignore
        (lambda: CHSEstimationOptions(split_dataset=0), OptionsInitializationError),
        (
            lambda: CHSEstimationOptions(bounds_distance=float("nan")),
            OptionsInitializationError,
        ),
        (
            lambda: CHSEstimationOptions(bounds_distance=10**400),
            OptionsInitializationError,
        ),
        (
            lambda: ModelSpec.from_dict(
                frozendict(
                    {
                        "factors": {"f": {"measurements": [["y"]]}},
                        "observed_factors": "xy",
                    }
                )
            ),
            ModelSpecInitializationError,
        ),
    ],
)
def test_records_refuse_wrongly_typed_fields(build, error) -> None:
    with pytest.raises(error):
        build()


def test_domain_checks_keep_raising_value_error() -> None:
    with pytest.raises(ValueError, match="strictly below"):
        TobitMeasurement(lower=1.0, upper=0.0)


def test_entry_point_converts_int_to_float_and_maps_violations() -> None:
    @entry_point(DIAGNOSTICS_CONF)
    def f(x: float, n: int, y: float | None = None) -> tuple[object, object, object]:
        return x, n, y

    assert [type(v) for v in f(1, 2, y=3)] == [float, int, float]
    with pytest.raises(DiagnosticsCallError):
        f("a", 2)  # ty: ignore[invalid-argument-type]


def test_entry_point_converts_numbers_in_containers_and_refuses_booleans() -> None:
    @entry_point(DIAGNOSTICS_CONF)
    def f(
        pair: tuple[float, float] = (0.0, 0.0),
        many: list[float] | None = None,
        n: int = 1,
        *,
        flag: bool = False,
    ) -> tuple[object, ...]:
        return *pair, *(many or []), n, flag

    values = f((90, 0), [1, 2.0], 3, flag=True)
    assert [type(v) for v in values] == [float, float, float, float, int, bool]
    for kwargs in ({"n": True}, {"pair": (True, 0.0)}, {"many": [False]}):
        with pytest.raises(DiagnosticsCallError, match="is a bool"):
            f(**kwargs)  # ty: ignore[invalid-argument-type]


def test_mutable_values_in_nested_containers_are_frozen() -> None:
    class ListSubclass(list):
        pass

    inner = [1]
    other = ListSubclass([1])
    options = CHSEstimationOptions(
        optimizer_options={
            "a": (inner,),
            "b": frozendict({"c": inner}),
            "d": other,
        }
    )
    inner.append(2)
    other.append(2)
    assert options.optimizer_options["d"] == (1,)
    assert options.optimizer_options["a"] == ((1,),)
    assert options.optimizer_options["b"]["c"] == (1,)


def test_model_spec_restores_a_pickle_of_an_older_release() -> None:
    path = Path(__file__).parent / "regression_vault" / "model_spec_0.1.2.pkl"
    restored = pickle.loads(path.read_bytes())  # noqa: S301
    expected = ModelSpec(
        factors={
            "f": FactorSpec(
                measurements=(("y",),),
                normalizations=Normalizations(
                    loadings=({"y": 1.0},), intercepts=({"y": 0.0},)
                ),
                transition_function="linear",
            )
        }
    )
    assert restored == expected
    assert process_model(restored).labels == process_model(expected).labels


@pytest.mark.parametrize("value", [2, np.float64(2.0), np.int64(2)])
def test_fixed_constraint_stores_a_float(value) -> None:
    constraint = FixedConstraintWithValue(loc=("a",), value=value)
    assert type(constraint.value) is float


def test_fixed_constraint_refuses_a_bool() -> None:
    with pytest.raises(TypeError, match="must be a number"):
        FixedConstraintWithValue(loc=("a",), value=True)


@pytest.mark.parametrize(
    "change",
    [
        {"effect_size": "1"},
        {"standard_deviation": True},
        {"standard_deviation": np.True_},
        {"extra": 1},
        {"factor": "unknown"},
        {"period": 8},
        {"period": None, "aug_period": -1},
        {"aug_period": 7},
    ],
)
def test_policies_refuse_wrong_fields(change) -> None:
    policy = frozendict(
        period=np.int64(7),
        factor="fac1",
        effect_size=np.float64(1),
        standard_deviation=0,
    )
    model = process_model(MODEL2)
    args = model.endogenous_factors_info, model.dimensions
    converted = _convert_policy_periods((policy,), *args)[0]
    assert type(converted["effect_size"]) is float
    assert converted["aug_period"] == 7
    with pytest.raises(SimulationCallError):
        _convert_policy_periods((policy | change,), *args)


@pytest.mark.parametrize(
    ("factor", "change"),
    [
        ("measurement_models", {"y": {"family": "tobit", "lowr": -1.0}}),
        ("measurement_models", {"y": {"kind": "probit"}}),
        ("measurement_models", {"y": {"family": "probit", "lower": 0.0}}),
        ("measurement_models", {"y": {"family": "ordered_probit"}}),
        ("factors", {"f": {"measurements": [["y"]], "is_endogenus": True}}),
        ("factors", {"f": {"is_endogenous": True}}),
        (
            "factors",
            {
                "f": {
                    "measurements": [["y"]],
                    "normalizations": {"loadings": [{"y": 1}], "intercept": [{}]},
                }
            },
        ),
    ],
)
def test_from_dict_refuses_unknown_and_missing_nested_keys(factor, change) -> None:
    valid = {"factors": {"f": {"measurements": [["y"]]}}}
    ModelSpec.from_dict(frozendict(valid))
    with pytest.raises(ModelSpecInitializationError):
        ModelSpec.from_dict(frozendict(valid | {factor: change}))


def test_from_dict_leaves_its_input_unchanged() -> None:
    d = {
        "factors": {
            "f": {
                "measurements": [["y"]],
                "normalizations": {"loadings": [{"y": 1}]},
                "is_endogenous": True,
                "correction": {"instruments": ["z"]},
            }
        },
        "observed_factors": ["x"],
        "measurement_models": {"y": {"family": "tobit", "lower": 1}},
    }
    before = copy.deepcopy(d)
    ModelSpec.from_dict(frozendict(d))
    assert d == before


def test_entry_point_names_the_parameter_of_a_number_out_of_range() -> None:
    @entry_point(DIAGNOSTICS_CONF)
    def f(x: float) -> float:
        return x

    with pytest.raises(DiagnosticsCallError, match="Parameter x"):
        f(10**400)


@pytest.mark.parametrize("dtype", [bool, str, object])
def test_likelihood_refuses_params_that_are_not_numbers(dtype) -> None:
    index = pd.MultiIndex.from_tuples([("a", 0, "b", "c")])
    params = pd.DataFrame({"value": [1]}, index=index)
    assert _get_jnp_params_vec(params, index).tolist() == [1.0]
    with pytest.raises(TypeError, match="must be numeric"):
        _get_jnp_params_vec(params.astype(dtype), index)


def test_several_names_are_not_given_as_str(model2) -> None:
    with pytest.raises(ModelSpecInitializationError):
        model2.with_controls("age")
    with pytest.raises(DiagnosticsCallError):
        create_state_ranges(pd.DataFrame({"period": [0], "fac1": [0.0]}), "fac1")


def test_entry_point_converts_numbers_in_a_sequence() -> None:
    @entry_point(DIAGNOSTICS_CONF)
    def func(values: Sequence[float] | float | None) -> str:
        return repr(values)

    assert func([0, 1]) == "[0.0, 1.0]"
    with pytest.raises(DiagnosticsCallError, match="bool"):
        func([True, 0.5])


@pytest.mark.parametrize("value", [math.nan, np.float64("nan"), (0.0, math.nan)])
def test_entry_point_refuses_nan(value) -> None:
    @entry_point(DIAGNOSTICS_CONF)
    def f(x: float | tuple[float, ...]) -> object:
        return x

    with pytest.raises(DiagnosticsCallError, match="NaN"):
        f(value)


@pytest.mark.parametrize("value", [True, "1", math.nan])
def test_fixed_params_must_be_numbers(value) -> None:
    fixed_params = pd.DataFrame({"value": [value]}, index=[("transition", 0, "f", "f")])
    with pytest.raises((TypeError, ValueError), match="fixed_params"):
        fail_if_invalid_fixed_params(fixed_params)


def test_fixed_constraint_refuses_nan() -> None:
    with pytest.raises(ValueError, match="NaN"):
        FixedConstraintWithValue(loc="a", value=math.nan)


@pytest.mark.parametrize(
    ("n_components", "max_iter", "n_init"), [(0, 5, 1), (1, -1, 1), (1, 5, 0)]
)
def test_mixture_fit_needs_positive_counts(n_components, max_iter, n_init) -> None:
    with pytest.raises(ValueError, match="must be at least 1"):
        fit_mixture_em(
            np.zeros((5, 1)),
            method="missing_data",
            n_components=n_components,
            max_iter=max_iter,
            n_init=n_init,
        )
