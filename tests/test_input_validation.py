"""Admission rules of the configuration records and the public entry points."""

import pickle
from types import MappingProxyType

import numpy as np
import pytest

from skillmodels import (
    AFEstimationOptions,
    AnchoringSpec,
    CHSEstimationOptions,
    FactorSpec,
    ModelSpec,
    OrderedProbitMeasurement,
    TobitMeasurement,
)
from skillmodels._beartype_conf import DIAGNOSTICS_CONF, entry_point
from skillmodels.common.fixed_constraint import FixedConstraintWithValue
from skillmodels.common.process_model import process_model
from skillmodels.common.simulate_data import _convert_policy_periods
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
    assert isinstance(spec.factors, MappingProxyType)
    norm = Normalizations(loadings=[{"y1": 1}], intercepts=[{"y1": 0}])  # ty: ignore
    assert type(norm.loadings[0]["y1"]) is float
    assert isinstance(norm.loadings[0], MappingProxyType)
    assert type(TobitMeasurement(lower=0, upper=1).upper) is float
    options = CHSEstimationOptions(sigma_points_scale=2, optimizer_options={"a": [1]})
    assert type(options.sigma_points_scale) is float
    assert options.optimizer_options == MappingProxyType({"a": (1,)})


@pytest.mark.parametrize(
    ("build", "error"),
    [
        (lambda: TobitMeasurement(lower=True), ModelSpecInitializationError),
        (lambda: TobitMeasurement(lower=np.float64(0)), ModelSpecInitializationError),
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
                {"factors": {"f": {"measurements": [["y"]]}}, "observed_factors": "xy"}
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
    inner = [1]
    options = CHSEstimationOptions(
        optimizer_options={"a": (inner,), "b": MappingProxyType({"c": inner})}
    )
    inner.append(2)
    assert options.optimizer_options["a"] == ((1,),)
    assert options.optimizer_options["b"]["c"] == (1,)


def test_model_spec_restores_pickles_of_older_releases() -> None:
    spec = ModelSpec(factors={"fac": FactorSpec(measurements=(("y1",),))})
    state = dict(spec.__dict__)
    state["_factors"] = state.pop("factors")
    restored = ModelSpec.__new__(ModelSpec)
    restored.__setstate__(state)
    assert restored == spec
    assert pickle.loads(pickle.dumps(AnchoringSpec())) == AnchoringSpec()  # noqa: S301


@pytest.mark.parametrize("value", [2, np.float64(2.0), np.int64(2)])
def test_fixed_constraint_stores_a_float(value) -> None:
    constraint = FixedConstraintWithValue(loc=("a",), value=value)
    assert type(constraint.value) is float


def test_fixed_constraint_refuses_a_bool() -> None:
    with pytest.raises(TypeError, match="must be a number"):
        FixedConstraintWithValue(loc=("a",), value=True)


@pytest.mark.parametrize(
    "change", [{"effect_size": "1"}, {"standard_deviation": True}, {"extra": 1}]
)
def test_policies_refuse_wrong_fields(change) -> None:
    policy = {"period": 0, "factor": "a", "effect_size": 1, "standard_deviation": 0}
    info = process_model(MODEL2).endogenous_factors_info
    converted = _convert_policy_periods([policy], info)[0]
    assert type(converted["effect_size"]) is float
    with pytest.raises(SimulationCallError):
        _convert_policy_periods([policy | change], info)
