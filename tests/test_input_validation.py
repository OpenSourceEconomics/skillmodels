"""Admission rules of the configuration records and the public entry points."""

from types import MappingProxyType

import numpy as np
import pytest

from skillmodels import (
    AFEstimationOptions,
    CHSEstimationOptions,
    FactorSpec,
    ModelSpec,
    OrderedProbitMeasurement,
    TobitMeasurement,
)
from skillmodels._beartype_conf import DIAGNOSTICS_CONF, entry_point
from skillmodels.common.types import Normalizations
from skillmodels.exceptions import (
    DiagnosticsCallError,
    ModelSpecInitializationError,
    OptionsInitializationError,
)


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
