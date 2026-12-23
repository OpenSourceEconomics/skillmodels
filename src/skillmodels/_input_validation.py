"""Validated construction of the user-facing configuration records.

The model-specification and estimation-options records are Pydantic dataclasses.
They validate every field, and every entry of every container field, when they are
constructed, and store each value in the one type the internal code is annotated
with:

- `ConfigFloat` admits a builtin `int` or `float` and stores a Python `float`.
  Booleans, NaN, strings, NumPy scalars and other objects with `__float__` are
  refused.
- `ExactInt` admits a builtin `int` only. Booleans, floats and NumPy integers are
  refused. `PositiveInt` also refuses zero and negative numbers.
- `Tuple[T]` and `Pair[T]` admit a `tuple` or a `list` and store a `tuple`.
- `FrozenMapping[K, V]` admits any `Mapping` and stores a `frozendict` whose
  nested dicts, lists and sets are frozen too (`ensure_containers_are_immutable`).

`translate_validation_errors` maps a record's `pydantic.ValidationError` to a
project exception that names the class, each failing field path and the violated
requirement. A domain check in a record's `__post_init__` keeps raising its own
`ValueError`.
"""

import contextlib
import functools
import inspect
import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import AfterValidator, BeforeValidator, ConfigDict, Field, ValidationError
from pydantic_core import PydanticCustomError

# No lax coercion, defaults are validated like supplied values, unknown keywords
# are refused. Callables and records of other classes are checked by `isinstance`.
STRICT_CONFIG = ConfigDict(
    strict=True,
    validate_default=True,
    extra="forbid",
    arbitrary_types_allowed=True,
)


def _admit_builtin_real(value: object) -> float:  # noqa: PAN001 - any value before its validation
    if type(value) is int or type(value) is float:
        with contextlib.suppress(OverflowError):
            number = float(value)
            if not math.isnan(number):
                return number
    raise PydanticCustomError(
        "builtin_real_type",
        "Input should be a Python int or float, in the range of a float and not NaN",
    )


def _admit_exact_int(value: object) -> int:  # noqa: PAN001 - any value before its validation
    if type(value) is int:
        return value
    raise PydanticCustomError("exact_int_type", "Input should be a Python int")


def _list_to_tuple(value: object) -> object:  # noqa: PAN001 - any value before its validation
    return tuple(value) if isinstance(value, list) else value


def _mapping_to_dict(value: object) -> object:  # noqa: PAN001 - any value before its validation
    return dict(value) if isinstance(value, Mapping) else value


def _make_immutable(value: Any) -> Any:  # noqa: ANN401, PAN002 - any value before its validation
    """Recursively convert a value to its immutable equivalent."""
    if isinstance(value, Mapping):
        return frozendict({k: _make_immutable(v) for k, v in value.items()})
    if isinstance(value, set):
        return frozenset(_make_immutable(v) for v in value)
    if isinstance(value, list) or type(value) is tuple:
        return tuple(_make_immutable(v) for v in value)
    return value


def ensure_containers_are_immutable[K, V](
    value: Mapping[K, V],  # noqa: IMM001 - input of users, stored as `frozendict`
) -> frozendict[K, V]:
    """Recursively convert mutable containers to immutable equivalents.

    Conversions:
        - dict/Mapping -> frozendict
        - list -> tuple
        - set -> frozenset

    Containers inside tuples and frozendicts are converted too.

    Args:
        value: Any Mapping to convert.

    Returns:
        A frozendict with all nested containers converted to their
        immutable equivalents.

    """
    return frozendict({k: _make_immutable(v) for k, v in value.items()})


if TYPE_CHECKING:
    type ConfigFloat = float
    type ExactInt = int
    type PositiveInt = int
    type Tuple[T] = tuple[T, ...]
    type Pair[T] = tuple[T, T]
    type FrozenMapping[K, V] = Mapping[K, V]  # noqa: IMM001 - input of users, stored as `frozendict`
else:
    type ConfigFloat = Annotated[float, BeforeValidator(_admit_builtin_real)]
    type ExactInt = Annotated[int, BeforeValidator(_admit_exact_int)]
    type PositiveInt = Annotated[int, BeforeValidator(_admit_exact_int), Field(gt=0)]
    type Tuple[T] = Annotated[tuple[T, ...], BeforeValidator(_list_to_tuple)]
    type Pair[T] = Annotated[tuple[T, T], BeforeValidator(_list_to_tuple)]
    type FrozenMapping[K, V] = Annotated[
        dict[K, V],  # noqa: IMM001 - input of users, stored as `frozendict`
        BeforeValidator(_mapping_to_dict),
        AfterValidator(ensure_containers_are_immutable),
    ]


# `functools.wraps` without the annotations: a checker reading the wrapper's
# annotations would check the raw arguments before they are converted.
WRAPPER_ASSIGNMENTS_WITHOUT_ANNOTATIONS = tuple(
    name
    for name in functools.WRAPPER_ASSIGNMENTS
    if name not in ("__annotations__", "__annotate__")
)


def translate_validation_errors[T](
    error_type: type[Exception],
) -> Callable[[type[T]], type[T]]:
    """Map a validated record's construction errors to a project exception.

    Apply the returned decorator outermost, on top of the Pydantic dataclass
    decorator. Invalid field data raises `error_type`; a `ValueError` from the
    record's `__post_init__` is re-raised unchanged.

    Args:
        error_type: Exception raised for invalid field data, chained to the
            `ValidationError`.

    Returns:
        A class decorator.

    """

    def decorate(cls: type[T]) -> type[T]:
        validating_init = cls.__init__
        signature = inspect.signature(cls)

        @functools.wraps(
            validating_init, assigned=WRAPPER_ASSIGNMENTS_WITHOUT_ANNOTATIONS
        )
        def __init__(self: object, *args: object, **kwargs: object) -> None:  # noqa: N807, PAN001 - any value before its validation
            try:
                validating_init(self, *args, **kwargs)
            except ValidationError as error:
                raise _translate(cls.__name__, error, error_type) from error

        cls.__init__ = __init__  # ty: ignore[invalid-assignment]
        cls.__signature__ = signature  # ty: ignore[missing-attribute]
        return cls

    return decorate


def _translate(
    class_name: str, error: ValidationError, error_type: type[Exception]
) -> Exception:
    details = error.errors(include_url=False)
    domain = [d for d in details if d["type"] == "value_error"]
    if domain and len(domain) == len(details):
        return domain[0]["ctx"]["error"]
    lines = [f"Invalid {class_name}:"]
    for detail in details:
        # Pydantic adds a label with brackets for each member of a union.
        path = ".".join(str(step) for step in detail["loc"] if "[" not in str(step))
        lines.append(
            f"  {class_name}.{path}: {detail['msg']} (got {detail['input']!r})"
        )
    return error_type("\n".join(lines))
