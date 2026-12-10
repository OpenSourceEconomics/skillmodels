"""Validated construction of the user-facing configuration records.

The model-specification and estimation-options records are Pydantic dataclasses.
They validate every field, and every entry of every container field, when they are
constructed, and store each value in the one type the internal code is annotated
with:

- `ConfigFloat` admits a builtin `int` or `float` and stores a Python `float`.
  Booleans, strings, NumPy scalars and other objects with `__float__` are refused.
- `ExactInt` admits a builtin `int` only. Booleans, floats and NumPy integers are
  refused.
- `Tuple[T]` and `Pair[T]` admit a `tuple` or a `list` and store a `tuple`.
- `FrozenMapping[K, V]` admits any `Mapping` and stores a `MappingProxyType` whose
  nested dicts, lists and sets are frozen too (`ensure_containers_are_immutable`).

`translate_validation_errors` maps a record's `pydantic.ValidationError` to a
project exception that names the class, each failing field path and the violated
requirement. A domain check in a record's `__post_init__` keeps raising its own
`ValueError`.
"""

import functools
import inspect
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Any, cast

from pydantic import AfterValidator, BeforeValidator, ConfigDict, ValidationError
from pydantic_core import PydanticCustomError

# No lax coercion, defaults are validated like supplied values, unknown keywords
# are refused. Callables and records of other classes are checked by `isinstance`.
STRICT_CONFIG = ConfigDict(
    strict=True,
    validate_default=True,
    extra="forbid",
    arbitrary_types_allowed=True,
)


def _admit_builtin_real(value: object) -> float:
    if type(value) is int or type(value) is float:
        return float(value)
    raise PydanticCustomError(
        "builtin_real_type", "Input should be a Python int or float"
    )


def _admit_exact_int(value: object) -> int:
    if type(value) is int:
        return value
    raise PydanticCustomError("exact_int_type", "Input should be a Python int")


def _list_to_tuple(value: object) -> object:
    return tuple(value) if isinstance(value, list) else value


def _mapping_to_dict(value: object) -> object:
    return dict(value) if isinstance(value, Mapping) else value


def _make_immutable(value: Any) -> Any:  # noqa: ANN401
    """Recursively convert a value to its immutable equivalent."""
    if isinstance(value, (MappingProxyType, tuple, frozenset)):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({k: _make_immutable(v) for k, v in value.items()})
    if isinstance(value, set):
        return frozenset(_make_immutable(v) for v in value)
    if isinstance(value, list):
        return tuple(_make_immutable(v) for v in value)
    return value


def ensure_containers_are_immutable[K, V](
    value: Mapping[K, V],
) -> MappingProxyType[K, V]:
    """Recursively convert mutable containers to immutable equivalents.

    Conversions:
        - dict/Mapping -> MappingProxyType
        - list -> tuple
        - set -> frozenset

    Values that are already immutable (MappingProxyType, tuple, frozenset) are
    returned as-is.

    Args:
        value: Any Mapping to convert.

    Returns:
        A MappingProxyType with all nested containers converted to their
        immutable equivalents.

    """
    return cast("MappingProxyType[K, V]", _make_immutable(value))


if TYPE_CHECKING:
    type ConfigFloat = float
    type ExactInt = int
    type Tuple[T] = tuple[T, ...]
    type Pair[T] = tuple[T, T]
    type FrozenMapping[K, V] = Mapping[K, V]
else:
    type ConfigFloat = Annotated[float, BeforeValidator(_admit_builtin_real)]
    type ExactInt = Annotated[int, BeforeValidator(_admit_exact_int)]
    type Tuple[T] = Annotated[tuple[T, ...], BeforeValidator(_list_to_tuple)]
    type Pair[T] = Annotated[tuple[T, T], BeforeValidator(_list_to_tuple)]
    type FrozenMapping[K, V] = Annotated[
        dict[K, V],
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
        def __init__(self: object, *args: object, **kwargs: object) -> None:  # noqa: N807
            try:
                validating_init(self, *args, **kwargs)
            except ValidationError as error:
                raise _translate(cls.__name__, error, error_type) from error

        cls.__init__ = __init__  # ty: ignore[invalid-assignment]
        cls.__signature__ = signature  # ty: ignore[unresolved-attribute]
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
        path = ".".join(str(step) for step in detail["loc"])
        lines.append(
            f"  {class_name}.{path}: {detail['msg']} (got {detail['input']!r})"
        )
    return error_type("\n".join(lines))
