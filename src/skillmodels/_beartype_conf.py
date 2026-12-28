"""Per-exception `BeartypeConf` instances used at the skillmodels perimeter.

The public entry points (every public function exposed from the top-level package
or a subpackage `__init__`) are decorated with `entry_point`. It checks their
arguments with beartype, raising the project exception class on a violation
(`skillmodels.exceptions`), and converts a Python `int` passed to a parameter
annotated `float` (and not `int`) to a `float`. The configuration records (model
specification, measurement models, estimation options) validate and convert their
own fields with Pydantic (`skillmodels._input_validation`).

Internal code receives values the boundary has already converted, so the test
suite's package claw checks it without the numeric tower: an `int` does not
satisfy a `float` parameter there.
"""

import functools
import inspect
import math
from collections.abc import Callable, Sequence
from types import UnionType
from typing import Union, get_args, get_origin, get_type_hints

from beartype import BeartypeConf, BeartypeStrategy, beartype

from skillmodels._input_validation import WRAPPER_ASSIGNMENTS_WITHOUT_ANNOTATIONS
from skillmodels.exceptions import (
    DiagnosticsCallError,
    EstimationCallError,
    InferenceCallError,
    SimulationCallError,
)


def _conf(exc: type[Exception]) -> BeartypeConf:
    """Build a `BeartypeConf` that raises `exc` on parameter-type violations.

    `On` strategy: the request to check all entries of a container. Current beartype
    releases treat it like the default and check one random entry, so a wrong entry
    of a long list can pass.

    `is_pep484_tower=True`: respect the PEP-484 numeric tower so `int`
    satisfies `float`-typed parameters (matches the implicit numeric
    conversion that Python and ruff's PYI041 both assume).
    """
    return BeartypeConf(
        violation_param_type=exc,
        strategy=BeartypeStrategy.On,
        is_pep484_tower=True,
    )


# `get_maximization_inputs`, `get_individual_states`, `estimate_af`,
# `estimate_amn`, `get_af_posterior_states`,
# `get_amn_posterior_states`.
ESTIMATION_CONF = _conf(EstimationCallError)

# `compute_af_standard_errors`, `compute_amn_standard_errors`.
INFERENCE_CONF = _conf(InferenceCallError)

# `simulate_dataset`, `simulate_policy_effect`.
SIMULATION_CONF = _conf(SimulationCallError)

# Diagnostics + visualisation entry points.
DIAGNOSTICS_CONF = _conf(DiagnosticsCallError)


def entry_point[**P, R](
    conf: BeartypeConf,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Convert the numbers among a public function's arguments, then check them.

    A builtin `int` where the annotation admits `float` but not `int` reaches the
    function as a `float`, also inside a tuple or list, so internal code receives the
    one type it is annotated with. A `bool` is not a number here: it is refused unless
    the annotation admits `bool`. NaN is always refused.
    """

    def decorate(func: Callable[P, R]) -> Callable[P, R]:
        checked = beartype(conf=conf)(func)
        hints = {k: v for k, v in get_type_hints(func).items() if k != "return"}
        numeric = {k: v for k, v in hints.items() if _numeric_types(v)}
        if not numeric:
            return checked
        signature = inspect.signature(func)

        @functools.wraps(func, assigned=WRAPPER_ASSIGNMENTS_WITHOUT_ANNOTATIONS)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            bound = signature.bind(*args, **kwargs)
            for name in numeric.keys() & bound.arguments.keys():
                try:
                    bound.arguments[name] = _convert_numbers(
                        bound.arguments[name], _members(numeric[name])
                    )
                except (TypeError, OverflowError) as error:
                    msg = f"Parameter {name}: {error}"
                    raise conf.violation_param_type(msg) from error
            return checked(*bound.args, **bound.kwargs)

        return wrapper

    return decorate


def _members(hint: object) -> tuple[object, ...]:  # noqa: PAN001 - any type hint or argument
    return get_args(hint) if get_origin(hint) in (Union, UnionType) else (hint,)


def _numeric_types(hint: object) -> frozenset[object]:  # noqa: PAN001 - any type hint or argument
    """Return which of `bool`, `int` and `float` occur in a hint, at any depth."""
    if hint in (bool, int, float):
        return frozenset({hint})
    if get_origin(hint) not in (Union, UnionType, tuple, list, Sequence):
        return frozenset()
    return frozenset(set().union(*(_numeric_types(arg) for arg in get_args(hint))))


def _convert_numbers(value: object, hints: tuple[object, ...]) -> object:  # noqa: PAN001 - any type hint or argument
    """Return `value` with each `int` stored as the numeric type of the hints."""
    if type(value) is tuple or type(value) is list:
        inner = tuple(
            member
            for hint in hints
            if get_origin(hint) in (type(value), Sequence)
            for arg in get_args(hint)
            for member in _members(arg)
        )
        converted = [_convert_numbers(entry, inner) for entry in value]
        return tuple(converted) if type(value) is tuple else converted
    if type(value) is bool and bool not in hints and {int, float} & {*hints}:
        msg = f"{value} is a bool, not a number."
        raise TypeError(msg)
    if float in hints and isinstance(value, float) and math.isnan(value):
        raise TypeError("NaN is not a number.")
    if type(value) is int and float in hints and int not in hints:
        return float(value)
    return value
