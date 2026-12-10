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
from collections.abc import Callable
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

    `On` strategy: full O(n) container validation so every bad entry in
    a mapping/sequence is reported, not just one sampled element. The
    decorated entry points are called rarely (construction, estimate,
    simulate, plot), so per-call cost is invisible compared to the
    JIT-compiled hot path each one kicks off.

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
    """Check a public function's arguments with `conf`, then convert them.

    A builtin `int` passed to a parameter whose annotation admits `float` but not
    `int` reaches the function as a `float`, so internal code receives the one
    type it is annotated with.
    """

    def decorate(func: Callable[P, R]) -> Callable[P, R]:
        checked = beartype(conf=conf)(func)
        float_params = frozenset(
            name
            for name, hint in get_type_hints(func).items()
            if name != "return" and _admits_float_not_int(hint)
        )
        if not float_params:
            return checked
        signature = inspect.signature(func)

        @functools.wraps(func, assigned=WRAPPER_ASSIGNMENTS_WITHOUT_ANNOTATIONS)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            for name in float_params:
                if type(bound.arguments[name]) is int:
                    bound.arguments[name] = float(bound.arguments[name])
            return checked(*bound.args, **bound.kwargs)

        return wrapper

    return decorate


def _admits_float_not_int(hint: object) -> bool:
    members = get_args(hint) if get_origin(hint) in (Union, UnionType) else (hint,)
    return float in members and int not in members
