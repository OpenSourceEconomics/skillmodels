"""`FixedConstraintWithValue`: leaf data type used across constraint code.

Lives in its own module so that low-level callers (`transition_functions`,
`af/params`, etc.) can import it without triggering the heavier
`skillmodels.common.constraints` module — `constraints.py` imports
`transition_functions`, which would otherwise force a circular import or
a `TYPE_CHECKING` guard that beartype.claw cannot resolve at decoration
time.
"""

import functools
import math
import numbers
from dataclasses import dataclass

import numpy as np
import optimagic as om
import pandas as pd

from skillmodels.common.selector import select_by_loc


def fail_if_not_numeric(values: pd.Series, name: str) -> None:
    """Refuse strings and booleans, which a conversion to `float` would accept."""
    dtype = values.dtype
    if not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
        msg = f"The value column of {name} must be numeric, but has dtype {dtype}."
        raise TypeError(msg)


def fail_if_invalid_fixed_params(fixed_params: pd.DataFrame | None) -> None:
    """Refuse values that no parameter can be fixed to."""
    if fixed_params is None or fixed_params.empty:
        return
    fail_if_not_numeric(fixed_params["value"], "fixed_params")
    missing = fixed_params.index[fixed_params["value"].isna()].tolist()
    if missing:
        raise ValueError(f"fixed_params has missing values for {missing}.")


@dataclass(frozen=True)
class FixedConstraintWithValue(om.FixedConstraint):
    """Fixed constraint that carries the target value and parameter location.

    `om.FixedConstraint` fixes parameters at their start values but does not carry a
    target value. This wrapper adds `loc` (the parameter location in the params
    DataFrame) and `value` (the value to set before optimization).
    """

    loc: pd.MultiIndex | tuple | str | None = None
    """Parameter location in the params DataFrame."""
    value: float | int | np.number | None = None
    """Value to enforce on the parameter, stored as a `float`."""

    def __post_init__(self) -> None:
        """Validate that `loc` and `value` are not None and derive `selector`."""
        if self.loc is None:
            msg = "loc must not be None"
            raise TypeError(msg)
        if self.value is None:
            msg = "value must not be None"
            raise TypeError(msg)
        if isinstance(self.value, bool) or not isinstance(self.value, numbers.Real):
            msg = f"value must be a number, got {self.value!r}"
            raise TypeError(msg)
        if math.isnan(self.value):
            raise ValueError("value must not be NaN")
        object.__setattr__(self, "value", float(self.value))
        object.__setattr__(
            self,
            "selector",
            functools.partial(select_by_loc, loc=self.loc),
        )
