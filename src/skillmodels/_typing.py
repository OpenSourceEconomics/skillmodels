"""Types that several modules share.

- `ReadOnlyArray`: a NumPy array that a frozen record can store. `read_only` returns
  one.
- `ParamsKey`: an entry of the index of a params DataFrame.
- `Names`: a parameter of a public function that takes several names. It refuses a
  `str`, which is a sequence of its characters. `as_names` converts a parameter that
  admits one name, too.
- `KeywordArguments`: keyword arguments for another function, whose signature says their
  types.
- `LooseKeywordArguments`: the same for the parameters of public functions.
"""

from collections.abc import Mapping, Sequence
from typing import Annotated, Any

import numpy as np
from beartype.vale import Is


def _is_read_only(array: np.ndarray) -> bool:
    return not array.flags.writeable


def _is_not_str(names: Sequence[str]) -> bool:  # noqa: IMM001 - input of users
    return not isinstance(names, str)


type Names = Annotated[Sequence[str], Is[_is_not_str]]  # noqa: IMM001 - input of users
type ReadOnlyArray = Annotated[np.ndarray, Is[_is_read_only]]
type ParamsKey = tuple[str | int, ...]
type KeywordArguments = frozendict[str, Any]  # noqa: PAN002 - values of any type
type LooseKeywordArguments = Mapping[str, Any]  # noqa: IMM001, PAN002 - input of users


def read_only(array: np.ndarray) -> ReadOnlyArray:
    """Return a view of `array` through which its values cannot change."""
    view = array.view()
    view.flags.writeable = False
    return view


def as_names(names: Sequence[str] | str) -> tuple[str, ...]:  # noqa: IMM001 - input of users
    """Return one or several names as a tuple."""
    return (names,) if isinstance(names, str) else tuple(names)
