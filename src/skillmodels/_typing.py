"""Types that several modules share.

- `ReadOnlyArray`: a NumPy array that a frozen record can store. `read_only` returns
  one.
- `ParamsKey`: an entry of the index of a params DataFrame.
- `KeywordArguments`: keyword arguments for another function, whose signature says their
  types.
- `LooseKeywordArguments`: the same for the parameters of public functions.
"""

from collections.abc import Mapping
from typing import Annotated, Any

import numpy as np
from beartype.vale import Is


def _is_read_only(array: np.ndarray) -> bool:
    return not array.flags.writeable


type ReadOnlyArray = Annotated[np.ndarray, Is[_is_read_only]]
type ParamsKey = tuple[str | int, ...]
type KeywordArguments = frozendict[str, Any]  # noqa: PAN002 - values of any type
type LooseKeywordArguments = Mapping[str, Any]  # noqa: IMM001, PAN002 - input of users


def read_only(array: np.ndarray) -> ReadOnlyArray:
    """Return a view of `array` through which its values cannot change."""
    view = array.view()
    view.flags.writeable = False
    return view
