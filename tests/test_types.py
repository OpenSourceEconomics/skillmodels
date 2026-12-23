"""Tests for types module."""

import pickle
from types import MappingProxyType

from skillmodels._input_validation import _make_immutable
from skillmodels.common.types import FactorInfo


def test_make_immutable_list_to_tuple() -> None:
    assert _make_immutable([1, 2]) == (1, 2)


def test_make_immutable_set_to_frozenset() -> None:
    assert _make_immutable({1, 2}) == frozenset({1, 2})


def test_mapping_proxy_pickle_roundtrip() -> None:
    proxy = MappingProxyType({"a": 1, "b": MappingProxyType({"c": 2})})
    result = pickle.loads(pickle.dumps(proxy))  # noqa: S301
    assert result == proxy
    assert type(result["b"]) is MappingProxyType


def test_factor_info_from_flags_all_false() -> None:
    info = FactorInfo.from_flags(is_endogenous=False)
    assert info.is_state


def test_factor_info_from_flags_endogenous() -> None:
    info = FactorInfo.from_flags(is_endogenous=True)
    assert info.is_endogenous
    assert not info.is_state
