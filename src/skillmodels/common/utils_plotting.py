"""Utility functions for configuring plot layouts and subplots."""

from collections.abc import Sequence
from typing import Any

import numpy as np

from skillmodels._typing import KeywordArguments, LooseKeywordArguments


def get_layout_kwargs(
    layout_kwargs: LooseKeywordArguments | None = None,
    legend_kwargs: LooseKeywordArguments | None = None,
    title_kwargs: LooseKeywordArguments | None = None,
    *,
    showlegend: bool = False,
    columns: Sequence[str] | None = None,
    rows: Sequence[str] | None = None,
) -> KeywordArguments:
    """Define and update default kwargs for update_layout.

    Defines some default keyword arguments to update figure layout, such as
    title and legend.

    """
    default_kwargs: dict[str, Any] = {  # noqa: PAN002 - keyword arguments of plotly
        "template": "simple_white",
        "xaxis_showgrid": False,
        "yaxis_showgrid": False,
        "legend": {},
        "title": {},
        "showlegend": showlegend,
    }
    if rows is not None:
        default_kwargs["height"] = 300 * len(rows)
    if columns is not None:
        default_kwargs["width"] = 300 * len(columns)
    if title_kwargs:
        default_kwargs["title"] = title_kwargs
    if legend_kwargs:
        default_kwargs["legend"].update(legend_kwargs)
    if layout_kwargs:
        default_kwargs.update(layout_kwargs)
    return frozendict(default_kwargs)


def get_make_subplot_kwargs(
    *,
    sharex: bool,
    sharey: bool,
    column_order: tuple[str, ...],
    row_order: tuple[str, ...],
    make_subplot_kwargs: KeywordArguments | None,
    add_scenes: bool = False,
) -> KeywordArguments:
    """Define and update keywargs for instantiating figure with subplots."""
    nrows = len(row_order)
    ncols = len(column_order)
    default_kwargs = {
        "rows": nrows,
        "cols": ncols,
        "start_cell": "top-left",
        "print_grid": False,
        "shared_yaxes": sharey,
        "shared_xaxes": sharex,
        "horizontal_spacing": 1 / (ncols * 6),
    }
    if nrows > 1:
        default_kwargs["vertical_spacing"] = (1 / (nrows - 1)) / 4
    if not sharey:
        default_kwargs["horizontal_spacing"] = 2 * default_kwargs["horizontal_spacing"]
    if add_scenes:
        specs = np.array([[{}] * ncols] * nrows)
        for i in range(nrows):
            for j in range(ncols):
                if j > i:
                    specs[i, j] = {"type": "scene"}
        default_kwargs["specs"] = specs.tolist()
    if make_subplot_kwargs is not None:
        default_kwargs.update(make_subplot_kwargs)
    return frozendict(default_kwargs)
