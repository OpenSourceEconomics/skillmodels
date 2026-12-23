"""Check the order of anchoring outcomes."""

import numpy as np
import pandas as pd
import pytest

from skillmodels import (
    AnchoringSpec,
    CHSEstimationOptions,
    FactorSpec,
    ModelSpec,
    get_maximization_inputs,
)
from skillmodels.common.process_model import process_model


def _model(outcomes) -> ModelSpec:
    return ModelSpec(
        factors={
            name: FactorSpec(
                measurements=((f"y_{name}",),) * 2, transition_function="linear"
            )
            for name in ("a", "b")
        },
        anchoring=AnchoringSpec(
            outcomes=outcomes, free_loadings=True, free_constant=True
        ),
    )


def test_anchoring_rows_follow_the_order_of_the_factors() -> None:
    info = process_model(_model({"b": "z_b", "a": "z_a"})).update_info
    actual = info.index[info["purpose"] == "anchoring"].tolist()
    assert actual == [(t, name) for t in (0, 1) for name in ("z_a_a", "z_b_b")]


def test_likelihood_does_not_depend_on_the_order_of_the_outcomes() -> None:
    rng = np.random.default_rng(0)
    index = pd.MultiIndex.from_product([range(20), range(2)], names=["id", "period"])
    data = pd.DataFrame(rng.normal(size=(40, 4)), index, ["y_a", "y_b", "z_a", "z_b"])
    values = []
    for outcomes in ({"a": "z_a", "b": "z_b"}, {"b": "z_b", "a": "z_a"}):
        inputs = get_maximization_inputs(
            _model(outcomes),
            data,
            chs_options=CHSEstimationOptions(start_params_strategy="none"),
        )
        params = inputs["params_template"].sort_index()
        # Different values for each anchoring loading and constant.
        params["value"] = params["value"].fillna(0.5)
        is_anchoring = params.index.get_level_values("name1").isin(["z_a_a", "z_b_b"])
        free = is_anchoring & params.index.isin(
            [
                (category, t, f"z_{f}_{f}", name)
                for t in range(2)
                for f in ("a", "b")
                for category, name in (("loadings", f), ("controls", "constant"))
            ]
        )
        assert free.sum() == 8
        params.loc[free, "value"] = np.arange(1, 9) / 4
        values.append(inputs["loglikeobs"](params))
    np.testing.assert_allclose(values[0], values[1], rtol=1e-12)


def test_unknown_factor_in_the_outcomes_is_refused() -> None:
    with pytest.raises(ValueError, match=r"unknown factors: \['x'\]"):
        process_model(_model({"x": "z_a"}))
