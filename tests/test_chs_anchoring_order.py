"""Check the order and the scores of anchoring outcomes."""

import math

import numpy as np
import pandas as pd

from skillmodels import (
    AnchoringSpec,
    CHSEstimationOptions,
    FactorSpec,
    ModelSpec,
    TobitMeasurement,
    get_maximization_inputs,
)
from skillmodels.common.process_model import process_model


def test_tobit_interior_and_anchor_have_joint_gaussian_density() -> None:
    model = ModelSpec(
        factors={
            "f": FactorSpec(measurements=(("y",),) * 2, transition_function="linear"),
        },
        anchoring=AnchoringSpec(outcomes={"f": "z"}),
        measurement_models={"y": TobitMeasurement(lower=0.0)},
    )
    values = np.array([1.0, 2.0])
    data = pd.DataFrame(
        {"y": values.repeat(2), "z": values.repeat(2)},
        index=pd.MultiIndex.from_product([range(2), range(2)], names=["id", "period"]),
    )
    inputs = get_maximization_inputs(
        model, data, chs_options=CHSEstimationOptions(start_params_strategy="none")
    )
    # Independent unit Gaussian states, unit loadings and measurement errors.
    template = inputs["params_template"]
    unit = {"loadings", "meas_sds", "shock_sds", "initial_cholcovs", "mixture_weights"}
    params = template.assign(
        value=template.index.get_level_values("category").isin(unit).astype(float)
    )
    # (y, z) has covariance [[2, 1], [1, 2]]. Both periods have identical data.
    expected = 2 * (-math.log(2 * math.pi * math.sqrt(3)) - values**2 / 3)
    np.testing.assert_allclose(
        inputs["loglikeobs"](params), expected, atol=1e-9, rtol=0
    )


def test_anchoring_rows_follow_the_order_of_the_factors() -> None:
    model = ModelSpec(
        factors={
            name: FactorSpec(
                measurements=((f"y_{name}",),) * 2, transition_function="linear"
            )
            for name in ("a", "b")
        },
        anchoring=AnchoringSpec(outcomes={"b": "z_b", "a": "z_a"}, free_loadings=True),
    )
    info = process_model(model).update_info
    actual = info.index[info["purpose"] == "anchoring"].tolist()
    assert actual == [(t, name) for t in (0, 1) for name in ("z_a_a", "z_b_b")]
