"""Check simulated category support after panel balancing."""

import numpy as np
import pandas as pd
import pytest

from skillmodels import (
    CHSEstimationOptions,
    FactorSpec,
    ModelSpec,
    OrderedProbitMeasurement,
    ProbitMeasurement,
    get_maximization_inputs,
)
from skillmodels.common.simulate_data import simulate_dataset


@pytest.mark.parametrize(
    "model",
    [ProbitMeasurement(), OrderedProbitMeasurement(2), OrderedProbitMeasurement(3)],
)
def test_missing_predictor_stays_missing_after_category_draw(model) -> None:
    spec = ModelSpec(
        factors={
            "f": FactorSpec(measurements=(("y",),) * 2, transition_function="linear"),
        },
        controls=("x",),
        measurement_models={"y": model},
    )
    data = pd.DataFrame(
        {"x": [-0.5, 0.2, 0.0, 0.3, 0.5, -0.5], "y": [0, 1, 1, 0, 0, 1]},
        index=pd.MultiIndex.from_product([range(3), range(2)], names=["id", "period"]),
    )
    inputs = get_maximization_inputs(
        spec, data, chs_options=CHSEstimationOptions(start_params_strategy="none")
    )
    template = inputs["params_template"]
    unit = {"loadings", "meas_sds", "shock_sds", "initial_cholcovs", "mixture_weights"}
    values = [
        float(category in unit or term in {"x", "cutpoint_2"})
        for category, _, _, term in template.index
    ]
    params = template.assign(value=values)

    def simulate(frame):
        result = simulate_dataset(model_spec=spec, params=params, data=frame, seed=42)
        return result["aug_observed_data"].set_index(["id", "aug_period"])["y"]

    complete = simulate(data)
    expected = complete.copy()
    expected.loc[(0, 1)] = np.nan
    simulated = simulate(data.drop(index=[(0, 1)]))
    pd.testing.assert_series_equal(simulated, expected, check_exact=True)
