"""Check the order of anchoring outcomes."""

from skillmodels import AnchoringSpec, FactorSpec, ModelSpec
from skillmodels.common.process_model import process_model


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
