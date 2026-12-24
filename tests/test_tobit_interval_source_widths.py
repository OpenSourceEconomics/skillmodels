"""Observed Tobit intervals keep their source width under standardization.

An observed interval `lo < y* <= hi` enters the CHS update standardized by the
predicted location `mu` and scale `s`. Rounding `(lo - mu) / s` and `(hi - mu) / s`
separately can shrink the width of a narrow interval or remove it: at
`(lo, hi, mu, s) = (0, 1e-17, 1, 1)` both ends round to -1, although the interval has
the finite log mass -40.5629. The update takes the width as `(hi - lo) / s` instead.

The reference is `interval_reference`, a 250-digit decimal integral of the normal
density in source coordinates: the binary64 inputs are converted exactly before
centering and scaling, and the integral is a global antiderivative series, not the
production Hermite or endpoint-CDF formulas. It imports neither the project, JAX,
NumPy nor SciPy. Its domain is `|standardized end| <= 12` and standardized width
`>= 1e-40`.
"""

import math
from decimal import Decimal, localcontext
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from skillmodels.chs.halfline import limited_update_from_loop_kwargs
from skillmodels.chs.maximization_inputs import get_maximization_inputs
from skillmodels.chs.options import CHSEstimationOptions
from skillmodels.common.measurement_models import ObservationEvent, TobitMeasurement
from skillmodels.common.model_spec import FactorSpec, ModelSpec, Normalizations

jax.config.update("jax_enable_x64", True)


@cache
def _pi() -> Decimal:
    with localcontext() as context:
        context.prec = 250
        a = Decimal(1)
        b = Decimal(1) / Decimal(2).sqrt()
        t = Decimal(1) / 4
        p = Decimal(1)
        for _ in range(10):
            new_a = (a + b) / 2
            b = (a * b).sqrt()
            t -= p * (a - new_a) ** 2
            a = new_a
            p *= 2
        return (a + b) ** 2 / (4 * t)


def _antiderivative(x: Decimal) -> Decimal:
    """Integrate `exp(-z^2 / 2)` from 0 to `x`."""
    power_term = x
    total = x
    for n in range(1, 3000):
        power_term *= -x * x / (2 * n)
        term = power_term / (2 * n + 1)
        total += term
        if abs(term) < Decimal("1e-225"):
            return total
    raise ArithmeticError("Oracle series failed to converge")


@cache
def interval_reference(
    lo: float, hi: float, location: float = 0.0, scale: float = 1.0
) -> dict[str, float]:
    """Return log mass and standardized moments of `(lo, hi]`.

    `y ~ N(location, scale^2)`; `z = (y - location) / scale`.
    """
    values = tuple(float(x) for x in (lo, hi, location, scale))
    if not all(math.isfinite(x) for x in values):
        raise ValueError("The oracle requires finite inputs")
    if not values[0] < values[1] or not values[3] > 0:
        raise ValueError("Require lo < hi and scale > 0")
    with localcontext() as context:
        context.prec = 250
        lower, upper, mean, sd = map(Decimal.from_float, values)
        if (upper - lower) / sd < Decimal("1e-40"):
            raise ValueError("Outside the oracle domain: standardized width < 1e-40")
        a, b = (lower - mean) / sd, (upper - mean) / sd
        if max(abs(a), abs(b)) > 12:
            raise ValueError("Outside the oracle domain |z| <= 12")
        root = (2 * _pi()).sqrt()
        mass = (_antiderivative(b) - _antiderivative(a)) / root
        pa = (-a * a / 2).exp() / root
        pb = (-b * b / 2).exp() / root
        z_mean = (pa - pb) / mass
        z_second = 1 + (a * pa - b * pb) / mass
        return {
            "log_mass": float(mass.ln()),
            "z_mean": float(z_mean),
            "z_var": float(z_second - z_mean * z_mean),
        }


def test_loglikeobs_and_gradient_keep_a_narrow_interval() -> None:
    """Two persons, `0 < y* <= 1e-17` in the first of two independent periods."""
    spec = ModelSpec(
        factors={
            "skills": FactorSpec(
                measurements=(("anchor", "y"),) * 2,
                normalizations=Normalizations(
                    loadings=({"anchor": 1},) * 2, intercepts=({"anchor": 0},) * 2
                ),
                transition_function="linear",
            )
        },
        measurement_models={
            "y": TobitMeasurement(
                lower=None, upper=None, interval_columns=("y_lo", "y_hi")
            )
        },
    )
    data = pd.DataFrame(
        {
            "anchor": [-1.0, -1.0, 1.0, 1.0],
            "y": np.nan,
            "y_lo": [0.0, np.nan] * 2,
            "y_hi": [1e-17, np.nan] * 2,
        },
        index=pd.MultiIndex.from_product([[0, 1], [0, 1]], names=["id", "period"]),
    )
    inputs = get_maximization_inputs(
        model_spec=spec,
        data=data,
        chs_options=CHSEstimationOptions(start_params_strategy="none"),
    )
    params = inputs["params_template"].copy()
    params["value"] = 1.0
    params.loc[("transition", 0), "value"] = 0.0
    for period in range(2):
        params.loc[("controls", period, "anchor", "constant"), "value"] = 0.0
        params.loc[("loadings", period, "y", "skills"), "value"] = 0.0
    params.loc[("initial_states", 0, "mixture_0", "skills"), "value"] = 0.0
    # Location 1 and scale 1 for `y*`; the anchor is N(0, 2) in both periods.
    log_mass = interval_reference(0.0, 1e-17, 1.0, 1.0)["log_mass"]
    expected = -math.log(4 * math.pi) - 0.5 + log_mass
    np.testing.assert_allclose(
        inputs["loglikeobs"](params), [expected, expected], rtol=0, atol=1e-10
    )
    _, gradient = inputs["loglike_and_gradient"](params)
    # The score of the location is `E[y*] - 1` in the interval.
    position = list(params.index).index(("controls", 0, "y", "constant"))
    np.testing.assert_allclose(gradient[position], -2.0, rtol=1e-5)


def _scan_update(row: jax.Array) -> jax.Array:
    """Log likelihood, posterior mean and variance of one interval-only update."""
    lower, upper, location, sigma, loading = row
    kwargs = {
        "states": jnp.zeros((1, 1, 1)),
        "upper_chols": jnp.ones((1, 1, 1, 1)),
        "loadings": jnp.reshape(loading, (1,)),
        "control_params": jnp.reshape(location, (1,)),
        "meas_sd": sigma,
        "measurements": jnp.array([jnp.nan]),
        "events": jnp.array([ObservationEvent.INTERVAL], dtype=jnp.int8),
        "controls": jnp.ones((1, 1)),
        "log_mixture_weights": jnp.zeros((1, 1)),
        "is_limited": jnp.array(True),
        "cut_table": jnp.zeros(4),
        "codes_from_values": jnp.array(False),
        "interval_bounds": jnp.reshape(jnp.stack([lower, upper]), (1, 2)),
    }
    mean, chol, _, loglike, _ = limited_update_from_loop_kwargs(
        frozendict(kwargs), has_intervals=True
    )
    return jnp.stack([loglike[0], mean[0, 0, 0], chol[0, 0, 0, 0] ** 2])


def _update_references(rows):
    """Log mass, posterior mean and variance for `N(0, 1)` state, from the oracle."""
    references = []
    for lower, upper, location, sigma, loading in rows:
        sd = math.hypot(sigma, loading)
        ref = interval_reference(lower, upper, location, sd)
        references.append(
            [
                ref["log_mass"],
                loading / sd * ref["z_mean"],
                1 - (loading / sd) ** 2 * (1 - ref["z_var"]),
            ]
        )
    return np.asarray(references)


def test_narrow_source_intervals_match_the_oracle_in_the_update() -> None:
    """Collapsed, distorted, adjacent-float, reflected and scaled intervals."""
    rows = [
        (0.0, 1e-17, 1.0, 1.0, 0.0),
        (0.0, 1e-9, -1.0, 1.0, 0.5),
        (-1e-13, 0.0, -3.0, 1.0, 0.0),
        (0.25, math.nextafter(0.25, math.inf), 4.0, 1.0, 0.5),
        (0.0, 2.0**20 * 1e-17, 2.0**20, 2.0**20, 2.0**19),
        (0.0, 0.3, 0.1, 1.0, 0.5),
    ]
    got = np.asarray(jax.jit(jax.vmap(_scan_update))(jnp.asarray(rows)))
    expected = _update_references(rows)
    np.testing.assert_allclose(got[:, 0], expected[:, 0], rtol=0, atol=1e-10)
    np.testing.assert_allclose(got[:, 1:], expected[:, 1:], rtol=0, atol=1e-8)
