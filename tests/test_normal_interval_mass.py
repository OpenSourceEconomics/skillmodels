"""Log mass of a normal interval.

`log(Phi(b) - Phi(a))` for finite `a < b` must stay finite and accurate for every
representable interval, however narrow, together with its endpoint derivatives. The
reference is `test_interval_mass_oracle.interval_reference`, a 220-digit decimal
integral of the normal density at the exact binary64 endpoints. A difference of rounded
endpoint log-CDFs cannot meet this: at `(0, 1e-17]` both endpoint log-CDFs round to the
same binary64 value (`test_interval_mass_oracle.quantization_case`).
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
from test_interval_mass_oracle import interval_reference

from skillmodels.common.normal_terms import normal_interval_terms

jax.config.update("jax_enable_x64", True)

_WIDTH = 1e-17


def _cases() -> list[tuple[float, float]]:
    """Return distinct binary64 intervals over widths, reflections and translations."""
    pairs = set()
    for centre in (-6.0, -3.0, 0.0, 3.0, 6.0):
        for width in (1e-17, 1e-16, 1e-14, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 0.1, 1.0):
            a, b = centre, centre + width
            if a < b:
                pairs.add((a, b))
                pairs.add((-b, -a))
    pairs.update(
        [
            (-0.25, 0.25),
            (-0.25, float(np.nextafter(0.25, np.inf))),
            (-0.25, float(np.nextafter(0.25, -np.inf))),
        ]
    )
    return sorted(pairs)


def _log_mass(lower: jax.Array, upper: jax.Array) -> jax.Array:
    return normal_interval_terms(lower, upper)[0]


def test_narrow_ordered_category_has_its_finite_log_mass() -> None:
    actual = float(_log_mass(jnp.array(0.0), jnp.array(_WIDTH)))
    assert abs(actual - interval_reference(0.0, _WIDTH)["log_mass"]) <= 1e-10


def test_narrow_ordered_category_survives_location_shift() -> None:
    """Distinct cuts that round to the same endpoint after translation."""

    def score(eta):
        return normal_interval_terms(jnp.array(0.0), jnp.array(_WIDTH), loc=eta)[0]

    value, slope = jax.value_and_grad(score)(jnp.array(1.0))
    # Over this bin the change in log density and in score is at most 1e-17.
    expected = math.log(_WIDTH) - 0.5 * (1.0 + math.log(2 * math.pi))
    np.testing.assert_allclose(value, expected, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(slope, -1.0, rtol=0.0, atol=1e-10)


def test_wide_symmetric_interval_retains_both_tails() -> None:
    expected = math.log1p(-math.erfc(9.0 / math.sqrt(2.0)))
    value = _log_mass(jnp.array(-9.0), jnp.array(9.0))
    np.testing.assert_allclose(value, expected, rtol=1e-12, atol=0.0)


def test_narrow_interval_endpoint_derivatives() -> None:
    derivative = jax.grad(_log_mass, argnums=(0, 1))
    actual = np.asarray(derivative(jnp.array(0.0), jnp.array(_WIDTH)))
    reference = interval_reference(0.0, _WIDTH)
    np.testing.assert_allclose(
        actual, [reference["dlog_da"], reference["dlog_db"]], rtol=1e-8, atol=0.0
    )


def test_log_mass_and_gradients_over_all_intervals() -> None:
    """Values against the decimal reference; endpoint derivatives of the narrow ones."""
    pairs = _cases()
    a = jnp.asarray([pair[0] for pair in pairs])
    b = jnp.asarray([pair[1] for pair in pairs])
    value_and_grad = jax.jit(jax.vmap(jax.value_and_grad(_log_mass, argnums=(0, 1))))
    value, (da, db) = value_and_grad(a, b)
    value, da, db = np.asarray(value), np.asarray(da), np.asarray(db)

    references = [interval_reference(*pair) for pair in pairs]
    np.testing.assert_allclose(
        value, [ref["log_mass"] for ref in references], rtol=0.0, atol=1e-10
    )
    narrow = np.array([upper - lower < 1e-3 for lower, upper in pairs])
    np.testing.assert_allclose(
        da[narrow],
        [ref["dlog_da"] for ref, m in zip(references, narrow, strict=True) if m],
        rtol=1e-8,
        atol=0.0,
    )
    np.testing.assert_allclose(
        db[narrow],
        [ref["dlog_db"] for ref, m in zip(references, narrow, strict=True) if m],
        rtol=1e-8,
        atol=0.0,
    )
