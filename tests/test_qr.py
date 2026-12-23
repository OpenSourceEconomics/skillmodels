"""Tests for custom QR decomposition."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal as aaae
from numpy.typing import NDArray

from skillmodels.chs.qr import qr_gpu

SEED = 20


@pytest.fixture
def cov_matrix() -> NDArray[np.floating]:
    """Create a covariance matrix for testing."""
    fixedrng = np.random.default_rng(SEED)
    factorized = fixedrng.uniform(low=-1, high=3, size=(7, 7))
    return factorized @ factorized.T * 0.5 + np.eye(7)


def test_q(cov_matrix: NDArray[np.floating]) -> None:
    """Test Q matrix from QR decomposition matches JAX implementation."""
    q_gpu, _ = qr_gpu(cov_matrix)
    q_jax, _ = jnp.linalg.qr(cov_matrix)
    aaae(q_gpu, q_jax)


def test_r(cov_matrix: NDArray[np.floating]) -> None:
    """Test R matrix from QR decomposition matches JAX implementation."""
    _, r_gpu = qr_gpu(cov_matrix)
    _, r_jax = jnp.linalg.qr(cov_matrix)
    aaae(r_gpu, r_jax)


def test_grad_qr(cov_matrix: NDArray[np.floating]) -> None:
    """Test gradient of QR decomposition matches JAX implementation."""

    def f_jax(a):
        q, r = jnp.linalg.qr(a)
        return jnp.sum(r) + jnp.sum(q)

    def f_gpu(a):
        q, r = qr_gpu(a)
        return jnp.sum(r) + jnp.sum(q)

    grad_qr_jax = jax.grad(f_jax)
    grad_qr_gpu = jax.grad(f_gpu)
    grad_gpu = grad_qr_gpu(cov_matrix)
    grad_jax = grad_qr_jax(cov_matrix)
    aaae(grad_gpu, grad_jax)


@pytest.mark.parametrize("smallest_singular_value", [1e-3, 1e-7, 1e-9])
def test_grad_of_nearly_singular_matrix_matches_jax(smallest_singular_value) -> None:
    rng = np.random.default_rng(SEED)
    left, _ = np.linalg.qr(rng.normal(size=(6, 3)))
    right, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    a = left @ np.diag([2.0, 1.0, smallest_singular_value]) @ right

    def sum_of_covariance(qr, a):
        r = qr(a)[1]
        return jnp.sum(r.T @ r)

    # The covariance is a'a, whose derivative does not depend on the decomposition.
    expected = 2 * a @ np.ones((3, 3))
    gradient = jax.grad(sum_of_covariance, argnums=1)(qr_gpu, a)
    np.testing.assert_allclose(gradient, expected, rtol=1e-5, atol=1e-5)
