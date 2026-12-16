"""Tests compute utilities."""

import jax
import numpy as np
import pytest

from desc.backend import jnp
from desc.equilibrium import Equilibrium
from desc.grid import LinearGrid
from desc.utils import rotation_matrix


@pytest.mark.unit
def test_rotation_matrix():
    """Test that rotation_matrix works with fwd & rev AD for axis=[0, 0, 0]."""
    dfdx_fwd = jax.jacfwd(rotation_matrix)
    dfdx_rev = jax.jacrev(rotation_matrix)
    x0 = jnp.array([0.0, 0.0, 0.0])

    np.testing.assert_allclose(rotation_matrix(x0), np.eye(3))
    np.testing.assert_allclose(dfdx_fwd(x0), np.zeros((3, 3, 3)))
    np.testing.assert_allclose(dfdx_rev(x0), np.zeros((3, 3, 3)))


@pytest.mark.unit
def test_boozer_basis_only_keys_on_sym_grid():
    """Boozer quantities that read only the basis compute on a sym grid (#2403)."""
    eq = Equilibrium(M=2, N=2, NFP=2, sym=True)
    grid = LinearGrid(M=4, N=4, NFP=eq.NFP, sym=True)
    data = eq.compute(["B modes", "Boozer transform modes norm"], grid=grid)
    assert "B modes" in data
    assert "Boozer transform modes norm" in data
