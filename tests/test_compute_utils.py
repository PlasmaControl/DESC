"""Tests compute utilities."""

import jax
import numpy as np
import pytest

from desc.backend import jnp
from desc.compute.utils import get_transforms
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
    eq = Equilibrium(M=2, N=2, NFP=2, sym=True)
    sym_grid = LinearGrid(M=4, N=4, NFP=eq.NFP, sym=True)
    basis_keys = ["B modes", "Boozer transform modes norm"]
    data = eq.compute(basis_keys, grid=sym_grid)
    assert "B modes" in data
    assert "Boozer transform modes norm" in data
    # only the Boozer fits build the pseudoinverse of transforms["B"]
    transforms = get_transforms(basis_keys, eq, sym_grid)
    assert not transforms["B"].built_pinv
    full_grid = LinearGrid(M=4, N=4, NFP=eq.NFP, sym=False)
    for key in ["B_theta_mn", "B_phi_mn"]:
        transforms = get_transforms([key], eq, full_grid)
        assert transforms["B"].built_pinv
