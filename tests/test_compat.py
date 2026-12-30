"""Tests for compatability functions."""

import numpy as np
import pytest

from desc.compat import (
    contract_equilibrium,
    flip_helicity,
    flip_magnetic_field,
    flip_theta,
    rescale,
    rotate_zeta,
)
from desc.examples import get
from desc.grid import Grid, LinearGrid, QuadratureGrid
from desc.profiles import FourierZernikeProfile, SplineProfile


@pytest.mark.unit
def test_flip_magnetic_field_iota():
    """Test flip_magnetic_field on an Equilibrium with an iota profile."""
    eq = get("HELIOTRON")

    grid = QuadratureGrid(L=eq.L_grid, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP)
    data_keys = ["B_R", "B_phi", "B_Z", "|F|"]

    data_old = eq.compute(data_keys, grid=grid)
    eq = flip_magnetic_field(eq)
    data_new = eq.compute(data_keys, grid=grid)

    # check that Jacobian, iota, and force balance error did not change
    np.testing.assert_allclose(data_old["sqrt(g)"], data_new["sqrt(g)"])
    np.testing.assert_allclose(data_old["iota"], data_new["iota"])
    np.testing.assert_allclose(data_old["|F|"], data_new["|F|"])

    # check that magnetic field components changed sign
    np.testing.assert_allclose(data_old["B_R"], -data_new["B_R"])
    np.testing.assert_allclose(data_old["B_phi"], -data_new["B_phi"])
    np.testing.assert_allclose(data_old["B_Z"], -data_new["B_Z"])


@pytest.mark.unit
def test_flip_magnetic_field_current():
    """Test flip_magnetic_field on an Equilibrium with a current profile."""
    eq = get("NCSX")

    grid = QuadratureGrid(L=eq.L_grid, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP)
    data_keys = ["B_R", "B_phi", "B_Z", "|F|"]

    data_old = eq.compute(data_keys, grid=grid)
    eq = flip_magnetic_field(eq)
    data_new = eq.compute(data_keys, grid=grid)

    # check that Jacobian, iota, and force balance error did not change
    np.testing.assert_allclose(data_old["sqrt(g)"], data_new["sqrt(g)"])
    np.testing.assert_allclose(data_old["iota"], data_new["iota"])
    np.testing.assert_allclose(data_old["|F|"], data_new["|F|"])

    # check that magnetic field components changed sign
    np.testing.assert_allclose(data_old["B_R"], -data_new["B_R"])
    np.testing.assert_allclose(data_old["B_phi"], -data_new["B_phi"])
    np.testing.assert_allclose(data_old["B_Z"], -data_new["B_Z"])


@pytest.mark.unit
def test_flip_helicity_axisym():
    """Test flip_helicity on an axisymmetric Equilibrium."""
    eq = get("DSHAPE")

    grid = QuadratureGrid(L=eq.L_grid, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP)
    data_keys = ["current", "|F|", "D_Mercier"]

    data_old = eq.compute(data_keys, grid=grid)
    eq = flip_helicity(eq)
    data_new = eq.compute(data_keys, grid=grid)

    # check that basis vectors did not change
    np.testing.assert_allclose(data_old["e_rho"], data_new["e_rho"])
    np.testing.assert_allclose(data_old["e_theta"], data_new["e_theta"])
    np.testing.assert_allclose(data_old["e^zeta"], data_new["e^zeta"])

    # check that Jacobian is still positive
    np.testing.assert_array_less(0, grid.compress(data_new["sqrt(g)"]))

    # check that iota changed sign
    np.testing.assert_array_less(0, grid.compress(data_old["iota"]))  # old: +
    np.testing.assert_array_less(grid.compress(data_new["iota"]), 0)  # new: -

    # check that current changed sign
    np.testing.assert_array_less(0, grid.compress(data_old["current"]))  # old: +
    np.testing.assert_array_less(grid.compress(data_new["current"]), 0)  # new: -

    # check that stability did not change
    np.testing.assert_allclose(
        grid.compress(data_old["D_Mercier"]), grid.compress(data_new["D_Mercier"])
    )

    # check that force balance did not change
    # (the collocation points are the same because of axisymmetry)
    np.testing.assert_allclose(data_old["|F|"], data_new["|F|"])


@pytest.mark.unit
def test_flip_helicity_iota():
    """Test flip_helicity on an Equilibrium with an iota profile."""
    eq = get("HELIOTRON")

    grid = QuadratureGrid(L=eq.L_grid, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP)
    nodes = grid.nodes.copy()
    nodes[:, -1] *= -1
    grid_flip = Grid(nodes)  # grid with negative zeta values
    data_keys = ["current", "|F|", "D_Mercier"]

    data_old = eq.compute(data_keys, grid=grid)
    eq = flip_helicity(eq)
    data_new = eq.compute(data_keys, grid=grid)
    data_flip = eq.compute(data_keys, grid=grid_flip)

    # check that basis vectors did not change
    np.testing.assert_allclose(data_old["e_rho"], data_flip["e_rho"])
    np.testing.assert_allclose(data_old["e_theta"], data_flip["e_theta"])
    np.testing.assert_allclose(data_old["e^zeta"], data_flip["e^zeta"])

    # check that Jacobian is still positive
    np.testing.assert_array_less(0, grid.compress(data_new["sqrt(g)"]))

    # check that iota changed sign
    np.testing.assert_array_less(0, grid.compress(data_old["iota"]))  # old: +
    np.testing.assert_array_less(grid.compress(data_new["iota"]), 0)  # new: -

    # check that current changed sign
    np.testing.assert_array_less(0, grid.compress(data_old["current"]))  # old: +
    np.testing.assert_array_less(grid.compress(data_new["current"]), 0)  # new: -

    # check that stability did not change
    np.testing.assert_allclose(
        grid.compress(data_old["D_Mercier"]), grid.compress(data_new["D_Mercier"])
    )

    # check that the total force balance error on each surface did not change
    # (equivalent collocation points now corresond to the opposite zeta values)
    np.testing.assert_allclose(data_old["|F|"], data_flip["|F|"], rtol=1e-3)


@pytest.mark.unit
def test_flip_helicity_current():
    """Test flip_helicity on an Equilibrium with a current profile."""
    eq = get("NCSX")

    grid = QuadratureGrid(L=eq.L_grid, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP)
    nodes = grid.nodes.copy()
    nodes[:, -1] *= -1
    grid_flip = Grid(nodes)  # grid with negative zeta values
    data_keys = ["current", "|F|", "D_Mercier", "f_C"]

    data_old = eq.compute(data_keys, grid=grid, helicity=(1, eq.NFP))
    eq = flip_helicity(eq)
    data_new = eq.compute(data_keys, grid=grid, helicity=(-1, eq.NFP))
    data_flip = eq.compute(data_keys, grid=grid_flip, helicity=(-1, eq.NFP))
    # note that now the QH helicity is reversed: (M, N) -> (-M, N)

    # check that basis vectors did not change
    np.testing.assert_allclose(data_old["e_rho"], data_flip["e_rho"])
    np.testing.assert_allclose(data_old["e_theta"], data_flip["e_theta"])
    np.testing.assert_allclose(data_old["e^zeta"], data_flip["e^zeta"])

    # check that Jacobian is still positive
    np.testing.assert_array_less(0, grid.compress(data_new["sqrt(g)"]))

    # check that iota changed sign
    np.testing.assert_array_less(grid.compress(data_old["iota"]), 0)  # old: -
    np.testing.assert_array_less(0, grid.compress(data_new["iota"]))  # new: +

    # current=0 so do not need to check sign change

    # check that stability did not change
    np.testing.assert_allclose(
        grid.compress(data_old["D_Mercier"]), grid.compress(data_new["D_Mercier"])
    )

    # check that the total force balance error on each surface did not change
    # (equivalent collocation points now corresond to the opposite zeta values)
    np.testing.assert_allclose(data_old["|F|"], data_flip["|F|"], rtol=1e-3)

    # check that the QH errors now need the opposite helicity
    # (equivalent collocation points now corresond to the opposite zeta values)
    np.testing.assert_allclose(data_old["f_C"], data_flip["f_C"], atol=1e-8)


@pytest.mark.unit
def test_flip_theta_axisym():
    """Test flip_theta on an axisymmetric Equilibrium."""
    eq = get("DSHAPE")

    grid = LinearGrid(
        L=eq.L_grid,
        theta=2 * eq.M_grid,
        N=eq.N_grid,
        NFP=eq.NFP,
        sym=eq.sym,
        axis=False,
    )
    data_keys = ["current", "|F|", "D_Mercier"]

    data_old = eq.compute(data_keys, grid=grid)
    eq = flip_theta(eq)
    data_new = eq.compute(data_keys, grid=grid)

    # check that Jacobian and force balance did not change
    np.testing.assert_allclose(
        data_old["sqrt(g)"].reshape((grid.num_rho, grid.num_theta)),
        np.fliplr(data_new["sqrt(g)"].reshape((grid.num_rho, grid.num_theta))),
    )
    np.testing.assert_allclose(
        data_old["|F|"].reshape((grid.num_rho, grid.num_theta)),
        np.fliplr(data_new["|F|"].reshape((grid.num_rho, grid.num_theta))),
        rtol=2e-5,
    )

    # check that profiles did not change
    np.testing.assert_allclose(
        grid.compress(data_old["iota"]), grid.compress(data_new["iota"])
    )
    np.testing.assert_allclose(
        grid.compress(data_old["current"]), grid.compress(data_new["current"])
    )
    np.testing.assert_allclose(
        grid.compress(data_old["D_Mercier"]), grid.compress(data_new["D_Mercier"])
    )


@pytest.mark.unit
def test_flip_theta_nonaxisym():
    """Test flip_theta on a non-axisymmetric Equilibrium."""
    eq = get("HSX")

    grid = QuadratureGrid(L=eq.L_grid, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP)
    nodes = grid.nodes.copy()
    nodes[:, 1] = np.mod(nodes[:, 1] + np.pi, 2 * np.pi)
    grid_flip = Grid(nodes)  # grid with flipped theta values
    data_keys = ["current", "|F|", "D_Mercier", "f_C"]

    data_old = eq.compute(data_keys, grid=grid, helicity=(1, eq.NFP))
    eq = flip_theta(eq)
    data_new = eq.compute(data_keys, grid=grid_flip, helicity=(1, eq.NFP))

    # check that basis vectors did not change
    np.testing.assert_allclose(data_old["e_rho"], data_new["e_rho"], atol=1e-15)
    np.testing.assert_allclose(data_old["e_theta"], data_new["e_theta"], atol=1e-15)
    np.testing.assert_allclose(data_old["e^zeta"], data_new["e^zeta"], atol=1e-15)

    # check that Jacobian is still positive
    np.testing.assert_array_less(0, grid.compress(data_new["sqrt(g)"]))

    # check that stability did not change
    np.testing.assert_allclose(
        grid.compress(data_old["D_Mercier"]),
        grid.compress(data_new["D_Mercier"]),
        rtol=2e-2,
    )

    # check that the total force balance error on each surface did not change
    # (equivalent collocation points now corresond to theta + pi)
    np.testing.assert_allclose(data_old["|F|"], data_new["|F|"], rtol=1e-3)

    # check that the QH helicity did not change
    # (equivalent collocation points now corresond to theta + pi)
    np.testing.assert_allclose(data_old["f_C"], data_new["f_C"], atol=1e-8)


@pytest.mark.unit
def test_rescale():
    """Test rescale function."""

    def fun(eq):
        """Compute the quantities that can be scaled."""
        grid_quad = QuadratureGrid(L=eq.L_grid, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP)
        data_quad = eq.compute(
            ["R0", "a", "R0/a", "V", "<|B|>_vol", "|F|", "|grad(|B|^2)|/2mu0"],
            grid_quad,
        )
        grid_axis = LinearGrid(N=eq.N_grid, NFP=eq.NFP, rho=0)
        data_axis = eq.compute("|B|", grid_axis)
        grid_lcfs = LinearGrid(M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP, rho=1)
        data_lcfs = eq.compute("|B|", grid_lcfs)
        return {
            "R0": data_quad["R0"],
            "a": data_quad["a"],
            "R0/a": data_quad["R0/a"],
            "V": data_quad["V"],
            "B0": np.mean(data_axis["|B|"]),
            "<B>": data_quad["<|B|>_vol"],
            "B_max": np.max(data_lcfs["|B|"]),
            "err": data_quad["|F|"] / data_quad["|grad(|B|^2)|/2mu0"],
        }

    eq0 = get("DSHAPE")
    old_vals = fun(eq0)
    # original values: R0=3.5, a=1.2, V=100, B0=0.2, <|B|>_vol=0.22, B_max=0.3

    # check that defaults do no scaling
    eq = eq0.copy()
    eq = rescale(eq)
    new_vals = fun(eq)
    for key, val in old_vals.items():
        np.testing.assert_allclose(new_vals[key], val)

    # scale R0 and B0
    eq = eq0.copy()
    eq = rescale(eq, L=("R0", 1), B=("B0", 0.5))
    new_vals = fun(eq)
    np.testing.assert_allclose(new_vals["R0"], 1)
    np.testing.assert_allclose(new_vals["B0"], 0.5)
    np.testing.assert_allclose(new_vals["R0/a"], old_vals["R0/a"])
    np.testing.assert_allclose(new_vals["err"], old_vals["err"], atol=1e-10)

    # scale a and <B>
    eq = eq0.copy()
    eq = rescale(eq, L=("a", 0.5), B=("<B>", 1))
    new_vals = fun(eq)
    np.testing.assert_allclose(new_vals["a"], 0.5)
    np.testing.assert_allclose(new_vals["<B>"], 1)
    np.testing.assert_allclose(new_vals["R0/a"], old_vals["R0/a"])
    np.testing.assert_allclose(new_vals["err"], old_vals["err"], atol=1e-10)

    # scale V and B_max
    eq = eq0.copy()
    eq = rescale(eq, L=("V", 200), B=("B_max", 2))
    new_vals = fun(eq)
    np.testing.assert_allclose(new_vals["V"], 200)
    np.testing.assert_allclose(new_vals["B_max"], 2)
    np.testing.assert_allclose(new_vals["R0/a"], old_vals["R0/a"])
    np.testing.assert_allclose(new_vals["err"], old_vals["err"], atol=1e-10)


@pytest.mark.unit
@pytest.mark.solve
def test_rotate_zeta():
    """Test rotating Equilibrium around Z axis."""
    eq = get("ARIES-CS")
    with pytest.warns(UserWarning, match="Reducing radial"):
        eq.change_resolution(L=5, M=5, N=5)
    eq_no_sym = eq.copy()
    eq_no_sym.change_resolution(sym=False)
    with pytest.warns(UserWarning, match="Rotating"):
        dzeta1 = np.pi / 2
        eq1 = rotate_zeta(eq, dzeta1, copy=True)

    # check arbitrary rotation works
    surf1 = eq_no_sym.get_surface_at(zeta=dzeta1)
    surf2 = eq1.get_surface_at(zeta=0)
    assert np.allclose(surf1.R_lmn, surf2.R_lmn)
    assert np.allclose(surf1.Z_lmn, surf2.Z_lmn)

    # check that rotating by 2pi is the same as original
    dzeta2 = 2 * np.pi - dzeta1
    eq2 = rotate_zeta(eq1, dzeta2, copy=True)
    assert np.allclose(eq_no_sym.R_lmn, eq2.R_lmn)
    assert np.allclose(eq_no_sym.Z_lmn, eq2.Z_lmn)
    assert np.allclose(eq_no_sym.L_lmn, eq2.L_lmn)

    # check that rotating by pi/NFP and -pi/NFP is the same
    dzeta3 = -np.pi * eq.NFP
    eq3 = rotate_zeta(eq, dzeta3, copy=True)
    eq4 = rotate_zeta(eq, -dzeta3, copy=True)
    assert np.allclose(eq4.R_lmn, eq3.R_lmn)
    assert np.allclose(eq4.Z_lmn, eq3.Z_lmn)
    assert np.allclose(eq4.L_lmn, eq3.L_lmn)

    # check that rotation of AS eq stays the same
    eq = get("DSHAPE")
    eq3 = rotate_zeta(eq, dzeta1, copy=True)
    assert np.allclose(eq.R_lmn, eq3.R_lmn)
    assert np.allclose(eq.Z_lmn, eq3.Z_lmn)
    assert np.allclose(eq.L_lmn, eq3.L_lmn)

    dzeta4 = np.pi / eq.NFP
    eq4 = rotate_zeta(eq, dzeta4, copy=True)
    assert eq4.sym


@pytest.mark.unit
def test_contract_equilibrium():
    """Test contract_equilibrium utility function."""
    eq = get("ESTELL")
    rho = 0.5
    eq_half_rho = contract_equilibrium(eq, rho)
    eq_half_rho_same_profiles = contract_equilibrium(eq, rho, contract_profiles=False)

    ## test quantities for the eq with contracted profiles
    # ensure the new surface is the same as the desired inner surface
    surf_inner = eq.get_surface_at(rho)
    np.testing.assert_allclose(surf_inner.R_lmn, eq_half_rho.surface.R_lmn, err_msg="R")
    np.testing.assert_allclose(surf_inner.Z_lmn, eq_half_rho.surface.Z_lmn, err_msg="Z")
    np.testing.assert_allclose(surf_inner.NFP, eq_half_rho.surface.NFP, err_msg="NFP")

    # test geometry, profiles, |B| and |F| match btwn orig eq and new contracted eq
    data_keys = ["|B|", "|F|", "R", "Z", "lambda", "p", "iota", "sqrt(g)"]
    contract_grid = LinearGrid(
        rho=np.linspace(0, 1.0, eq.L),
        M=eq.M_grid,
        N=eq.N_grid,
        NFP=eq.NFP,
    )
    grid = LinearGrid(
        rho=np.linspace(0, rho, eq.L),
        M=eq.M_grid,
        N=eq.N_grid,
        NFP=eq.NFP,
    )
    contract_data = eq_half_rho.compute(data_keys, grid=contract_grid)
    data = eq.compute(data_keys, grid=grid)
    for key in data_keys:
        if key != "|F|" and key != "sqrt(g)":
            np.testing.assert_allclose(contract_data[key], data[key], err_msg=key)
    np.testing.assert_allclose(
        contract_data["|F|"], data["|F|"], rtol=2e-4, err_msg="|F|"
    )
    np.testing.assert_allclose(
        contract_data["sqrt(g)"] * 2, data["sqrt(g)"], rtol=1e-8, err_msg="sqrt(g)"
    )

    ## test only the profiles and geometry for the eq without contracted profiles,
    ## as the other quantities will be different since the profiles
    ## now differ in real space
    np.testing.assert_allclose(
        surf_inner.R_lmn, eq_half_rho_same_profiles.surface.R_lmn, err_msg="R"
    )
    np.testing.assert_allclose(
        surf_inner.Z_lmn, eq_half_rho_same_profiles.surface.Z_lmn, err_msg="Z"
    )
    np.testing.assert_allclose(
        surf_inner.NFP, eq_half_rho_same_profiles.surface.NFP, err_msg="NFP"
    )

    # test geometry match btwn orig eq and new contracted eq
    data_keys = ["R", "Z", "lambda"]

    contract_data = eq_half_rho_same_profiles.compute(data_keys, grid=contract_grid)
    data = eq.compute(data_keys, grid=grid)
    for key in data_keys:
        np.testing.assert_allclose(contract_data[key], data[key], err_msg=key)
    # test profiles
    assert eq_half_rho_same_profiles.pressure.equiv(eq.pressure)
    assert eq_half_rho_same_profiles.current.equiv(eq.current)


@pytest.mark.unit
@pytest.mark.parametrize("spline", [False, True])
def test_contract_equilibrium_nonzero_profiles(spline):
    """Test that contracted profiles are unchanged in real space."""
    eq = get("HELIOTRON")  # has nonzero pressure and iota, unlike ESTELL
    if spline:
        knots = np.linspace(0, 1, 101)
        eq.pressure = SplineProfile(eq.pressure(knots), knots)
        eq.iota = SplineProfile(eq.iota(knots), knots)
    rho = 0.5
    eq_half_rho = contract_equilibrium(eq, rho)

    x = np.linspace(0, 1, 20)
    for key in ["pressure", "iota"]:
        old, new = getattr(eq, key), getattr(eq_half_rho, key)
        assert type(new) is type(old)
        # the spline is interpolated on new knots, a power series is rescaled exactly
        rtol = 1e-5 if spline else 1e-12
        np.testing.assert_allclose(new(x), old(x * rho), rtol=rtol, err_msg=key)

    grid_args = {"M": eq.M_grid, "N": eq.N_grid, "NFP": eq.NFP}
    contract_grid = LinearGrid(rho=np.linspace(0.1, 1, 5), **grid_args)
    grid = LinearGrid(rho=np.linspace(0.1, 1, 5) * rho, **grid_args)
    np.testing.assert_allclose(
        eq_half_rho.compute("|B|", grid=contract_grid)["|B|"],
        eq.compute("|B|", grid=grid)["|B|"],
        rtol=1e-6,
        err_msg="|B|",
    )


@pytest.mark.unit
def test_contract_equilibrium_warns_errors():
    """Test contract_equilibrium utility function warning for profiles."""
    eq = get("ESTELL")
    rho = 0.5
    eq.pressure += eq.pressure
    with pytest.warns(UserWarning, match="SplineProfile"):
        eq_half_rho = contract_equilibrium(eq, rho, profile_num_points=50)
    p_orig = eq.pressure.copy()
    eq.pressure = FourierZernikeProfile()
    with pytest.raises(ValueError, match="FourierZernike"):
        contract_equilibrium(eq, rho)
    assert isinstance(eq_half_rho.pressure, SplineProfile)
    eq.pressure = p_orig
    data_keys = ["|B|", "|F|", "R", "Z", "lambda", "p", "iota", "sqrt(g)"]
    contract_grid = LinearGrid(
        rho=np.linspace(0, 1.0, eq.L),
        M=eq.M_grid,
        N=eq.N_grid,
        NFP=eq.NFP,
    )
    grid = LinearGrid(
        rho=np.linspace(0, rho, eq.L),
        M=eq.M_grid,
        N=eq.N_grid,
        NFP=eq.NFP,
    )
    contract_data = eq_half_rho.compute(data_keys, grid=contract_grid)
    data = eq.compute(data_keys, grid=grid)
    for key in data_keys:
        if key != "|F|" and key != "sqrt(g)":
            np.testing.assert_allclose(contract_data[key], data[key], err_msg=key)
    np.testing.assert_allclose(
        contract_data["|F|"], data["|F|"], rtol=2e-4, err_msg="|F|"
    )
    np.testing.assert_allclose(
        contract_data["sqrt(g)"] * 2, data["sqrt(g)"], rtol=1e-8, err_msg="sqrt(g)"
    )
