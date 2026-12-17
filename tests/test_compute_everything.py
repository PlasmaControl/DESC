"""Test that the computations on this branch agree with those on master."""

import pickle
import warnings

import jax_finufft
import numpy as np
import pytest
from packaging.version import Version

from desc.coils import (
    FourierPlanarCoil,
    FourierRZCoil,
    FourierXYCoil,
    FourierXYZCoil,
    SplineXYZCoil,
)
from desc.compute import data_index
from desc.compute._ridge import UNTIED_LAMBDA_KEYS
from desc.compute.utils import _grow_seeds
from desc.equilibrium import RidgeEquilibrium
from desc.examples import get
from desc.geometry import (
    FourierPlanarCurve,
    FourierRZCurve,
    FourierRZToroidalRidgeSurface,
    FourierRZToroidalSurface,
    FourierXYCurve,
    FourierXYZCurve,
    ZernikeRZToroidalSection,
)
from desc.grid import Grid, LinearGrid
from desc.integrals import Bounce2D
from desc.magnetic_fields import (
    CurrentPotentialField,
    FourierCurrentPotentialField,
    OmnigenousField,
)
from desc.profiles import PowerSeriesProfile
from desc.utils import ResolutionWarning, apply, errorif, xyz2rpz, xyz2rpz_vec

OLD_FINUFFT = Version(jax_finufft.__version__) <= Version("1.2.0")


def _compare_against_master(
    p, data, master_data, error=False, update_master_data=False
):

    for name in data[p]:
        if p in master_data and name in master_data[p]:
            if not np.isfinite(master_data[p][name]).all():
                mean = 1.0
            else:
                mean = np.mean(np.atleast_1d(np.abs(master_data[p][name])))
            try:
                rtol = 1e-5 if "Gamma_" in name and OLD_FINUFFT else 1e-8
                atol = 1e-4 if "Gamma_" in name and OLD_FINUFFT else 1e-8
                atol = atol * mean + 1e-9  # add 1e-9 for basically-zero things
                err_msg = f"Parameterization: {p}. Name: {name}."
                assert np.isfinite(mean).all(), err_msg
                np.testing.assert_allclose(
                    actual=data[p][name],
                    desired=master_data[p][name],
                    atol=atol,
                    rtol=rtol,
                    err_msg=err_msg,
                )
            except AssertionError as e:
                error = True
                print(e)
        else:  # update master data with new compute quantity
            update_master_data = True

    return error, update_master_data


def _xyz_to_rpz(data, name):
    if name in ["x", "center"]:
        res = xyz2rpz(data[name])
    else:
        res = xyz2rpz_vec(data[name], phi=data["phi"])
    return res


def _compare_against_rpz(p, data, data_rpz, coordinate_conversion_func):
    for name in data:
        if data_index[p][name]["dim"] != 3:
            continue
        res = coordinate_conversion_func(data, name) - data_rpz[name]
        rtol = 1e-4 if "Gamma_" in name and OLD_FINUFFT else 1e-8
        atol = 1e-8
        errorif(
            not np.all(
                (
                    np.isclose(res, 0, rtol=rtol, atol=atol)
                    | np.isclose(np.abs(res[:, 1]), 2 * np.pi, rtol=rtol, atol=atol)[
                        :, np.newaxis
                    ]
                )
                | (~np.isfinite(data_rpz[name]))
            ),
            AssertionError,
            msg=f"Parameterization: {p}. Name: {name}. Residual {res}",
        )


@pytest.mark.unit
def test_compute_everything():
    """Test that the computations on this branch agree with those on master.

    Also make sure we can compute everything without errors.

    Notes
    -----
    This test will fail if the benchmark file has been updated on both
    the local and upstream branches and git cannot resolve the merge
    conflict. In that case, please regenerate the benchmark file.
    Here are instructions for convenience.

    1. Prepend true to the line near the end of this test.
        ``if True or (not error_rpz and update_master_data_rpz):``
    2. Run pytest -k test_compute_everything
    3. Revert 1.
    4. git add tests/inputs/master_compute_data_rpz.pkl

    """
    elliptic_cross_section_with_torsion = {
        "R_lmn": [10, 1, 0.2],
        "Z_lmn": [-2, -0.2],
        "modes_R": [[0, 0], [1, 0], [0, 1]],
        "modes_Z": [[-1, 0], [0, -1]],
    }
    ridge_surface = FourierRZToroidalRidgeSurface(
        R_lmn=[10, 1, 0.2, 0.1],
        Z_lmn=[-2, -0.2, 0.1],
        modes_R=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        modes_Z=[[-1, 0, 0], [0, -1, 0], [0, 0, 2]],
        m_b=3,
        n_b=1,
        gamma=0.75,
    )
    things = {
        # equilibria
        "desc.equilibrium.equilibrium.Equilibrium": get("W7-X"),
        # iota(1) must equal iota_b = NFP n_b / m_b = 1/3
        "desc.equilibrium.equilibrium.RidgeEquilibrium": RidgeEquilibrium(
            ridge_surface, iota=PowerSeriesProfile([1 / 3])
        ),
        # curves
        "desc.geometry.curve.FourierXYZCurve": FourierXYZCurve(
            X_n=[5, 10, 2], Y_n=[1, 2, 3], Z_n=[-4, -5, -6]
        ),
        "desc.geometry.curve.FourierRZCurve": FourierRZCurve(
            R_n=[10, 1, 0.2], Z_n=[-2, -0.2], modes_R=[0, 1, 2], modes_Z=[-1, -2], NFP=2
        ),
        "desc.geometry.curve.FourierPlanarCurve": FourierPlanarCurve(
            center=[10, 1, 3], normal=[1, 2, 3], r_n=[1, 2, 3], modes=[0, 1, 2]
        ),
        "desc.geometry.curve.FourierXYCurve": FourierXYCurve(
            center=[10, 1, 3], normal=[1, 2, 3], X_n=[0, 2], Y_n=[-3, 1], modes=[-1, 1]
        ),
        "desc.geometry.curve.SplineXYZCurve": FourierXYZCurve(
            X_n=[5, 10, 2], Y_n=[1, 2, 3], Z_n=[-4, -5, -6]
        ).to_SplineXYZ(grid=LinearGrid(N=50)),
        # surfaces
        "desc.geometry.surface.FourierRZToroidalSurface": FourierRZToroidalSurface(
            **elliptic_cross_section_with_torsion
        ),
        "desc.geometry.surface.ZernikeRZToroidalSection": ZernikeRZToroidalSection(
            **elliptic_cross_section_with_torsion
        ),
        "desc.geometry.surface.FourierRZToroidalRidgeSurface": ridge_surface,
        # magnetic fields
        "desc.magnetic_fields._current_potential.CurrentPotentialField": CurrentPotentialField(  # noqa:E501
            **elliptic_cross_section_with_torsion,
            potential=lambda theta, zeta, G: G * zeta / 2 / np.pi,
            potential_dtheta=lambda theta, zeta, G: np.zeros_like(theta),
            potential_dzeta=lambda theta, zeta, G: G * np.ones_like(theta) / 2 / np.pi,
            params={"G": 1e7},
        ),
        "desc.magnetic_fields._current_potential.FourierCurrentPotentialField": (
            FourierCurrentPotentialField(
                **elliptic_cross_section_with_torsion, I=0, G=1e7
            )
        ),
        "desc.magnetic_fields._core.OmnigenousField": OmnigenousField(
            L_B=0,
            M_B=4,
            L_x=0,
            M_x=1,
            N_x=1,
            NFP=2,
            helicity=(0, 2),
            B_lm=np.array([0.8, 0.9, 1.1, 1.2]),
            x_lmn=np.array([0, -np.pi / 8, 0, np.pi / 8, 0, np.pi / 4]),
        ),
        # coils
        "desc.coils.FourierRZCoil": FourierRZCoil(
            R_n=[10, 1, 0.2], Z_n=[-2, -0.2], modes_R=[0, 1, 2], modes_Z=[-1, -2], NFP=2
        ),
        "desc.coils.FourierXYZCoil": FourierXYZCoil(
            X_n=[5, 10, 2], Y_n=[1, 2, 3], Z_n=[-4, -5, -6]
        ),
        "desc.coils.FourierPlanarCoil": FourierPlanarCoil(
            current=5,
            center=[10, 1, 3],
            normal=[1, 2, 3],
            r_n=[1, 2, 3],
            modes=[0, 1, 2],
        ),
        "desc.coils.FourierXYCoil": FourierXYCoil(
            current=5,
            center=[10, 1, 3],
            normal=[1, 2, 3],
            X_n=[0, 2],
            Y_n=[-3, 1],
            modes=[-1, 1],
        ),
        "desc.coils.SplineXYZCoil": SplineXYZCoil(
            current=5, X=[5, 10, 2, 5], Y=[1, 2, 3, 1], Z=[-4, -5, -6, -4]
        ),
    }
    assert things.keys() == data_index.keys(), (
        f"Missing the parameterization {data_index.keys() - things.keys()}"
        f" to test against master."
    )
    # use this low resolution grid for equilibria to reduce file size
    eqgrid = LinearGrid(
        L=9,
        M=5,
        N=5,
        NFP=things["desc.equilibrium.equilibrium.Equilibrium"].NFP,
        sym=things["desc.equilibrium.equilibrium.Equilibrium"].sym,
        axis=True,
    )
    curvegrid1 = LinearGrid(N=10)
    curvegrid2 = LinearGrid(N=10, NFP=2)
    fieldgrid = LinearGrid(
        L=2,
        M=4,
        N=5,
        NFP=things["desc.magnetic_fields._core.OmnigenousField"].NFP,
        sym=False,
        axis=True,
    )
    # the tied lambda of a RidgeEquilibrium is not defined on the axis, and its ring
    # rule needs rho < 1, so this grid has 0 < rho < 1
    ridgegrid = LinearGrid(
        rho=np.linspace(0.2, 0.95, 4),
        M=5,
        N=5,
        NFP=things["desc.equilibrium.equilibrium.RidgeEquilibrium"].NFP,
        sym=things["desc.equilibrium.equilibrium.RidgeEquilibrium"].sym,
    )
    grid = {
        "desc.equilibrium.equilibrium.Equilibrium": {"grid": eqgrid},
        "desc.equilibrium.equilibrium.RidgeEquilibrium": {"grid": ridgegrid},
        "desc.geometry.curve.FourierXYZCurve": {"grid": curvegrid1},
        "desc.geometry.curve.FourierRZCurve": {"grid": curvegrid2},
        "desc.geometry.curve.FourierPlanarCurve": {"grid": curvegrid1},
        "desc.geometry.curve.FourierXYCurve": {"grid": curvegrid1},
        "desc.geometry.curve.SplineXYZCurve": {"grid": curvegrid1},
        "desc.magnetic_fields._core.OmnigenousField": {"grid": fieldgrid},
    }

    with open("tests/inputs/master_compute_data_rpz.pkl", "rb") as file:
        master_data_rpz = pickle.load(file)
    this_branch_data_rpz = {}
    update_master_data_rpz = False
    error_rpz = False

    # some things can't compute "phi" and therefore can't convert to XYZ basis
    no_xyz_things = ["desc.magnetic_fields._core.OmnigenousField"]

    with warnings.catch_warnings():
        # Max resolution of master_compute_data_rpz.pkl limited by GitHub file
        # size cap at 100 mb, so can't hit suggested resolution for some things.
        warnings.filterwarnings("ignore", category=ResolutionWarning)
        warnings.filterwarnings("ignore", category=UserWarning, message="Redl")

        for p in things:

            names = set(data_index[p].keys())

            def need_special(name):
                return bool(data_index[p][name]["source_grid_requirement"]) or bool(
                    data_index[p][name]["grid_requirement"]
                )

            names -= _grow_seeds(p, set(filter(need_special, names)), names)
            if p == "desc.equilibrium.equilibrium.RidgeEquilibrium":
                # the tied lambda does not provide every derivative of lambda
                # (see desc.compute._ridge), so drop the missing derivatives and
                # every quantity that depends on them
                names -= _grow_seeds(p, names & UNTIED_LAMBDA_KEYS, names)

            this_branch_data_rpz[p] = things[p].compute(
                list(names), **grid.get(p, {}), basis="rpz"
            )
            # make sure we can compute everything
            assert this_branch_data_rpz[p].keys() == names, (
                f"Parameterization: {p}. Can't compute "
                + f"{names - this_branch_data_rpz[p].keys()}."
            )

            # now we get the special grid data
            this_branch_data_rpz[p].update(fft_grid_data(p))
            this_branch_data_rpz[p].update(raz_grid_data(p))

            # compare data against master branch
            error_rpz, update_master_data_rpz = _compare_against_master(
                p,
                this_branch_data_rpz,
                master_data_rpz,
                error_rpz,
                update_master_data_rpz,
            )

            # test compute in XYZ basis
            if p in no_xyz_things:
                continue
            # remove quantities that are not implemented in the XYZ basis
            # TODO (#1110): generalize this instead of hard-coding for
            #  the quantities "grad(B)" & dependencies
            names_xyz = (
                names - {"grad(B)", "|grad(B)|", "L_grad(B)"}
                if "grad(B)" in names
                else names
            )
            this_branch_data_xyz = things[p].compute(
                list(names_xyz), **grid.get(p, {}), basis="xyz"
            )
            assert this_branch_data_xyz.keys() == names_xyz, (
                f"Parameterization: {p}. Can't compute "
                + f"{names_xyz - this_branch_data_xyz.keys()}."
            )
            _compare_against_rpz(
                p, this_branch_data_xyz, this_branch_data_rpz[p], _xyz_to_rpz
            )

    if not error_rpz and update_master_data_rpz:
        # then update the master compute data
        with open("tests/inputs/master_compute_data_rpz.pkl", "wb") as file:
            # remember to git commit this file
            pickle.dump(this_branch_data_rpz, file)

    assert not error_rpz


def fft_grid_data(p):
    """Compute fft grid quantities."""
    if p != "desc.equilibrium.equilibrium.Equilibrium":
        return {}

    # TODO: can automate this later to add omnigeneity, boozer transform, etc.
    fft_names = ["effective ripple", "Gamma_c", "Gamma_c Velasco"]

    eq = get("W7-X")
    rho = np.linspace(0, 1, 10)
    grid = LinearGrid(rho=rho, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP, sym=False)

    nufft_eps = 1e-10
    kwargs = dict(
        angle=Bounce2D.angle(eq, X=32, Y=48, rho=rho, tol=1e-10),
        Y_B=grid.num_zeta,
        field_period_transits=25,
        num_well=100,
    )
    data = eq.compute(fft_names, grid, nufft_eps=nufft_eps, **kwargs)

    # check vectorization too
    d = data.copy()
    del d["Gamma_c"]
    d = eq.compute(
        "Gamma_c", grid, data=d, surf_batch_size=2, nufft_eps=nufft_eps, **kwargs
    )
    np.testing.assert_allclose(
        d["Gamma_c"],
        data["Gamma_c"],
        rtol=1e-9,
        atol=1e-9,
        err_msg="Gamma_c vectorization",
    )
    # check no nufft
    del d["Gamma_c"]
    data["Gamma_c no nufft"] = eq.compute(
        "Gamma_c", grid, data=d, nufft_eps=0.0, **kwargs
    )["Gamma_c"]
    np.testing.assert_allclose(
        data["Gamma_c"],
        data["Gamma_c no nufft"],
        rtol=5e-5,
        err_msg="Gamma_c no nufft",
    )

    data = apply(data, grid.compress, fft_names + ["Gamma_c no nufft"])
    return data


def raz_grid_data(p):
    """Compute field line grid quantities."""
    if p != "desc.equilibrium.equilibrium.Equilibrium":
        return {}

    # TODO: can automate this later to add ballooning etc.
    raz_names = ["old effective ripple", "old Gamma_c", "old Gamma_c Velasco"]

    eq = get("W7-X")
    num_transit = 2
    Y_B = eq.N_grid * 2
    rho = np.linspace(0, 1, 10)
    alpha = np.array([0])
    zeta = np.linspace(0, num_transit * 2 * np.pi, num_transit * Y_B * eq.NFP)
    grid = Grid.create_meshgrid([rho, alpha, zeta], coordinates="raz")

    data = eq.compute(raz_names, grid, num_well=20 * num_transit, tol=1e-10)
    data = apply(data, grid.compress, raz_names)
    return data
