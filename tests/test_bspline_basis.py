"""Tests for the experimental B-spline x double Fourier basis."""

import numpy as np
import pytest

from desc.basis import BSplineDoubleFourierBasis
from desc.equilibrium import Equilibrium
from desc.examples import get
from desc.grid import LinearGrid, QuadratureGrid
from desc.transform import Transform


@pytest.mark.unit
def test_bspline_axis_regularity():
    """Radial functions of mode m scale as rho^|m| with the right parity."""
    p = 5
    basis = BSplineDoubleFourierBasis(L=6, M=8, N=0, degree=p)
    r = np.array([1e-3, 2e-3])
    for m in range(9):
        nl = int(basis.num_radial(m))
        y = np.asarray(basis.radial(r, np.arange(nl), np.full(nl, m)))
        nfree = (p - m) // 2 + 1 if m <= p else 0
        assert nl == 6 - 1 + nfree
        # functions not touching the axis vanish on the first interval
        np.testing.assert_allclose(y[:, nfree:], 0, atol=1e-14)
        if nfree:
            # leading power is rho^(m + 2k)
            power = np.log2(np.abs(y[1, :nfree] / y[0, :nfree]))
            assert np.all(power > m - 1e-3)
            np.testing.assert_allclose(power, np.round(power), atol=1e-2)
            assert np.all((np.round(power).astype(int) - m) % 2 == 0)
        # only the last function is nonzero at the boundary
        edge = np.asarray(basis.radial(1.0, np.arange(nl), np.full(nl, m)))[0]
        np.testing.assert_allclose(edge[:-1], 0, atol=1e-14)
        np.testing.assert_allclose(edge[-1], 1, atol=1e-14)


@pytest.mark.unit
def test_bspline_transform_methods_agree():
    """fft, direct1 and direct2 transforms give the same result."""
    basis = BSplineDoubleFourierBasis(L=4, M=4, N=2, NFP=3, sym="cos")
    c = np.random.default_rng(0).normal(size=basis.num_modes)
    grid = LinearGrid(rho=np.array([0.0, 0.3, 0.9]), M=5, N=3, NFP=3)
    t1 = Transform(grid, basis, derivs=3, method="direct1")
    for method in ["fft", "direct2"]:
        t2 = Transform(grid, basis, derivs=3, method=method)
        assert t2.method == method
        for d in [(0, 0, 0), (1, 0, 1), (2, 1, 0), (0, 1, 2)]:
            np.testing.assert_allclose(
                t2.transform(c, *d), t1.transform(c, *d), atol=1e-10
            )


@pytest.mark.unit
def test_bspline_equilibrium_solve(tmpdir_factory):
    """Fixed boundary solve with the spline basis reaches force balance."""
    ref = get("SOLOVEV")
    eq = Equilibrium(
        Psi=ref.Psi,
        surface=ref.surface,
        pressure=ref.pressure,
        iota=ref.iota,
        L=6,
        M=ref.M,
        L_grid=18,
        M_grid=ref.M_grid,
        radial_basis="bspline",
    )
    assert eq.radial_basis == "bspline"
    assert ref.radial_basis == "zernike"
    eq.solve(maxiter=30, verbose=0)
    grid = QuadratureGrid(30, 24, 0)
    names = ["<|F|>_vol", "<|grad(|B|^2)|/2mu0>_vol"]
    f = eq.compute(names, grid=grid)
    assert f["<|F|>_vol"] / f["<|grad(|B|^2)|/2mu0>_vol"] < 1e-5
    # axis and boundary agree with the Zernike solution
    g = LinearGrid(rho=np.array([0.0, 1.0]), M=8)
    np.testing.assert_allclose(
        eq.compute("R", grid=g)["R"], ref.compute("R", grid=g)["R"], atol=1e-3
    )
    # save / load round trip keeps the basis
    path = tmpdir_factory.mktemp("bspline").join("eq.h5")
    eq.save(path)
    import desc.io

    eq2 = desc.io.load(path)
    assert eq2.radial_basis == "bspline"
    np.testing.assert_allclose(eq2.R_lmn, eq.R_lmn)


@pytest.mark.unit
def test_bspline_axis_power():
    """With a rho^m prefactor every mode scales as rho^|m| near the axis."""
    for degree in [5, 7]:
        basis = BSplineDoubleFourierBasis(
            L=3, M=9, N=0, degree=degree, axis_power="full"
        )
        r = np.array([1e-3, 2e-3])
        rr = np.array([0.05, 0.4, 0.9])
        for m in range(10):
            nl = int(basis.num_radial(m))
            assert nl == int(basis.num_radial(0))  # no mode loses radial functions
            l, mm = np.arange(nl), np.full(nl, m)
            y = np.asarray(basis.radial(r, l, mm))
            lead = np.argmax(np.abs(y[0]))
            np.testing.assert_allclose(np.log2(y[1, lead] / y[0, lead]), m, atol=1e-2)
            # derivatives agree with finite differences
            h = 1e-5
            for d in range(1, 4):
                fd = (
                    np.asarray(basis.radial(rr + h, l, mm, d - 1))
                    - np.asarray(basis.radial(rr - h, l, mm, d - 1))
                ) / (2 * h)
                an = np.asarray(basis.radial(rr, l, mm, d))
                np.testing.assert_allclose(fd, an, atol=1e-6 * max(1, np.abs(an).max()))


@pytest.mark.unit
def test_bspline_structured_jacobian_and_banded_solve():
    """Compressed Jacobian and block tridiagonal solve agree with dense versions."""
    from desc.backend import jnp
    from desc.objectives import (
        ForceBalance,
        ObjectiveFunction,
        get_fixed_boundary_constraints,
    )
    from desc.objectives.getters import maybe_add_self_consistency
    from desc.optimize._bspline_structure import (
        CompressedJacobian,
        _block_chol_failed,
        _block_cholesky,
        _block_solve,
        trust_region_step_block,
    )
    from desc.optimize._constraint_wrappers import LinearConstraintProjection
    from desc.optimize.tr_subproblems import trust_region_step_exact_qr

    ref = get("SOLOVEV")

    def make():
        return Equilibrium(
            Psi=ref.Psi,
            surface=ref.surface,
            pressure=ref.pressure,
            iota=ref.iota,
            L=16,
            M=6,
            L_grid=48,
            M_grid=9,
            radial_basis="bspline",
            spline_axis_power="full",
        )

    eq = make()
    obj = ObjectiveFunction(ForceBalance(eq))
    cons = ObjectiveFunction(
        maybe_add_self_consistency(eq, get_fixed_boundary_constraints(eq))
    )
    lcp = LinearConstraintProjection(obj, cons)
    lcp.build(verbose=0)
    st = lcp.structure
    assert st is not None and lcp._structure_jac
    assert st.num_colors < 0.5 * lcp._dim_x_reduced
    assert st.num_blocks > 2
    x = lcp.x(eq)
    J1 = np.asarray(lcp.jac_scaled_error(x))
    Jc = lcp.jac_scaled_error_compressed(x)
    lcp._structure_jac = False
    J0 = np.asarray(lcp.jac_scaled_error(x))
    scale = np.abs(J0).max()

    # compressed Jacobian and its operations equal the dense ones
    np.testing.assert_allclose(J1, J0, atol=1e-12 * scale)
    np.testing.assert_allclose(Jc.todense(), J0, atol=1e-12 * scale)
    rng = np.random.default_rng(0)
    v = rng.normal(size=J0.shape[1])
    u = rng.normal(size=J0.shape[0])
    np.testing.assert_allclose(Jc @ v, J0 @ v, atol=1e-12 * np.abs(J0 @ v).max())
    np.testing.assert_allclose(
        Jc.rmatvec(u), J0.T @ u, atol=1e-12 * np.abs(J0.T @ u).max()
    )
    np.testing.assert_allclose(
        Jc.column_norms(), np.linalg.norm(J0, axis=0), atol=1e-12 * scale
    )

    # work with the column scaled Jacobian, as lsqtr does
    d = 1 / np.where(np.linalg.norm(J0, axis=0) > 1e-12, np.linalg.norm(J0, axis=0), 1)
    Jc = Jc.scale_columns(jnp.asarray(d))
    J = Jc.todense()
    np.testing.assert_allclose(J, J0 * d, atol=1e-6 * np.abs(J).max())

    # block banded normal equations equal the dense ones
    A = Jc.normal_blocks()
    B = J.T @ J
    np.testing.assert_allclose(st.band_to_dense(A), B, atol=1e-12)

    # block Cholesky solve equals the dense solve
    alpha = 1e-3
    fac = _block_cholesky(A, alpha)
    assert not _block_chol_failed(fac[0])
    b = rng.normal(size=st.num_vars)
    xb = st.from_blocks(_block_solve(fac, st.to_blocks(jnp.asarray(b))))
    xd = np.linalg.solve(B + alpha * np.eye(st.num_vars), b)
    np.testing.assert_allclose(xb, xd, atol=1e-9 * np.abs(xd).max())

    # trust region step equals the QR based one
    f = np.asarray(lcp.compute_scaled_error(x))
    Q, R = np.linalg.qr(J)
    p_newton = np.linalg.lstsq(J, -f, rcond=None)[0]
    for radius in [1e-3, 1e-1]:
        p, hit, _ = trust_region_step_block(jnp.asarray(f), Jc, A, radius, 1e-6)
        pq, hitq, _ = trust_region_step_exact_qr(
            jnp.asarray(p_newton), jnp.asarray(Q.T @ f), jnp.asarray(R), radius
        )
        assert hit and hitq
        np.testing.assert_allclose(p, pq, atol=1e-8 * radius)
    # unconstrained step: J.T@J is singular to working precision here, so the
    # step can differ from the min-norm one in the near null space, but it has
    # to solve the least squares problem as well
    p, hit, alpha = trust_region_step_block(jnp.asarray(f), Jc, A, 1e10, 1e-6)
    assert not hit and alpha == 0
    r_block = np.linalg.norm(J @ np.asarray(p) + f)
    r_lstsq = np.linalg.norm(J @ p_newton + f)
    assert r_block < 1e-4 * np.linalg.norm(f)
    assert r_block < 10 * r_lstsq + 1e-10 * np.linalg.norm(f)

    # exactly singular J.T@J (a zero column): the factorization fails at alpha=0,
    # falls back to a small shift, and the step still solves the problem
    j0 = st.num_vars // 2
    d0 = np.ones(st.num_vars)
    d0[j0] = 0.0
    Js = CompressedJacobian(st, jnp.array(Jc.data), local=True).scale_columns(d0)
    Jd = Js.todense()
    assert np.all(Jd[:, j0] == 0)
    As = Js.normal_blocks()
    assert _block_chol_failed(_block_cholesky(As, 0.0)[0])
    fs = f - Jd @ (0.1 * rng.normal(size=st.num_vars))  # consistent part plus f
    p, hit, alpha = trust_region_step_block(jnp.asarray(fs), Js, As, 1e10, 1e-6)
    p = np.asarray(p)
    assert np.all(np.isfinite(p)) and not hit
    assert abs(p[j0]) < 1e-8 * np.linalg.norm(p)
    pl = np.linalg.lstsq(Jd, -fs, rcond=None)[0]
    r_block = np.linalg.norm(Jd @ p + fs)
    assert r_block < 10 * np.linalg.norm(Jd @ pl + fs) + 1e-10 * np.linalg.norm(fs)
    # and with a trust region, the same step as QR
    Q, R = np.linalg.qr(Jd)
    for radius in [1e-3, 1e-1]:
        p, hit, _ = trust_region_step_block(jnp.asarray(fs), Js, As, radius, 1e-6)
        pq, hitq, _ = trust_region_step_exact_qr(
            jnp.asarray(pl), jnp.asarray(Q.T @ fs), jnp.asarray(R), radius
        )
        assert hit and hitq
        np.testing.assert_allclose(p, pq, atol=1e-8 * radius)

    # a short solve with the compressed Jacobian and block solve converges
    grid = QuadratureGrid(30, 18, 0)
    names = ["<|F|>_vol", "<|grad(|B|^2)|/2mu0>_vol"]
    for tr in ["qr", "banded"]:
        eq = make()
        eq.solve(maxiter=30, verbose=0, options={"tr_method": tr})
        f = eq.compute(names, grid=grid)
        assert f["<|F|>_vol"] / f["<|grad(|B|^2)|/2mu0>_vol"] < 1e-4


@pytest.mark.unit
def test_bspline_radial_cut():
    """radial_cut drops the inner functions of high m and keeps the others as is."""
    full = BSplineDoubleFourierBasis(L=16, M=12, N=0, degree=3, axis_power="full")
    cut = BSplineDoubleFourierBasis(
        L=16, M=12, N=0, degree=3, axis_power="full", radial_cut=1.0
    )
    r = np.linspace(0, 1, 41)
    assert cut.num_radial(0) == full.num_radial(0)
    assert cut.num_radial(12) == 1  # only the function that sets the boundary value
    for m in [3, 8, 12]:
        drop = int(full.num_radial(m) - cut.num_radial(m))
        assert drop > 0
        lc = np.arange(int(cut.num_radial(m)))
        np.testing.assert_allclose(
            cut.radial(r, lc, np.full_like(lc, m)),
            full.radial(r, lc + drop, np.full_like(lc, m)),
        )
        # every function left reaches beyond rho = m / M (m = M keeps the boundary one)
        _, last = cut.radial_support(lc, np.full_like(lc, m))
        assert cut.knots[last.min() + 1] > m / 12 or m == 12


@pytest.mark.unit
def test_spline_concentric_grid():
    """Poloidal nodes fall off linearly inside the cut radius."""
    from desc.grid import SplineConcentricGrid

    rho = np.array([0.1, 0.5, 0.9])
    grid = SplineConcentricGrid(rho, M=10, N=2, NFP=3, cut=1.0)
    ntheta = [np.sum(grid.nodes[:, 0] == r) // 5 for r in rho]
    assert ntheta == [2 * 2 + 1, 2 * 5 + 1, 2 * 9 + 1]
    assert grid.num_zeta == 5
    np.testing.assert_allclose(grid.weights.sum(), 4 * np.pi**2)


@pytest.mark.unit
def test_block_svd_inv_null():
    """Block factorization gives the same projector, with null vectors kept local."""
    from desc.objectives.utils import _block_svd_inv_null
    from desc.utils import svd_inv_null

    rng = np.random.default_rng(1)
    A = np.zeros((4, 9))
    A[0, [0, 1, 2]] = rng.normal(size=3)
    A[1, [1, 2]] = rng.normal(size=2)
    A[2, [5, 6]] = rng.normal(size=2)
    A[3, [5, 6]] = 2 * A[2, [5, 6]]  # degenerate row
    Ainv, Z = _block_svd_inv_null(A)
    Ainv0, Z0 = svd_inv_null(A)
    np.testing.assert_allclose(Ainv, Ainv0, atol=1e-12)
    np.testing.assert_allclose(A @ Z, 0, atol=1e-12)
    assert Z.shape == Z0.shape
    np.testing.assert_allclose(Z @ Z.T, Z0 @ Z0.T, atol=1e-12)
    # every null vector stays inside one coupled group of columns
    groups = [{0, 1, 2}, {3}, {4}, {5, 6}, {7}, {8}]
    for z in Z.T:
        cols = set(np.nonzero(np.abs(z) > 1e-12)[0])
        assert any(cols <= g for g in groups)


@pytest.mark.unit
def test_bspline_factored_jacobian():
    """Factored compressed Jacobian equals grouped JVPs, with iota from the current."""
    from desc.geometry import FourierRZToroidalSurface
    from desc.objectives import (
        ForceBalance,
        ObjectiveFunction,
        get_fixed_boundary_constraints,
    )
    from desc.objectives.getters import maybe_add_self_consistency
    from desc.optimize._constraint_wrappers import LinearConstraintProjection
    from desc.profiles import PowerSeriesProfile

    surf = FourierRZToroidalSurface(
        R_lmn=[10, 1, 0.2, 0.1],
        Z_lmn=[-1, -0.2, 0.1],
        modes_R=[[0, 0], [1, 0], [1, 1], [2, -1]],
        modes_Z=[[-1, 0], [-1, 1], [-2, -1]],
        NFP=3,
    )
    eq = Equilibrium(
        surface=surf,
        pressure=PowerSeriesProfile([1e3, 0, -1e3]),
        current=PowerSeriesProfile([0, 0, 2e4]),
        L=6,
        M=3,
        N=2,
        L_grid=12,
        radial_basis="bspline",
        spline_degree=3,
        spline_axis_power="full",
        spline_radial_cut=0.5,
    )
    obj = ObjectiveFunction(ForceBalance(eq))
    cons = ObjectiveFunction(
        maybe_add_self_consistency(eq, get_fixed_boundary_constraints(eq))
    )
    lcp = LinearConstraintProjection(obj, cons)
    lcp.build(verbose=0)
    fj = lcp._factored
    assert fj is not None
    assert set(fj.surf_keys) == {"iota", "iota_r"}
    # every color is one Fourier mode of one of R_lmn, Z_lmn, L_lmn
    assert fj.mixed_cols.size == 0
    rng = np.random.default_rng(0)
    x = lcp.recover(lcp.x(eq) + 1e-2 * rng.normal(size=lcp._dim_x_reduced))
    data = np.asarray(fj(x))
    ref = np.asarray(obj.jvp_scaled_error(lcp._compressed_tangents.T, x)).T
    from desc.backend import jnp
    from desc.optimize._bspline_structure import CompressedJacobian

    ref = np.asarray(CompressedJacobian(lcp._structure, jnp.asarray(ref)).data)
    np.testing.assert_allclose(data, ref, atol=1e-11 * np.abs(ref).max())


@pytest.mark.unit
def test_spline_grid_mres_covers_kept_modes():
    """The poloidal resolution resolves every mode with a function at the node."""
    from desc.grid import SplineConcentricGrid, spline_grid_mres

    basis = BSplineDoubleFourierBasis(
        L=8, M=6, N=0, degree=3, axis_power="full", radial_cut=0.5
    )
    rho = np.linspace(0.02, 1, 40)
    mres = spline_grid_mres(basis, rho, 12)
    for i, r in enumerate(rho):
        vals = np.asarray(
            basis.radial(np.array([r]), basis.modes[:, 0], basis.modes[:, 1])
        )
        present = np.abs(basis.modes[np.abs(vals[0]) > 0, 1])
        assert mres[i] >= 2 * present.max()
    # the linear rule cut * m / M misses some of them near the axis
    assert mres[0] > np.ceil(12 * rho[0] / 0.5)
    grid = SplineConcentricGrid(rho, M=12, N=0, mres=mres)
    counts = np.bincount(np.unique(grid.nodes[:, 0], return_inverse=True)[1])
    np.testing.assert_array_equal(counts, 2 * np.maximum(mres, 2) + 1)
