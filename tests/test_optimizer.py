"""Tests for optimizers and Optimizer class."""

import warnings

import numpy as np
import optax
import pytest
from numpy.random import default_rng
from scipy.constants import mu_0
from scipy.optimize import (
    BFGS,
    NonlinearConstraint,
    least_squares,
    minimize,
    rosen,
    rosen_der,
)

import desc.examples
from desc.backend import jit, jnp
from desc.coils import (
    FourierPlanarCoil,
    FourierRZCoil,
    FourierXYCoil,
    FourierXYZCoil,
    MixedCoilSet,
)
from desc.derivatives import Derivative
from desc.equilibrium import Equilibrium
from desc.geometry import FourierRZToroidalSurface, ZernikeRZToroidalSection
from desc.grid import LinearGrid
from desc.io import load
from desc.magnetic_fields import FourierCurrentPotentialField
from desc.objectives import (
    AspectRatio,
    BoundaryRSelfConsistency,
    BoundaryZSelfConsistency,
    CoilLength,
    Energy,
    FixBoundaryR,
    FixBoundaryZ,
    FixCoilCurrent,
    FixCurrent,
    FixCurveRotation,
    FixCurveShift,
    FixIota,
    FixParameters,
    FixPressure,
    FixPsi,
    ForceBalance,
    GenericObjective,
    LinkingCurrentConsistency,
    MagneticWell,
    MeanCurvature,
    ObjectiveFunction,
    PlasmaVesselDistance,
    QuadraticFlux,
    QuasisymmetryTripleProduct,
    Volume,
    get_fixed_boundary_constraints,
    maybe_add_self_consistency,
)
from desc.objectives.objective_funs import _Objective
from desc.optimize import (
    LinearConstraintProjection,
    Optimizer,
    ProximalProjection,
    fmin_auglag,
    fmintr,
    lsq_auglag,
    lsqtr,
    optimizers,
    sgd,
)
from desc.optimize.optimizer import (
    _flatten_like,
    _parse_x_scale,
    _project_x_scale_linear,
)
from desc.optimize.tr_subproblems import (
    trust_region_step_exact_cho,
    trust_region_step_exact_qr,
    trust_region_step_exact_svd,
)
from desc.optimize.utils import (
    chol,
    compute_hess_scale,
    compute_jac_scale,
    gershgorin_bounds,
    solve_triangular_regularized,
    split_x_scale,
)
from desc.utils import get_all_instances


@jit
def vector_fun(x, p):
    """Complicated-ish vector valued function for testing least squares."""
    a0 = x * p[0]
    a1 = jnp.exp(-(x**2) * p[1])
    a2 = jnp.cos(jnp.sin(x * p[2] - x**2 * p[3]))
    a3 = jnp.sum(
        jnp.array([(x + 2) ** -(i * 2) * pi ** (i + 1) for i, pi in enumerate(p[3:])]),
        axis=0,
    )
    return a0 + a1 + 3 * a2 + a3


A0 = 1
B0 = 2
C0 = -1
A1 = 4
B1 = 8
C1 = -1
SCALAR_FUN_SOLN = np.array(
    [
        (-B0 + np.sqrt(B0**2 - 4 * A0 * C0)) / (2 * A0),
        (-B1 + np.sqrt(B1**2 - 4 * A1 * C1)) / (2 * A1),
    ]
)


@pytest.mark.unit
@pytest.mark.parametrize("matrix", [np.zeros((2, 2)), np.diag([1.0, 0.0])])
def test_chol_zero_gershgorin_lower_bound(matrix):
    """A zero lower bound gets a finite, small positive diagonal correction."""
    lower_bound, _ = gershgorin_bounds(jnp.asarray(matrix))
    assert float(lower_bound) == 0.0

    factor = np.asarray(chol(jnp.asarray(matrix)))
    reconstructed = factor @ factor.T
    scale = max(np.linalg.norm(matrix, ord=2), 1.0)

    assert np.isfinite(factor).all()
    assert np.linalg.eigvalsh(reconstructed).min() > 0.0
    assert np.linalg.norm(reconstructed - matrix, ord=2) < (
        100 * np.finfo(matrix.dtype).eps * scale
    )


@pytest.mark.unit
def test_chol_extreme_small_zero_gershgorin_lower_bound():
    """The zero-bound fallback remains positive below eps-scaled normal range."""
    matrix = np.diag(np.array([1e-300, 0.0], dtype=np.float64))

    factor = np.asarray(chol(jnp.asarray(matrix)))
    reconstructed = factor @ factor.T
    correction = reconstructed - matrix

    assert np.isfinite(factor).all()
    assert np.linalg.eigvalsh(reconstructed).min() > 0.0
    np.testing.assert_allclose(
        correction,
        np.eye(2) * correction[0, 0],
        rtol=0.0,
        atol=np.finfo(np.float64).tiny,
    )
    assert 0.0 < correction[0, 0] < matrix[0, 0]


@pytest.mark.unit
def test_chol_positive_definite_path_unchanged():
    """Positive-definite input agrees with the unmodified Cholesky oracle."""
    matrix = np.array([[2.0, 0.2], [0.2, 1.0]])
    np.testing.assert_allclose(
        chol(jnp.asarray(matrix)),
        np.linalg.cholesky(matrix),
        rtol=1e-14,
        atol=1e-14,
    )


def _tr_test_problem(m, n, cond, seed):
    """Least squares problem min ||J p + f|| with singular values 1 ... 1/cond."""
    rng = default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((m, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    J = (U * np.logspace(0, -np.log10(cond), n)) @ V.T
    f = rng.standard_normal(m)
    return J, f


@pytest.mark.unit
@pytest.mark.parametrize("cond", [1e2, 1e4, 1e6])
@pytest.mark.parametrize("frac", [0.5, 0.1, 0.01])
def test_tr_step_exact_cho_alpha_converges(cond, frac):
    """The cho root-find returns an alpha whose step lies on the trust region.

    The Levenberg-Marquardt parameter returned by the Cholesky method must satisfy
    ``abs(||p(alpha)|| - trust_radius) <= rtol * trust_radius`` for
    ``p(alpha) = -(B + alpha I)^-1 g``, within the default 10 iterations, and the
    step must agree with the QR and SVD methods.
    """
    rtol = 0.01
    J, f = _tr_test_problem(60, 30, cond, seed=0)
    g, B = J.T @ f, J.T @ J
    p_newton = np.linalg.lstsq(J, -f, rcond=None)[0]
    trust_radius = frac * np.linalg.norm(p_newton)

    p, hits_boundary, alpha = trust_region_step_exact_cho(
        jnp.asarray(g), jnp.asarray(B), trust_radius, 0.0, rtol=rtol
    )
    assert hits_boundary
    assert alpha > 0
    p_alpha = np.linalg.solve(B + float(alpha) * np.eye(B.shape[0]), -g)
    assert abs(np.linalg.norm(p_alpha) - trust_radius) <= rtol * trust_radius

    Q, R = np.linalg.qr(J)
    Qt_f = jnp.asarray(Q.T @ f)
    R = jnp.asarray(R)
    p_qr, _, _ = trust_region_step_exact_qr(
        solve_triangular_regularized(R, -Qt_f), Qt_f, R, trust_radius, 0.0
    )
    U, s, Vt = jnp.linalg.svd(J, full_matrices=False)
    p_svd, _, _ = trust_region_step_exact_svd(f, U, s, Vt.T, trust_radius, 0.0)
    # all three converge to the same alpha, up to round-off from forming J^T J
    np.testing.assert_allclose(p, p_qr, rtol=0, atol=1e-4 * trust_radius)
    np.testing.assert_allclose(p, p_svd, rtol=0, atol=1e-4 * trust_radius)


@pytest.mark.unit
def test_tr_step_exact_cho_indefinite():
    """The cho method on an indefinite Hessian, as used by fmintr."""
    rng = default_rng(0)
    n = 30
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    B = (Q * np.linspace(-1, 2, n)) @ Q.T
    g = rng.standard_normal(n)
    rtol = 0.01
    for trust_radius in [0.1, 1.0]:
        p, hits_boundary, alpha = trust_region_step_exact_cho(
            jnp.asarray(g), jnp.asarray(B), trust_radius, 0.0, rtol=rtol
        )
        assert hits_boundary
        np.testing.assert_allclose(np.linalg.norm(p), trust_radius, rtol=1e-12)
        # B + alpha I must be positive definite at the returned alpha
        assert np.linalg.eigvalsh(B + float(alpha) * np.eye(n)).min() > 0
        p_alpha = np.linalg.solve(B + float(alpha) * np.eye(n), -g)
        assert abs(np.linalg.norm(p_alpha) - trust_radius) <= rtol * trust_radius


@jit
def scalar_fun(x):
    """Simple convex function for testing scalar minimization.

    Gradient is 2 uncoupled quadratic equations.
    """
    return (
        A0 / 2 * x[0] ** 2
        + A1 / 2 * x[1] ** 2
        + C0 * jnp.log(x[0] + B0 / A0)
        + C1 * jnp.log(x[1] + B1 / A1)
    )


scalar_grad = jit(Derivative(scalar_fun, mode="grad"))
scalar_hess = jit(Derivative(scalar_fun, mode="hess"))


class TestFmin:
    """Tests for scalar minimization routine."""

    @pytest.mark.unit
    def test_convex_full_hess_dogleg(self):
        """Test minimizing convex test function using dogleg method."""
        x0 = np.ones(2)

        out = fmintr(
            scalar_fun,
            x0,
            scalar_grad,
            scalar_hess,
            verbose=3,
            x_scale="hess",
            ftol=0,
            xtol=0,
            gtol=1e-12,
            options={"tr_method": "dogleg"},
        )
        np.testing.assert_allclose(out["x"], SCALAR_FUN_SOLN, atol=1e-8)

    @pytest.mark.unit
    def test_convex_full_hess_subspace(self):
        """Test minimizing rosenbrock function using subspace method with full hess."""
        x0 = np.ones(2)

        out = fmintr(
            scalar_fun,
            x0,
            scalar_grad,
            scalar_hess,
            verbose=3,
            x_scale="hess",
            ftol=0,
            xtol=0,
            gtol=1e-12,
            options={"tr_method": "subspace"},
        )
        np.testing.assert_allclose(out["x"], SCALAR_FUN_SOLN, atol=1e-8)

    @pytest.mark.unit
    def test_convex_full_hess_exact(self):
        """Test minimizing rosenbrock function using exact method with full hess."""
        x0 = np.ones(2)

        out = fmintr(
            scalar_fun,
            x0,
            scalar_grad,
            scalar_hess,
            verbose=3,
            x_scale="hess",
            ftol=0,
            xtol=0,
            gtol=1e-12,
            options={"tr_method": "exact"},
        )
        np.testing.assert_allclose(out["x"], SCALAR_FUN_SOLN, atol=1e-8)

    @pytest.mark.slow
    @pytest.mark.unit
    def test_rosenbrock_bfgs_dogleg(self):
        """Test minimizing rosenbrock function using dogleg method with BFGS hess."""
        rando = default_rng(seed=3)

        x0 = rando.random(7)
        true_x = np.ones(7)
        out = fmintr(
            rosen,
            x0,
            rosen_der,
            hess="bfgs",
            verbose=3,
            x_scale="hess",
            ftol=1e-8,
            xtol=1e-8,
            gtol=1e-8,
            options={"tr_method": "dogleg"},
        )
        np.testing.assert_allclose(out["x"], true_x)

    @pytest.mark.slow
    @pytest.mark.unit
    def test_rosenbrock_bfgs_subspace(self):
        """Test minimizing rosenbrock function using subspace method with BFGS hess."""
        rando = default_rng(seed=4)

        x0 = rando.random(7)
        true_x = np.ones(7)
        out = fmintr(
            rosen,
            x0,
            rosen_der,
            hess=BFGS(),
            verbose=3,
            x_scale=1,
            ftol=1e-8,
            xtol=1e-8,
            gtol=1e-8,
            options={"tr_method": "subspace"},
        )
        np.testing.assert_allclose(out["x"], true_x)

    @pytest.mark.slow
    @pytest.mark.unit
    def test_rosenbrock_bfgs_exact(self):
        """Test minimizing rosenbrock function using exact method with BFGS hess."""
        rando = default_rng(seed=4)

        x0 = rando.random(7)
        true_x = np.ones(7)
        out = fmintr(
            rosen,
            x0,
            rosen_der,
            hess=BFGS(),
            verbose=3,
            x_scale=1,
            ftol=1e-8,
            xtol=1e-8,
            gtol=1e-8,
            options={"tr_method": "exact"},
        )
        np.testing.assert_allclose(out["x"], true_x)


class TestSGD:
    """Tests for stochastic optimizers."""

    @pytest.mark.unit
    def test_sgd_convex(self):
        """Test minimizing convex test function using sgd with momentum."""
        x0 = np.ones(2)

        with pytest.warns(DeprecationWarning, match="'sgd' method is deprecated"):
            out = sgd(
                scalar_fun,
                x0,
                scalar_grad,
                method="sgd",
                verbose=3,
                ftol=0,
                xtol=0,
                gtol=1e-12,
                maxiter=2000,
            )
        np.testing.assert_allclose(out["x"], SCALAR_FUN_SOLN, atol=1e-4, rtol=1e-4)

    @pytest.mark.unit
    @pytest.mark.parametrize(
        "method",
        [
            # some of the optax optimizers
            "optax-adam",
            "optax-adamax",
            "optax-lbfgs",
            "optax-rmsprop",
            "optax-sgd",
        ],
    )
    def test_optax_convex(self, method):
        """Test minimizing convex test function using optax."""
        x0 = np.ones(2)

        out = sgd(
            scalar_fun,
            x0,
            scalar_grad,
            method=method,
            verbose=3,
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
            maxiter=2000,
        )
        np.testing.assert_allclose(out["x"], SCALAR_FUN_SOLN, atol=1e-4, rtol=1e-4)

    @pytest.mark.unit
    def test_optax_custom(self):
        """Test custom optax optimizers work."""
        eq = desc.examples.get("DSHAPE")
        with pytest.warns(UserWarning, match="Reducing radial"):
            eq.change_resolution(2, 2, 0, 4, 4, 0)

        # Optimizer
        opt = optax.chain(
            optax.sgd(learning_rate=1.0),
            optax.scale_by_zoom_linesearch(max_linesearch_steps=15),
        )
        optimizer = Optimizer("optax-custom")
        eq.solve(
            optimizer=optimizer,
            options={"optax-options": {"update_rule": opt}},
            verbose=3,
            maxiter=2,
        )

        with pytest.raises(ValueError):
            # bad 'update_rule' type
            eq.solve(
                optimizer=optimizer,
                options={"optax-options": {"update_rule": "not-an-optax-optimizer"}},
                verbose=3,
                maxiter=2,
            )

        with pytest.raises(ValueError):
            # extra hyperparameters
            eq.solve(
                optimizer=optimizer,
                options={"optax-options": {"update_rule": opt, "learning_rate": 0.1}},
                verbose=3,
                maxiter=2,
            )


class TestLSQTR:
    """Tests for least squares optimizer."""

    @pytest.mark.unit
    def test_lsqtr_exact(self):
        """Test minimizing least squares test function using exact trust region.

        Uses both "svd" and "cholesky" methods for factorizing jacobian.
        """
        p = np.array([1.0, 2.0, 3.0, 4.0, 1.0, 2.0])
        x = np.linspace(-1, 1, 100)
        y = vector_fun(x, p)

        def res(p):
            return vector_fun(x, p) - y

        rando = default_rng(seed=0)
        p0 = p + 0.25 * (rando.random(p.size) - 0.5)

        jac = Derivative(res, 0, "fwd")

        out = lsqtr(
            res,
            p0,
            jac,
            verbose=3,
            x_scale=1,
            options={
                "initial_trust_radius": 0.15,
                "max_trust_radius": 0.25,
                "tr_method": "cho",
            },
        )
        np.testing.assert_allclose(out["x"], p)

        out = lsqtr(
            res,
            p0,
            jac,
            verbose=3,
            x_scale=1,
            options={
                "initial_trust_radius": 0.15,
                "max_trust_radius": 0.25,
                "tr_method": "svd",
            },
        )
        np.testing.assert_allclose(out["x"], p)


@pytest.mark.unit
def test_mixed_fixed_and_adaptive_x_scale():
    """Test that zeros in x_scale use adaptive scaling for just those entries."""
    x_scale = np.array([0.0, 2.0, 0.0, 0.5])
    fixed, is_auto = split_x_scale(x_scale)
    np.testing.assert_array_equal(fixed, [1.0, 2.0, 1.0, 0.5])
    np.testing.assert_array_equal(is_auto, [True, False, True, False])
    is_auto = np.asarray(is_auto)

    A = default_rng(0).random((6, 4))
    for compute, M in [(compute_jac_scale, A), (compute_hess_scale, A.T @ A)]:
        scale, scale_inv = map(np.asarray, compute(M, x_scale))
        auto_scale = np.asarray(compute(M)[0])
        np.testing.assert_allclose(scale[is_auto], auto_scale[is_auto])
        np.testing.assert_allclose(scale[~is_auto], x_scale[~is_auto])
        np.testing.assert_allclose(scale_inv, 1 / scale)

    # the solvers should still converge with a mix of fixed and adaptive scales
    out = fmintr(
        scalar_fun,
        np.ones(2),
        scalar_grad,
        scalar_hess,
        verbose=0,
        x_scale=np.array([0.0, 1.0]),
        ftol=0,
        xtol=0,
        gtol=1e-12,
        options={"tr_method": "exact"},
    )
    np.testing.assert_allclose(out["x"], SCALAR_FUN_SOLN, atol=1e-8)

    out = sgd(
        scalar_fun,
        np.ones(2),
        scalar_grad,
        method="optax-sgd",
        verbose=0,
        x_scale=np.array([0.0, 1.0]),
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
        maxiter=2000,
    )
    np.testing.assert_allclose(out["x"], SCALAR_FUN_SOLN, atol=1e-4, rtol=1e-4)

    p = np.array([1.0, 2.0, 3.0, 4.0, 1.0, 2.0])
    x = np.linspace(-1, 1, 100)
    y = vector_fun(x, p)

    def res(p):
        return vector_fun(x, p) - y

    p0 = p + 0.25 * (default_rng(0).random(p.size) - 0.5)
    out = lsqtr(
        res,
        p0,
        Derivative(res, 0, "fwd"),
        verbose=0,
        x_scale=np.array([0.0, 1.0] * 3),
        options={
            "initial_trust_radius": 0.15,
            "max_trust_radius": 0.25,
            "tr_method": "cho",
        },
    )
    np.testing.assert_allclose(out["x"], p, atol=1e-6, rtol=1e-6)


@pytest.mark.unit
def test_no_iterations():
    """Make sure giving the correct answer works correctly."""
    np.random.seed(0)
    A = np.random.random((20, 10))
    b = np.random.random(20)
    x0 = np.linalg.lstsq(A, b, rcond=None)[0]

    vecfun = lambda x: A @ x - b
    vecjac = Derivative(vecfun)

    fun = lambda x: np.sum(vecfun(x) ** 2)
    grad = Derivative(fun, 0, mode="grad")
    hess = Derivative(fun, 0, mode="hess")

    out1 = fmintr(fun, x0, grad, hess)
    out2 = lsqtr(vecfun, x0, vecjac)

    np.testing.assert_allclose(x0, out1["x"])
    np.testing.assert_allclose(x0, out2["x"])


@pytest.mark.regression
@pytest.mark.optimize
def test_proximal_scalar():
    """Test that proximal scalar optimization works."""
    # test fix for GH issue #1403

    # optimize to reduce DSHAPE volume from 100 m^3 to 90 m^3
    eq = desc.examples.get("DSHAPE")
    optimizer = Optimizer("proximal-fmintr")  # proximal scalar optimizer
    R_modes = np.vstack(
        (
            [0, 0, 0],
            eq.surface.R_basis.modes[
                np.max(np.abs(eq.surface.R_basis.modes), 1) > 1, :
            ],
        )
    )
    Z_modes = eq.surface.Z_basis.modes[
        np.max(np.abs(eq.surface.Z_basis.modes), 1) > 1, :
    ]
    objective = ObjectiveFunction(Volume(eq=eq, target=90))  # scalar objective function
    constraints = (
        FixBoundaryR(eq=eq, modes=R_modes),
        FixBoundaryZ(eq=eq, modes=Z_modes),
        FixIota(eq=eq),
        FixPressure(eq=eq),
        FixPsi(eq=eq),
        ForceBalance(eq=eq),  # force balance constraint for proximal projection
    )
    [eq], _ = optimizer.optimize(
        things=eq,
        objective=objective,
        constraints=constraints,
        verbose=3,
    )
    np.testing.assert_allclose(eq.compute("V")["V"], 90, atol=1e-4, rtol=1e-6)


@pytest.mark.regression
@pytest.mark.slow
@pytest.mark.optimize
def test_overstepping():
    """Test that equilibrium is NOT updated when final function value is worse.

    Previously, the optimizer would reach a point where no decrease was possible but
    due to noisy gradients it would keep trying until dx < xtol. However, the final
    step that it tried would be different from the final step accepted, and the
    wrong one would be returned as the "optimal" result. This test is to prevent that
    from happening.
    """

    class DummyObjective(_Objective):
        name = "Dummy"
        _print_value_fmt = "Dummy: "
        _units = "(Foo)"

        def build(self, *args, **kwargs):
            eq = self.things[0]
            # objective = just shift x by a lil bit
            self._x0 = {key: val + 1e-6 for key, val in eq.params_dict.items()}
            self._dim_f = sum(np.asarray(x).size for x in self._x0.values())
            super().build()

        def compute(self, params, constants=None):
            x = jnp.concatenate(
                [jnp.atleast_1d(params[arg] - self._x0[arg]) for arg in params]
            )
            return x

    eq = desc.examples.get("DSHAPE")
    with pytest.warns(UserWarning, match="Reducing radial"):
        eq.change_resolution(2, 2, 0, 4, 4, 0)

    np.random.seed(0)
    objective = ObjectiveFunction(DummyObjective(things=eq), use_jit=False)
    # make gradient super noisy so it stalls
    objective.build()
    objective.jac_scaled_error = lambda x, *args: objective.jac_scaled_error(
        x
    ) + 1e2 * (np.random.random((objective._dim_f, x.size)) - 0.5)

    n = 10
    R_modes = np.vstack(
        (
            [0, 0, 0],
            eq.surface.R_basis.modes[
                np.max(np.abs(eq.surface.R_basis.modes), 1) > n + 1, :
            ],
        )
    )
    Z_modes = eq.surface.Z_basis.modes[
        np.max(np.abs(eq.surface.Z_basis.modes), 1) > n + 1, :
    ]
    constraints = (
        ForceBalance(eq=eq),
        FixBoundaryR(eq=eq, modes=R_modes),
        FixBoundaryZ(eq=eq, modes=Z_modes),
        FixPressure(eq=eq),
        FixIota(eq=eq),
        FixPsi(eq=eq),
    )
    optimizer = Optimizer("proximal-lsq-exact")
    eq1, history = eq.optimize(
        objective=objective,
        constraints=constraints,
        optimizer=optimizer,
        maxiter=5,
        verbose=3,
        gtol=-1,  # disable gradient stopping
        ftol=-1,  # disable function stopping
        xtol=1e-3,
        copy=True,
        options={
            "initial_trust_radius": 0.5,
            "perturb_options": {"verbose": 0, "order": 1},
            "solve_options": {
                "verbose": 0,
                "maxiter": 2,
                # Hidden kwarg just for debug/tests, to not solve
                # during build
                "solve_during_proximal_build": False,
            },
        },
    )

    x0 = objective.x(eq)
    x1 = objective.x(eq1)
    # expect it to try more than 1 step
    assert len(history["alltr"]) > 1
    # but all steps increase cost so expect original x at the end
    np.testing.assert_allclose(x0, x1, rtol=1e-14, atol=1e-14)


@pytest.mark.regression
@pytest.mark.slow
@pytest.mark.solve
def test_maxiter_1_and_0_solve():
    """Test that solves with maxiter 1 and 0 terminate correctly."""
    # correctly meaning they terminate, instead of looping infinitely
    eq = desc.examples.get("SOLOVEV")
    with pytest.warns(UserWarning, match="Reducing radial"):
        eq.change_resolution(2, 2, 0, 4, 4, 0)
    constraints = (
        FixBoundaryR(eq=eq),
        FixBoundaryZ(eq=eq),
        FixPressure(eq=eq),
        FixIota(eq=eq),
        FixPsi(eq=eq),
    )
    objectives = ForceBalance(eq=eq)
    obj = ObjectiveFunction(objectives, use_jit=False)
    for opt in ["lsq-exact", "fmintr-bfgs"]:
        eq, result = eq.solve(
            maxiter=1, constraints=constraints, objective=obj, optimizer=opt, verbose=3
        )
        assert result["nit"] == 1
    for opt in ["lsq-exact", "fmintr-bfgs"]:
        eq, result = eq.solve(
            maxiter=0, constraints=constraints, objective=obj, optimizer=opt, verbose=3
        )
        assert result["nit"] == 0


@pytest.mark.regression
@pytest.mark.slow
@pytest.mark.solve
def test_scipy_fail_message():
    """Test that scipy fail message does not cause an error (see PR #434)."""
    eq = Equilibrium(M=3)
    constraints = (
        FixBoundaryR(eq=eq),
        FixBoundaryZ(eq=eq),
        FixPressure(eq=eq),
        FixCurrent(eq=eq),
        FixPsi(eq=eq),
    )
    objectives = ForceBalance(eq=eq)
    obj = ObjectiveFunction(objectives, use_jit=False)

    # should fail on maxiter, and should NOT throw an error
    for opt in ["scipy-trf"]:
        eq, result = eq.solve(
            maxiter=3,
            verbose=3,
            constraints=constraints,
            objective=obj,
            optimizer=opt,
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
        )
        assert "Maximum number of iterations has been exceeded" in result["message"]
    eq.set_initial_guess()
    objectives = Energy(eq=eq)
    obj = ObjectiveFunction(objectives, use_jit=False)
    for opt in ["scipy-trust-exact"]:
        eq, result = eq.solve(
            maxiter=3,
            verbose=3,
            constraints=constraints,
            objective=obj,
            optimizer=opt,
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
        )
        assert "Maximum number of iterations has been exceeded" in result["message"]


@pytest.mark.unit
def test_not_implemented_error():
    """Test NotImplementedError."""
    with pytest.raises(NotImplementedError):
        Optimizer("not-a-method")


@pytest.mark.unit
def test_wrappers():
    """Tests for using wrapped objectives."""
    eq = desc.examples.get("SOLOVEV")
    with pytest.warns(UserWarning, match="Reducing radial"):
        eq.change_resolution(2, 2, 0, 4, 4, 0)
    con = (
        FixBoundaryR(eq=eq),
        FixBoundaryZ(eq=eq),
        FixIota(eq=eq),
        FixPressure(eq=eq),
        FixPsi(eq=eq),
    )
    con_nl = (ForceBalance(eq=eq),)
    obj = ForceBalance(eq=eq)
    with pytest.raises(ValueError):
        _ = LinearConstraintProjection(obj, con)
    with pytest.raises(ValueError):
        _ = LinearConstraintProjection(ObjectiveFunction(obj), con + con_nl)
    ob = LinearConstraintProjection(ObjectiveFunction(obj), ObjectiveFunction(con))
    ob.build()
    assert ob.built

    np.testing.assert_allclose(
        ob.compute_scaled(ob.x(eq)), obj.compute_scaled(*obj.xs(eq))
    )
    np.testing.assert_allclose(
        ob.compute_unscaled(ob.x(eq)), obj.compute_unscaled(*obj.xs(eq))
    )
    np.testing.assert_allclose(ob.target_scaled, obj.target / obj.normalization)
    np.testing.assert_allclose(ob.bounds_scaled[0], obj.target / obj.normalization)
    np.testing.assert_allclose(ob.bounds_scaled[1], obj.target / obj.normalization)
    np.testing.assert_allclose(ob.weights, obj.weight)

    con = (
        FixBoundaryR(eq=eq),
        FixBoundaryZ(eq=eq),
        FixIota(eq=eq),
        FixPressure(eq=eq),
        FixPsi(eq=eq),
    )
    con_nl = (ForceBalance(eq=eq),)
    obj = ForceBalance(eq=eq)
    with pytest.raises(AssertionError):
        _ = ProximalProjection(obj, con[0], eq=eq)
    with pytest.raises(AssertionError):
        _ = ProximalProjection(ObjectiveFunction(con[0]), con[1], eq=eq)
    with pytest.raises(ValueError):
        _ = ProximalProjection(
            ObjectiveFunction(con[0]), ObjectiveFunction(con[1]), eq=eq
        )
    with pytest.raises(ValueError):
        _ = ProximalProjection(
            ObjectiveFunction(con[0]), ObjectiveFunction(con + con_nl), eq=eq
        )
    ob = ProximalProjection(ObjectiveFunction(con[0]), ObjectiveFunction(con_nl), eq=eq)
    ob.build()
    assert ob.built

    np.testing.assert_allclose(
        ob.compute_scaled(ob.x(eq)), con[0].compute_scaled(*con[0].xs(eq))
    )
    np.testing.assert_allclose(
        ob.compute_unscaled(ob.x(eq)), con[0].compute_unscaled(*con[0].xs(eq))
    )
    np.testing.assert_allclose(ob.target_scaled, con[0].target / con[0].normalization)
    np.testing.assert_allclose(
        ob.bounds_scaled[0], con[0].target / con[0].normalization
    )
    np.testing.assert_allclose(
        ob.bounds_scaled[1], con[0].target / con[0].normalization
    )
    np.testing.assert_allclose(ob.weights, con[0].weight)


class TestAllOptimizers:
    """Tests all optimizers run without error, eg tests for wrappers."""

    eqf = desc.examples.get("SOLOVEV")
    with pytest.warns(UserWarning, match="Reducing radial"):
        eqf.change_resolution(3, 3, 0, 6, 6, 0)
    eqe = eqf.copy()
    fobj = ObjectiveFunction(ForceBalance(eq=eqf))
    eobj = ObjectiveFunction(Energy(eq=eqe))
    econ = get_fixed_boundary_constraints(eq=eqe)
    fcon = get_fixed_boundary_constraints(eq=eqf)

    scalar_methods = [
        opt for opt in optimizers if optimizers[opt]["scalar"] and opt != "optax-custom"
    ]
    lsq_methods = [opt for opt in optimizers if not optimizers[opt]["scalar"]]

    @pytest.mark.unit
    @pytest.mark.parametrize("opt", scalar_methods)
    def test_all_optimizers_scalar(self, opt):
        """Test all scalar methods."""
        if not self.eobj.built:
            self.eobj.build()

        if opt == "sgd":
            with pytest.warns(DeprecationWarning, match="'sgd' method is deprecated"):
                self.eqe.solve(
                    objective=self.eobj,
                    constraints=self.econ,
                    optimizer=opt,
                    copy=True,
                    verbose=3,
                    maxiter=5,
                )
        else:
            self.eqe.solve(
                objective=self.eobj,
                constraints=self.econ,
                optimizer=opt,
                copy=True,
                verbose=3,
                maxiter=5,
            )

    @pytest.mark.unit
    @pytest.mark.parametrize("opt", lsq_methods)
    def test_all_optimizers_lsq(self, opt):
        """Test all least squares methods."""
        if not self.fobj.built:
            self.fobj.build()

        self.eqf.solve(
            objective=self.fobj,
            constraints=self.fcon,
            optimizer=opt,
            copy=True,
            verbose=3,
            maxiter=5,
        )

    @pytest.mark.unit
    @pytest.mark.parametrize("opt", ["scipy-trf", "scipy-trust-exact", "scipy-SLSQP"])
    def test_mixed_x_scale(self, opt):
        """Test scipy wrappers with x_scale mixing fixed and adaptive scaling."""
        if optimizers[opt]["scalar"]:
            eq, obj, con = self.eqe, self.eobj, self.econ
        else:
            eq, obj, con = self.eqf, self.fobj, self.fcon
        if not obj.built:
            obj.build()

        # ESS for everything except lambda, which is scaled adaptively
        x_scale = {key: "ess" for key in eq.params_dict}
        x_scale["L_lmn"] = "auto"
        _, out = eq.solve(
            objective=obj,
            constraints=con,
            optimizer=opt,
            x_scale=x_scale,
            copy=True,
            verbose=0,
            maxiter=2,
        )
        assert np.all(np.isfinite(out["x"]))


@pytest.mark.slow
@pytest.mark.regression
@pytest.mark.optimize
def test_scipy_constrained_solve():
    """Tests that the scipy constrained optimizer does something.

    This isn't that great of a test, since trust-constr and SLSQP don't work well on
    badly scaled problems like ours. Also usually you'd need to run for way longer,
    since stopping them early might return a point worse than you started with...
    """
    eq = desc.examples.get("DSHAPE")
    # increase pressure so no longer in force balance
    eq.p_l *= 1.1

    constraints = (
        FixBoundaryR(eq=eq, modes=[0, 0, 0]),  # fix specified major axis position
        FixBoundaryZ(eq=eq),  # fix Z shape but not R
        FixPressure(eq=eq),  # fix pressure profile
        FixIota(eq=eq),  # fix rotational transform profile
        FixPsi(eq=eq),  # fix total toroidal magnetic flux
    )
    # some random constraints to keep the shape from getting wacky
    V = eq.compute("V")["V"]
    Vbounds = (0.95 * V, 1.05 * V)
    AR = eq.compute("R0/a")["R0/a"]
    ARbounds = (0.95 * AR, 1.05 * AR)
    H = eq.compute(
        "curvature_H_rho",
        grid=LinearGrid(M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP, sym=eq.sym),
    )["curvature_H_rho"]
    Hbounds = ((1 - 0.05 * np.sign(H)) * H, (1 + 0.05 * np.sign(H)) * abs(H))
    constraints += (
        Volume(eq=eq, bounds=Vbounds),
        AspectRatio(eq=eq, bounds=ARbounds),
        MeanCurvature(eq=eq, bounds=Hbounds),
    )
    obj = ObjectiveFunction(ForceBalance(eq=eq))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="delta_grad == 0.0")
        warnings.filterwarnings("ignore", message=".*no equil.*")

        eq2, result = eq.optimize(
            objective=obj,
            constraints=constraints,
            optimizer="scipy-trust-constr",
            maxiter=50,
            verbose=1,
            x_scale="auto",
            copy=True,
            options={
                "disp": 1,
                "verbose": 3,
                "initial_barrier_parameter": 1e-4,
            },
        )
    V2 = eq2.compute("V")["V"]
    AR2 = eq2.compute("R0/a")["R0/a"]
    H2 = eq2.compute(
        "curvature_H_rho",
        grid=LinearGrid(M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP, sym=eq.sym),
    )["curvature_H_rho"]

    assert ARbounds[0] < AR2 < ARbounds[1]
    assert Vbounds[0] < V2 < Vbounds[1]
    assert np.all(Hbounds[0] < H2)
    assert np.all(H2 < Hbounds[1])
    assert eq2.is_nested()


@pytest.mark.regression
@pytest.mark.solve
def test_solve_with_x_scale():
    """Make sure we can manually specify x_scale when solving/optimizing."""
    # basically just tests that it runs without error
    with pytest.warns(UserWarning, match="pressure profile is not an even"):
        eq = Equilibrium(L=2, M=2, N=2, pressure=np.array([1000, -2000, 1000]))
    scale = jnp.concatenate(
        [
            (abs(eq.R_basis.modes[:, :2]).sum(axis=1) + 1),
            (abs(eq.Z_basis.modes[:, :2]).sum(axis=1) + 1),
            (abs(eq.L_basis.modes[:, :2]).sum(axis=1) + 1),
            jnp.ones(
                eq.p_l.size
                + eq.c_l.size
                + eq.Ra_n.size
                + eq.Za_n.size
                + eq.Rb_lmn.size
                + eq.Zb_lmn.size
                + 1
            ),
        ]
    )
    eq.solve(x_scale=eq.unpack_params(scale))
    assert eq.is_nested()


@pytest.mark.unit
def test_bounded_optimization():
    """Test that our bounded optimizers are as good as scipy."""
    p = np.array([1.0, 2.0, 3.0, 4.0, 1.0, 2.0])
    x = np.linspace(-1, 1, 100)
    y = vector_fun(x, p)

    def fun(p):
        return vector_fun(x, p) - y

    rando = default_rng(seed=5)
    p0 = p + 0.25 * (rando.random(p.size) - 0.5)

    jac = Derivative(fun, 0, "fwd")

    def sfun(x):
        f = fun(x)
        return 1 / 2 * f.dot(f)

    def grad(x):
        f = fun(x)
        J = jac(x)
        return f.dot(J)

    def hess(x):
        J = jac(x)
        return J.T @ J

    bounds = (2, np.inf)
    p0 = np.clip(p0, *bounds)

    out1 = lsqtr(
        fun,
        p0,
        jac,
        bounds=bounds,
        xtol=1e-14,
        ftol=1e-14,
        gtol=1e-8,
        verbose=3,
        x_scale=1,
        options={"tr_method": "svd"},
    )
    out2 = fmintr(
        sfun,
        p0,
        grad,
        hess,
        bounds=bounds,
        xtol=1e-14,
        ftol=1e-14,
        gtol=1e-8,
        verbose=3,
        x_scale=1,
    )
    out3 = least_squares(
        fun,
        p0,
        jac,
        bounds=bounds,
        xtol=1e-14,
        ftol=1e-14,
        gtol=1e-8,
        verbose=2,
        x_scale=1,
    )

    np.testing.assert_allclose(out1["x"], out3["x"], rtol=1e-06, atol=1e-06)
    np.testing.assert_allclose(out2["x"], out3["x"], rtol=1e-06, atol=1e-06)


@pytest.mark.unit
def test_auglag():
    """Test that our augmented lagrangian works as well as scipy for convex problems."""
    rng = default_rng(12)

    n = 15  # number of variables
    m = 10  # number of constraints
    p = 7  # number of primals
    Qs = []
    gs = []
    for i in range(m + p):
        A = 0.5 - rng.random((n, n))
        Qs.append(A.T @ A)
        gs.append(0.5 - rng.random(n))

    @jit
    def vecfun(x):
        y0 = x @ Qs[0] + gs[0]
        y1 = x @ Qs[1] + gs[1]
        y = jnp.concatenate([y0, y1**2])
        return y

    @jit
    def fun(x):
        y = vecfun(x)
        return 1 / 2 * jnp.dot(y, y)

    grad = jit(Derivative(fun, mode="grad"))
    hess = jit(Derivative(fun, mode="hess"))
    jac = jit(Derivative(vecfun, mode="fwd"))

    @jit
    def con(x):
        cs = []
        for i in range(m):
            cs.append(x @ Qs[p + i] @ x + gs[p + i] @ x)
        return jnp.array(cs)

    conjac = jit(Derivative(con, mode="fwd"))
    conhess = jit(Derivative(lambda x, v: v @ con(x), mode="hess"))

    constraint = NonlinearConstraint(con, -np.inf, 0, conjac, conhess)
    x0 = rng.random(n)

    out1 = fmin_auglag(
        fun,
        x0,
        grad,
        hess=hess,
        bounds=(-jnp.inf, jnp.inf),
        constraint=constraint,
        args=(),
        x_scale="auto",
        ftol=0,
        xtol=1e-8,
        gtol=1e-8,
        ctol=1e-8,
        verbose=3,
        maxiter=None,
        options={"initial_multipliers": "least_squares"},
    )
    print(out1["active_mask"])
    out2 = lsq_auglag(
        vecfun,
        x0,
        jac,
        bounds=(-jnp.inf, jnp.inf),
        constraint=constraint,
        args=(),
        x_scale="auto",
        ftol=0,
        xtol=1e-8,
        gtol=1e-8,
        ctol=1e-8,
        verbose=3,
        maxiter=None,
        options={"initial_multipliers": "least_squares", "tr_method": "cho"},
    )

    out3 = minimize(
        fun,
        x0,
        jac=grad,
        hess=hess,
        constraints=constraint,
        method="trust-constr",
        options={"verbose": 3, "maxiter": 1000},
    )
    out4 = fmin_auglag(
        fun,
        x0,
        grad,
        hess="bfgs",
        bounds=(-jnp.inf, jnp.inf),
        constraint=constraint,
        args=(),
        x_scale="auto",
        ftol=0,
        xtol=1e-8,
        gtol=1e-8,
        ctol=1e-8,
        verbose=3,
        maxiter=None,
        options={"initial_multipliers": "least_squares"},
    )

    # mixing fixed and adaptive scales should not change the solution
    # tolerances are looser because with fixed scales this problem can stall at
    # roundoff before reaching tighter ones
    x_scale = np.where(np.arange(n) % 2, 1.0, 0.0)
    out5 = fmin_auglag(
        fun,
        x0,
        grad,
        hess=hess,
        bounds=(-jnp.inf, jnp.inf),
        constraint=constraint,
        args=(),
        x_scale=x_scale,
        ftol=0,
        xtol=1e-8,
        gtol=1e-6,
        ctol=1e-6,
        verbose=3,
        maxiter=None,
        options={"initial_multipliers": "least_squares"},
    )
    out6 = lsq_auglag(
        vecfun,
        x0,
        jac,
        bounds=(-jnp.inf, jnp.inf),
        constraint=constraint,
        args=(),
        x_scale=x_scale,
        ftol=0,
        xtol=1e-8,
        gtol=1e-6,
        ctol=1e-6,
        verbose=3,
        maxiter=None,
        options={"initial_multipliers": "least_squares", "tr_method": "cho"},
    )

    np.testing.assert_allclose(out1["x"], out3["x"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(out2["x"], out3["x"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(out4["x"], out3["x"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(out5["x"], out3["x"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(out6["x"], out3["x"], rtol=1e-4, atol=1e-4)


@pytest.mark.slow
@pytest.mark.regression
@pytest.mark.optimize
def test_constrained_AL_lsq():
    """Tests that the least squares augmented Lagrangian optimizer does something."""
    # Note: This test is known to be sensitive to small numerical differences
    eq = desc.examples.get("SOLOVEV")

    constraints = (
        FixBoundaryR(eq=eq, modes=[0, 0, 0]),  # fix specified major axis position
        FixPressure(eq=eq),  # fix pressure profile
        FixIota(eq),  # linear equality
        FixPsi(eq=eq, bounds=(eq.Psi * 0.99, eq.Psi * 1.01)),  # linear inequality
    )
    # some random constraints to keep the shape from getting wacky
    V = eq.compute("V")["V"]
    Vbounds = (0.95 * V, 1.05 * V)
    AR = eq.compute("R0/a")["R0/a"]
    ARbounds = (0.95 * AR, 1.05 * AR)
    constraints += (
        Volume(eq=eq, bounds=Vbounds),
        AspectRatio(eq=eq, bounds=ARbounds),
        MagneticWell(eq=eq, bounds=(0, jnp.inf)),
        ForceBalance(eq=eq, bounds=(-1e-3, 1e-3), normalize_target=False),
    )
    H = eq.compute(
        "curvature_H_rho",
        grid=LinearGrid(M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP, sym=eq.sym),
    )["curvature_H_rho"]
    obj = ObjectiveFunction(MeanCurvature(eq=eq, target=H))
    ctol = 1e-4
    eq2, result = eq.optimize(
        objective=obj,
        constraints=constraints,
        optimizer="lsq-auglag",
        maxiter=500,
        verbose=3,
        ctol=ctol,
        x_scale="auto",
        copy=True,
        options={"tr_method": "svd"},
    )
    V2 = eq2.compute("V")["V"]
    AR2 = eq2.compute("R0/a")["R0/a"]
    Dwell = constraints[-2].compute_scaled(*constraints[-2].xs(eq2))
    assert (ARbounds[0] - ctol) < AR2 < (ARbounds[1] + ctol)
    assert (Vbounds[0] - ctol) < V2 < (Vbounds[1] + ctol)
    assert (0.99 * eq.Psi - ctol) <= eq2.Psi <= (1.01 * eq.Psi + ctol)
    assert eq2.is_nested()
    np.testing.assert_array_less(-Dwell, ctol)


@pytest.mark.slow
@pytest.mark.regression
@pytest.mark.optimize
def test_constrained_AL_scalar():
    """Tests that the augmented Lagrangian constrained optimizer does something."""
    eq = desc.examples.get("SOLOVEV")

    constraints = (
        FixBoundaryR(eq=eq, modes=[0, 0, 0]),  # fix specified major axis position
        FixBoundaryZ(eq=eq),  # fix Z shape but not R
        FixPressure(eq=eq),  # fix pressure profile
        FixIota(eq=eq),  # fix rotational transform profile
        FixPsi(eq=eq),  # fix total toroidal magnetic flux
    )
    V = eq.compute("V")["V"]
    AR = eq.compute("R0/a")["R0/a"]
    constraints += (
        Volume(eq=eq, target=V),
        AspectRatio(eq=eq, target=AR),
        MagneticWell(eq=eq, bounds=(0, jnp.inf)),
        ForceBalance(eq=eq, bounds=(-1e-3, 1e-3), normalize_target=False),
    )
    # Dummy objective to return 0, we just want a feasible solution.
    obj = ObjectiveFunction(GenericObjective("0", thing=eq))
    ctol = 1e-4
    eq2, result = eq.optimize(
        objective=obj,
        constraints=constraints,
        optimizer="fmin-auglag",
        maxiter=1000,
        verbose=3,
        ctol=ctol,
        x_scale="auto",
        copy=True,
        options={},
    )
    V2 = eq2.compute("V")["V"]
    AR2 = eq2.compute("R0/a")["R0/a"]
    Dwell = constraints[-2].compute_scaled(*constraints[-2].xs(eq2))
    np.testing.assert_allclose(AR, AR2, atol=ctol, rtol=ctol)
    np.testing.assert_allclose(V, V2, atol=ctol, rtol=ctol)
    assert eq2.is_nested()
    np.testing.assert_array_less(-Dwell, ctol)


@pytest.mark.unit
@pytest.mark.optimize
def test_optimize_multiple_things_different_order():
    """Tests that optimizing multiple things works regardless of order of things."""
    # tests fix for GH issue #828
    # optimize a circular surface to be a certain distance from a circular eq

    eq = Equilibrium()
    a_eq = 1  # eq minor radius

    # circular surface
    a = 3
    R0 = 10
    surf = FourierRZToroidalSurface(
        R_lmn=[R0, a],
        Z_lmn=[0.0, -a],
        modes_R=np.array([[0, 0], [1, 0]]),
        modes_Z=np.array([[0, 0], [-1, 0]]),
        sym=True,
        NFP=eq.NFP,
    )
    constraints = (
        FixParameters(eq),  # don't let eq vary
        FixParameters(  # only let the minor radius of the surface vary
            surf, params={"R_lmn": np.array(surf.R_basis.get_idx(M=0, N=0))}
        ),
    )

    target_dist = 1

    grid = LinearGrid(M=10, N=0, NFP=eq.NFP)
    obj = PlasmaVesselDistance(
        surface=surf,
        eq=eq,
        target=target_dist,
        plasma_grid=grid,
        surface_grid=grid,
        surface_fixed=False,
    )
    objective = ObjectiveFunction((obj,))

    optimizer = Optimizer("lsq-exact")

    # ensure it runs when (eq,surf) are passed
    (eq1, surf1), _ = optimizer.optimize(
        (eq, surf), objective, constraints, verbose=3, maxiter=15, copy=True
    )
    # ensure surface changed correctly
    np.testing.assert_allclose(
        surf1.R_lmn[surf1.R_basis.get_idx(M=1, N=0)], a_eq + target_dist
    )
    np.testing.assert_allclose(
        surf1.Z_lmn[surf1.Z_basis.get_idx(M=-1, N=0)], -a_eq - target_dist
    )

    np.testing.assert_allclose(surf1.R_lmn[surf1.R_basis.get_idx(M=0, N=0)], R0)
    # ensure eq did not change
    for key in eq.params_dict.keys():
        np.testing.assert_allclose(eq1.params_dict[key], eq.params_dict[key])

    # fresh start
    constraints = (
        FixParameters(eq),  # don't let eq vary
        FixParameters(  # only let the minor radius of the surface vary
            surf, params={"R_lmn": np.array(surf.R_basis.get_idx(M=0, N=0))}
        ),
    )
    obj = PlasmaVesselDistance(
        surface=surf,
        eq=eq,
        target=target_dist,
        plasma_grid=grid,
        surface_grid=grid,
        surface_fixed=False,
    )
    objective = ObjectiveFunction((obj,))
    # ensure it runs when (surf,eq) are passed which is opposite
    # the order of objective.things
    (surf2, eq2), _ = optimizer.optimize(
        (surf, eq), objective, constraints, verbose=3, maxiter=15, copy=True
    )

    # ensure surface changed correctly
    np.testing.assert_allclose(
        surf2.R_lmn[surf2.R_basis.get_idx(M=1, N=0)], a_eq + target_dist
    )
    np.testing.assert_allclose(
        surf2.Z_lmn[surf2.Z_basis.get_idx(M=-1, N=0)], -a_eq - target_dist
    )
    np.testing.assert_allclose(surf2.R_lmn[surf2.R_basis.get_idx(M=0, N=0)], R0)
    # ensure eq did not change
    for key in eq.params_dict.keys():
        np.testing.assert_allclose(eq2.params_dict[key], eq.params_dict[key])


@pytest.mark.unit
@pytest.mark.optimize
def test_optimize_with_single_constraint():
    """Tests that Optimizer.optimize prints afterwards with a single constraint."""
    eq = Equilibrium()
    optimizer = Optimizer("lsq-exact")
    objectective = ObjectiveFunction(GenericObjective("|B|", eq), use_jit=False)
    constraints = FixParameters(
        eq,
        {
            "R_lmn": True,
            "Z_lmn": True,
            "L_lmn": True,
            "Rb_lmn": True,
            "Zb_lmn": True,
            "p_l": True,
            "c_l": True,
            "Psi": False,  # Psi is not constrained
        },
    )

    # test depends on verbose > 0
    optimizer.optimize(
        eq, objective=objectective, constraints=constraints, verbose=2, maxiter=1
    )


@pytest.mark.slow
@pytest.mark.regression
def test_proximal_jacobian():
    """Test that JVPs and manual concatenation give the same result as full jac."""
    eq = desc.examples.get("HELIOTRON")
    with pytest.warns(UserWarning, match="Reducing radial"):
        eq.change_resolution(1, 1, 1, 2, 2, 2)
    eq1 = eq.copy()
    eq2 = eq.copy()
    eq3 = eq.copy()
    con1 = ObjectiveFunction(ForceBalance(eq1), use_jit=False)
    con2 = ObjectiveFunction(ForceBalance(eq2), use_jit=False)
    con3 = ObjectiveFunction(ForceBalance(eq3), use_jit=False)
    obj1 = ObjectiveFunction(
        (
            QuasisymmetryTripleProduct(eq1, deriv_mode="fwd"),
            AspectRatio(eq1, deriv_mode="fwd"),
            Volume(eq1, deriv_mode="fwd"),
        ),
        deriv_mode="batched",
        use_jit=False,
    )
    with pytest.warns(DeprecationWarning, match="looped"):
        obj2 = ObjectiveFunction(
            (
                QuasisymmetryTripleProduct(eq2, deriv_mode="fwd"),
                AspectRatio(eq2, deriv_mode="fwd"),
                Volume(eq2, deriv_mode="fwd"),
            ),
            deriv_mode="looped",
            use_jit=False,
        )
    obj3 = ObjectiveFunction(
        (
            QuasisymmetryTripleProduct(eq3, deriv_mode="fwd"),
            AspectRatio(eq3, deriv_mode="rev"),
            Volume(eq3, deriv_mode="rev"),
        ),
        deriv_mode="blocked",
        use_jit=False,
    )
    perturb_options = {"order": 1}
    solve_options = {"maxiter": 1}
    prox1 = ProximalProjection(obj1, con1, eq1, perturb_options, solve_options)
    prox2 = ProximalProjection(obj2, con2, eq2, perturb_options, solve_options)
    prox3 = ProximalProjection(obj3, con3, eq3, perturb_options, solve_options)
    prox1.build()
    prox2.build()
    prox3.build()

    x = prox1.x(eq)
    v = np.random.default_rng(1138).random(x.shape)

    # this is basically the old method we're benchmarking against
    xf = con1.x(eq1)
    xg = obj1.x(eq1)
    eq_unfixed_idx = prox1._eq_solve_objective._unfixed_idx
    # nullspace of A @ D, ie the feasible tangents with the D scaling divided out
    eq_Z = (1 / prox1._eq_solve_objective._D)[eq_unfixed_idx, None] * (
        prox1._eq_solve_objective._feasible_tangents[eq_unfixed_idx]
    )
    # for scaled jacobian
    Fx = con1.jac_scaled(xf)
    Gx = obj1.jac_scaled(xg)
    Fxh = Fx[:, eq_unfixed_idx] @ eq_Z
    Gxh = Gx[:, eq_unfixed_idx] @ eq_Z
    Fc = Fx @ prox1._dxdc
    Gc = Gx @ prox1._dxdc
    cutoff = np.finfo(Fxh.dtype).eps * np.max(Fxh.shape)
    uf, sf, vtf = jnp.linalg.svd(Fxh, full_matrices=False)
    sf += sf[-1]  # add a tiny bit of regularization
    sfi = np.where(sf < cutoff * sf[0], 0, 1 / sf)
    Fxh_inv = vtf.T @ (sfi[..., np.newaxis] * uf.T)
    jac_scaled = -Gxh @ (Fxh_inv @ Fc) + Gc
    # for unscaled jacobian
    Fx = con1.jac_unscaled(xf)
    Gx = obj1.jac_unscaled(xg)
    Fxh = Fx[:, eq_unfixed_idx] @ eq_Z
    Gxh = Gx[:, eq_unfixed_idx] @ eq_Z
    Fc = Fx @ prox1._dxdc
    Gc = Gx @ prox1._dxdc
    cutoff = np.finfo(Fxh.dtype).eps * np.max(Fxh.shape)
    uf, sf, vtf = jnp.linalg.svd(Fxh, full_matrices=False)
    sf += sf[-1]  # add a tiny bit of regularization
    sfi = np.where(sf < cutoff * sf[0], 0, 1 / sf)
    Fxh_inv = vtf.T @ (sfi[..., np.newaxis] * uf.T)
    jac_unscaled = -Gxh @ (Fxh_inv @ Fc) + Gc

    jvp0 = jac_scaled @ v
    jvp1 = prox1.jvp_scaled(v, x)
    jvp2 = prox2.jvp_scaled(v, x)
    jvp3 = prox3.jvp_scaled(v, x)

    np.testing.assert_allclose(jvp0, jvp1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jvp0, jvp2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jvp0, jvp3, rtol=1e-12, atol=1e-12)

    jvp0 = jac_unscaled @ v
    jvp1 = prox1.jvp_unscaled(v, x)
    jvp2 = prox2.jvp_unscaled(v, x)
    jvp3 = prox3.jvp_unscaled(v, x)

    np.testing.assert_allclose(jvp0, jvp1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jvp0, jvp2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jvp0, jvp3, rtol=1e-12, atol=1e-12)

    jac1 = prox1.jac_scaled(x)
    jac2 = prox2.jac_scaled(x)
    jac3 = prox3.jac_scaled(x)

    np.testing.assert_allclose(jac_scaled, jac1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jac_scaled, jac2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jac_scaled, jac3, rtol=1e-12, atol=1e-12)

    jac1 = prox1.jac_unscaled(x)
    jac2 = prox2.jac_unscaled(x)
    jac3 = prox3.jac_unscaled(x)

    np.testing.assert_allclose(jac_unscaled, jac1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jac_unscaled, jac2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jac_unscaled, jac3, rtol=1e-12, atol=1e-12)


@pytest.mark.slow
@pytest.mark.regression
def test_proximal_grad():
    """Test that manual VJP gives the same direct VJP for proximal grad."""
    eq = desc.examples.get("HELIOTRON")
    with pytest.warns(UserWarning, match="Reducing radial"):
        eq.change_resolution(1, 1, 1, 2, 2, 2)
    eq1 = eq.copy()
    eq2 = eq.copy()
    eq3 = eq.copy()
    con1 = ObjectiveFunction(ForceBalance(eq1), use_jit=False)
    con2 = ObjectiveFunction(ForceBalance(eq2), use_jit=False)
    con3 = ObjectiveFunction(ForceBalance(eq3), use_jit=False)
    obj1 = ObjectiveFunction(
        (
            QuasisymmetryTripleProduct(eq1, deriv_mode="fwd"),
            AspectRatio(eq1, deriv_mode="fwd"),
            Volume(eq1, deriv_mode="fwd"),
        ),
        deriv_mode="batched",
        use_jit=False,
    )
    with pytest.warns(DeprecationWarning, match="looped"):
        obj2 = ObjectiveFunction(
            (
                QuasisymmetryTripleProduct(eq2, deriv_mode="fwd"),
                AspectRatio(eq2, deriv_mode="fwd"),
                Volume(eq2, deriv_mode="fwd"),
            ),
            deriv_mode="looped",
            use_jit=False,
        )
    obj3 = ObjectiveFunction(
        (
            QuasisymmetryTripleProduct(eq3, deriv_mode="fwd"),
            AspectRatio(eq3, deriv_mode="rev"),
            Volume(eq3, deriv_mode="rev"),
        ),
        deriv_mode="blocked",
        use_jit=False,
    )
    perturb_options = {"order": 1}
    solve_options = {"maxiter": 1}
    prox1 = ProximalProjection(obj1, con1, eq1, perturb_options, solve_options)
    prox2 = ProximalProjection(obj2, con2, eq2, perturb_options, solve_options)
    prox3 = ProximalProjection(obj3, con3, eq3, perturb_options, solve_options)
    prox1.build()
    prox2.build()
    prox3.build()

    # current implementation uses single vjp
    x = prox1.x(eq)
    g1 = prox1.grad(x)
    g2 = prox2.grad(x)
    g3 = prox3.grad(x)

    # old version had multiple jvps and a manual vjp to get the grad
    f1 = jnp.atleast_1d(prox1.compute_scaled_error(x))
    J1 = prox1.jac_scaled_error(x)
    vjp1 = f1.T @ J1

    f2 = jnp.atleast_1d(prox2.compute_scaled_error(x))
    J2 = prox2.jac_scaled_error(x)
    vjp2 = f2.T @ J2

    f3 = jnp.atleast_1d(prox3.compute_scaled_error(x))
    J3 = prox3.jac_scaled_error(x)
    vjp3 = f3.T @ J3

    # check that both methods agree
    np.testing.assert_allclose(g1, vjp1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g2, vjp2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g3, vjp3, rtol=1e-12, atol=1e-12)


@pytest.mark.slow
@pytest.mark.regression
def test_LinearConstraint_jacobian():
    """Test that JVPs and manual concatenation give the same result as full jac."""
    eq = desc.examples.get("HELIOTRON")
    with pytest.warns(UserWarning, match="Reducing radial"):
        eq.change_resolution(1, 1, 1, 2, 2, 2)
    eq1 = eq.copy()
    eq2 = eq.copy()
    eq3 = eq.copy()

    obj1 = ObjectiveFunction(
        ForceBalance(eq1, deriv_mode="auto"), deriv_mode="batched", use_jit=False
    )
    with pytest.warns(DeprecationWarning, match="looped"):
        obj2 = ObjectiveFunction(
            ForceBalance(eq2, deriv_mode="fwd"), deriv_mode="looped", use_jit=False
        )
    obj3 = ObjectiveFunction(
        ForceBalance(eq3, deriv_mode="rev"), deriv_mode="blocked", use_jit=False
    )

    con1 = ObjectiveFunction(get_fixed_boundary_constraints(eq1))
    con2 = ObjectiveFunction(get_fixed_boundary_constraints(eq2))
    con3 = ObjectiveFunction(get_fixed_boundary_constraints(eq3))

    lc1 = LinearConstraintProjection(obj1, con1)
    lc2 = LinearConstraintProjection(obj2, con2)
    lc3 = LinearConstraintProjection(obj3, con3)

    lc1.build()
    lc2.build()
    lc3.build()

    vl = np.random.default_rng(1729).random(lc1._dim_x_reduced)
    vr = np.random.default_rng(1729).random(lc1.dim_f)

    x = obj1.x()
    x_reduced = lc1.x()
    # nullspace of A @ D, ie the feasible tangents with the D scaling divided out
    Z1 = (1 / lc1._D)[lc1._unfixed_idx, None] * lc1._feasible_tangents[lc1._unfixed_idx]
    jac_scaled = obj1.jac_scaled(x)[:, lc1._unfixed_idx] @ Z1
    jac_unscaled = obj1.jac_unscaled(x)[:, lc1._unfixed_idx] @ Z1
    jvp_scaled = jac_scaled @ vl
    jvp_unscaled = jac_unscaled @ vl
    vjp_scaled = jac_scaled.T @ vr
    vjp_unscaled = jac_unscaled.T @ vr

    jac1 = lc1.jac_scaled(x_reduced)
    jac2 = lc2.jac_scaled(x_reduced)
    jac3 = lc3.jac_scaled(x_reduced)

    np.testing.assert_allclose(jac_scaled, jac1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jac_scaled, jac2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jac_scaled, jac3, rtol=1e-12, atol=1e-12)

    jac1 = lc1.jac_unscaled(x_reduced)
    jac2 = lc2.jac_unscaled(x_reduced)
    jac3 = lc3.jac_unscaled(x_reduced)

    np.testing.assert_allclose(jac_unscaled, jac1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jac_unscaled, jac2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jac_unscaled, jac3, rtol=1e-12, atol=1e-12)

    jvp1 = lc1.jvp_scaled(vl, x_reduced)
    jvp2 = lc2.jvp_scaled(vl, x_reduced)
    jvp3 = lc3.jvp_scaled(vl, x_reduced)

    np.testing.assert_allclose(jvp_scaled, jvp1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jvp_scaled, jvp2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jvp_scaled, jvp3, rtol=1e-12, atol=1e-12)

    jvp1 = lc1.jvp_unscaled(vl, x_reduced)
    jvp2 = lc2.jvp_unscaled(vl, x_reduced)
    jvp3 = lc3.jvp_unscaled(vl, x_reduced)

    np.testing.assert_allclose(jvp_unscaled, jvp1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jvp_unscaled, jvp2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(jvp_unscaled, jvp3, rtol=1e-12, atol=1e-12)

    vjp1 = lc1.vjp_scaled(vr, x_reduced)
    vjp2 = lc2.vjp_scaled(vr, x_reduced)
    vjp3 = lc3.vjp_scaled(vr, x_reduced)

    np.testing.assert_allclose(vjp_scaled, vjp1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vjp_scaled, vjp2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vjp_scaled, vjp3, rtol=1e-12, atol=1e-12)

    vjp1 = lc1.vjp_unscaled(vr, x_reduced)
    vjp2 = lc2.vjp_unscaled(vr, x_reduced)
    vjp3 = lc3.vjp_unscaled(vr, x_reduced)

    np.testing.assert_allclose(vjp_unscaled, vjp1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vjp_unscaled, vjp2, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vjp_unscaled, vjp3, rtol=1e-12, atol=1e-12)


@pytest.mark.unit
def test_quad_flux_with_surface_current_field():
    """Test that QuadraticFlux does not throw an error when field has transforms."""
    # this happens because in QuadraticFlux.compute, field.compute_magnetic_field
    # is called. If the field needs transforms to evaluate, then these transforms
    # will be created on the fly if they are not provided, resulting in an error
    # unless jitable=True is passed
    # related to GH issue #1079
    eq = load("./tests/inputs/vacuum_circular_tokamak.h5")
    field = FourierCurrentPotentialField.from_surface(
        eq.surface, Phi_mn=[1, 0], modes_Phi=[[0, 0], [1, 1]], M_Phi=1, N_Phi=1
    )
    obj = ObjectiveFunction(
        QuadraticFlux(
            eq=eq,
            field=field,
            vacuum=True,
            eval_grid=LinearGrid(M=2, N=2, sym=True),
            field_grid=LinearGrid(M=2, N=2),
        ),
    )
    constraints = FixParameters(field, {"I": True, "G": True})
    opt = Optimizer("lsq-exact")
    # this should run without an error
    (field_modular_opt,), result = opt.optimize(
        field, objective=obj, constraints=constraints, maxiter=1, copy=True
    )


@pytest.mark.unit
def test_optimize_coil_currents(DummyCoilSet):
    """Tests optimization takes step sizes proportional to variable scales."""
    eq = desc.examples.get("precise_QH")
    coils = load(load_from=str(DummyCoilSet["output_path_sym"]), file_format="hdf5")
    grid = LinearGrid(rho=1.0, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP, sym=eq.sym)
    current = 2 * np.pi * eq.compute("G", grid=grid)["G"][0] / mu_0
    for coil in coils:
        coil.current = current / coils.num_coils

    objective = ObjectiveFunction(QuadraticFlux(eq=eq, field=coils, vacuum=True))
    constraints = LinkingCurrentConsistency(eq, coils, eq_fixed=True)
    optimizer = Optimizer("lsq-exact")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*\n.*\nIncompatible")
        [coils_opt], _ = optimizer.optimize(
            things=coils,
            objective=objective,
            constraints=constraints,
            verbose=2,
            copy=True,
        )
    # check that on average optimized coil currents changed by more than
    # 15% from initial values
    np.testing.assert_array_less(
        np.asarray(coils.current).mean() * 0.15,
        np.abs(np.asarray(coils_opt.current) - np.asarray(coils.current)).mean(),
    )


@pytest.mark.optimize
@pytest.mark.unit
def test_optimize_three_eq_at_once():
    """Test optimizing 3 equilibria at the same time."""
    # default equilibrium is axisymmetric with R0=10
    eq1 = Equilibrium(M=2, sym=True)
    eq2 = eq1.copy()
    eq3 = Equilibrium(
        M=2,
        sym=True,
        surface=FourierRZToroidalSurface(
            R_lmn=[5, 1], Z_lmn=[-1], modes_R=[[0, 0], [1, 0]], modes_Z=[[-1, 0]]
        ),
    )
    cons = (
        get_fixed_boundary_constraints(eq1)
        + get_fixed_boundary_constraints(eq2)
        + get_fixed_boundary_constraints(eq3)
    )
    for eq in [eq1, eq2, eq3]:
        cons = maybe_add_self_consistency(eq, cons)
    bdryR_cons = get_all_instances(cons, BoundaryRSelfConsistency)
    bdryZ_cons = get_all_instances(cons, BoundaryZSelfConsistency)
    assert len(bdryR_cons) == 3
    assert len(bdryZ_cons) == 3

    obj = ObjectiveFunction((ForceBalance(eq1), ForceBalance(eq2), ForceBalance(eq3)))
    opt = Optimizer("lsq-exact")
    # only check if it works
    [
        eq1,
        eq2,
        eq3,
    ], _ = opt.optimize([eq1, eq2, eq3], objective=obj, constraints=cons, maxiter=2)

    assert eq1.equiv(eq2)
    assert eq3.compute(["R0"])["R0"] < eq1.compute(["R0"])["R0"]


@pytest.mark.optimize
@pytest.mark.unit
def test_optimize_three_coil_at_once():
    """Test optimizing 3 coils at the same time."""
    coilset = MixedCoilSet(
        FourierXYZCoil(), FourierRZCoil(), FourierPlanarCoil(), check_intersection=False
    )
    for c in coilset:
        c.change_resolution(N=1)
    coil1 = coilset
    coil2 = coil1.coils[0].copy()
    coil3 = coilset.coils[2].copy()
    shift0 = coil2.shift
    rotmat0 = coil2.rotmat
    obj = ObjectiveFunction(
        (
            CoilLength(coil1, target=13),
            CoilLength(coil2, target=10),
            CoilLength(coil3, target=10),
        )
    )
    cons = (FixCoilCurrent(coil1), FixCoilCurrent(coil2), FixCoilCurrent(coil3))
    for coil in [coil1, coil2, coil3]:
        cons = maybe_add_self_consistency(coil, cons)
    shift_cons = get_all_instances(cons, FixCurveShift)
    rotation_cons = get_all_instances(cons, FixCurveRotation)
    assert len(shift_cons) == 3
    assert len(rotation_cons) == 3
    # now undo the above and try an optimization to ensure
    # it gets automatically handled correctly
    cons = (FixCoilCurrent(coil1), FixCoilCurrent(coil2), FixCoilCurrent(coil3))
    opt = Optimizer("lsq-exact")
    # only check if it works
    [
        coil1,
        coil2,
        coil3,
    ], _ = opt.optimize(
        [coil1, coil2, coil3],
        objective=obj,
        constraints=cons,
        maxiter=20,
        ftol=0,
        gtol=1e-10,
        xtol=0,
    )

    np.testing.assert_allclose(coil2.shift, shift0)
    np.testing.assert_allclose(coil2.rotmat, rotmat0)
    np.testing.assert_allclose(coil2.compute("length")["length"], 10)

    np.testing.assert_allclose(coil3.shift, shift0)
    np.testing.assert_allclose(coil3.rotmat, rotmat0)
    np.testing.assert_allclose(coil3.compute("length")["length"], 10)
    for c in coil1:
        np.testing.assert_allclose(c.shift, shift0)
        np.testing.assert_allclose(c.rotmat, rotmat0)
        np.testing.assert_allclose(c.compute("length")["length"], 13)


@pytest.mark.unit
@pytest.mark.optimize
def test_ess_scaling_with_proximal():
    """Test exponential spectral scaling (ESS) with ProximalProjection."""
    eq = desc.examples.get("SOLOVEV")
    with pytest.warns(UserWarning, match="Reducing radial"):
        eq.change_resolution(2, 2, 0, 4, 4, 0)

    R_modes = np.vstack(
        (
            [0, 0, 0],
            eq.surface.R_basis.modes[
                np.max(np.abs(eq.surface.R_basis.modes), 1) > 1, :
            ],
        )
    )
    Z_modes = eq.surface.Z_basis.modes[
        np.max(np.abs(eq.surface.Z_basis.modes), 1) > 1, :
    ]
    objective = ObjectiveFunction(
        (
            AspectRatio(eq=eq, target=6),
            Volume(eq=eq, target=100),
        )
    )
    constraints = (
        ForceBalance(eq=eq),  # triggers ProximalProjection
        FixBoundaryR(eq=eq, modes=R_modes),
        FixBoundaryZ(eq=eq, modes=Z_modes),
        FixIota(eq=eq),
        FixPressure(eq=eq),
        FixPsi(eq=eq),
    )
    optimizer = Optimizer("proximal-lsq-exact")
    eq_new, out = optimizer.optimize(
        things=eq,
        objective=objective,
        constraints=constraints,
        x_scale="ess",
        maxiter=3,
        verbose=0,
        copy=True,
        options={
            "perturb_options": {"verbose": 0, "order": 1},
            "solve_options": {
                "verbose": 0,
                "maxiter": 2,
                "x_scale": "ess",
                "options": {"ess_alpha": 2},
            },
        },
    )

    assert out["success"] is not None
    np.testing.assert_allclose(
        eq.pack_params(out["x_scale"][0]), eq.pack_params(eq._get_ess_scale())
    )


@pytest.mark.unit
@pytest.mark.optimize
def test_ess_scaling_without_proximal():
    """Test exponential spectral scaling (ESS) without ProximalProjection."""
    eq = desc.examples.get("SOLOVEV")
    with pytest.warns(UserWarning, match="Reducing radial"):
        eq.change_resolution(2, 2, 0, 4, 4, 0)

    R_modes = np.vstack(
        (
            [0, 0, 0],
            eq.surface.R_basis.modes[
                np.max(np.abs(eq.surface.R_basis.modes), 1) > 1, :
            ],
        )
    )
    Z_modes = eq.surface.Z_basis.modes[
        np.max(np.abs(eq.surface.Z_basis.modes), 1) > 1, :
    ]
    objective = ObjectiveFunction(
        (
            AspectRatio(eq=eq, target=6),
            Volume(eq=eq, target=100),
        )
    )
    constraints = (
        # No ForceBalance, so no ProximalProjection
        FixBoundaryR(eq=eq, modes=R_modes),
        FixBoundaryZ(eq=eq, modes=Z_modes),
        FixIota(eq=eq),
        FixPressure(eq=eq),
        FixPsi(eq=eq),
    )
    optimizer = Optimizer("lsq-exact")
    eq_new, out = optimizer.optimize(
        things=eq,
        objective=objective,
        constraints=constraints,
        x_scale="ess",
        maxiter=3,
        verbose=0,
        copy=True,
    )

    assert out["success"] is not None
    np.testing.assert_allclose(
        eq.pack_params(out["x_scale"][0]), eq.pack_params(eq._get_ess_scale())
    )


@pytest.mark.unit
def test_parse_x_scale(DummyCoilSet):
    """Test for parsing dict/list of scales into single array."""
    eq = Equilibrium()
    coils = load(load_from=str(DummyCoilSet["output_path_sym"]), file_format="hdf5")

    dim_eq = eq.dim_x
    dim_coil = coils.dim_x

    xsc = _parse_x_scale("auto", [eq], {})
    xsc = eq.pack_params(xsc[0])
    assert (xsc == 0).all()

    xsc = _parse_x_scale("auto", [eq, coils], {})
    xsc = np.concatenate([eq.pack_params(xsc[0]), coils.pack_params(xsc[1])])
    assert (xsc == 0).all()

    with pytest.raises(AssertionError):
        _parse_x_scale([1], [eq, coils], {})
    with pytest.raises(AssertionError):
        _parse_x_scale([1, 2], [eq], {})
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError):
            _parse_x_scale(np.ones(dim_eq - 1), [eq], {})
    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError):
            _parse_x_scale([np.ones(dim_eq - 1)], [eq], {})
    with pytest.raises(ValueError):
        _parse_x_scale("foo", [eq], {})
    with pytest.raises(ValueError):
        _parse_x_scale(["foo", "bar"], [eq, coils], {})
    with pytest.raises(ValueError, match="same keys"):
        _parse_x_scale({"R_lmn": 1}, [eq], {})

    # an array should only warn once, however many things it is split between
    with pytest.warns(DeprecationWarning) as record:
        _parse_x_scale(np.ones(dim_eq), [eq], {})
    assert sum(issubclass(w.category, DeprecationWarning) for w in record) == 1

    xsc = _parse_x_scale(1, [eq], {})
    xsc = eq.pack_params(xsc[0])
    assert (xsc == 1).all()
    assert xsc.shape == (dim_eq,)

    xsc = _parse_x_scale(1, [eq, coils], {})
    xsc = [eq.pack_params(xsc[0]), coils.pack_params(xsc[1])]
    assert (xsc[0] == 1).all()
    assert (xsc[1] == 1).all()
    assert xsc[0].shape == (dim_eq,)
    assert xsc[1].shape == (dim_coil,)

    xsc = _parse_x_scale([1, 2], [eq, coils], {})
    xsc = [eq.pack_params(xsc[0]), coils.pack_params(xsc[1])]
    assert xsc[0].shape == (dim_eq,)
    assert xsc[1].shape == (dim_coil,)
    assert (xsc[0] == 1).all()
    assert (xsc[1] == 2).all()

    xsc = _parse_x_scale(eq.params_dict, [eq], {})
    xsc = eq.pack_params(xsc[0])
    assert (xsc == eq.pack_params(eq.params_dict)).all()
    assert xsc.shape == (dim_eq,)

    xsc = _parse_x_scale([1, coils.params_dict], [eq, coils], {})
    xsc = np.concatenate([eq.pack_params(xsc[0]), coils.pack_params(xsc[1])])
    assert (xsc[dim_eq:] == coils.pack_params(coils.params_dict)).all()
    assert (xsc[:dim_eq] == 1).all()
    assert xsc.shape == (dim_eq + dim_coil,)

    xsc = _parse_x_scale([1, "auto"], [eq, coils], {})
    xsc = np.concatenate([eq.pack_params(xsc[0]), coils.pack_params(xsc[1])])
    assert (xsc[dim_eq:] == 0).all()
    assert (xsc[:dim_eq] == 1).all()
    assert xsc.shape == (dim_eq + dim_coil,)

    # different kinds of scaling for different parameters of the same thing, where
    # zeros inside a numeric array mean automatic scaling for just those entries
    Zb_scale = np.full_like(eq.Zb_lmn, 2.0)
    Zb_scale[0] = 0
    spec = {key: 1.0 for key in eq.params_dict}
    spec.update({"R_lmn": "ess", "L_lmn": "auto", "Zb_lmn": Zb_scale})
    xsc = _parse_x_scale([spec], [eq], {})[0]
    np.testing.assert_allclose(xsc["R_lmn"], eq._get_ess_scale()["R_lmn"])
    assert (xsc["L_lmn"] == 0).all()
    np.testing.assert_allclose(xsc["Zb_lmn"], Zb_scale)
    assert (xsc["Rb_lmn"] == 1).all()

    # x_scale is flattened to match nested things, but a spec for a single thing that
    # is itself a list is left alone. Any non-list objects can stand in for things.
    nested = ["a", ("b", "c")]
    assert _flatten_like(["x", ("y", "z")], nested) == ["x", "y", "z"]
    assert _flatten_like([[1, 2], "y"], ["a", "b"]) == [[1, 2], "y"]
    assert _flatten_like(["x", "y", "z"], nested) is None


@pytest.mark.unit
def test_get_ess_scale():  # noqa: C901
    """Test that ESS scale for different objects is computed correctly."""
    alpha = 1.5
    order = 2
    default = 0
    eq = Equilibrium()
    eq.change_resolution(3, 4, 5)

    surf = eq.surface
    axis = eq.axis

    zsurf = ZernikeRZToroidalSection()
    zsurf.change_resolution(3, 4)

    planar_coil = FourierPlanarCoil()
    planar_coil.change_resolution(5)

    xy_coil = FourierXYCoil()
    xy_coil.change_resolution(5)

    xyz_coil = FourierXYZCoil()
    xyz_coil.change_resolution(5)

    rz_coil = FourierRZCoil()
    rz_coil.change_resolution(5)

    eq_scale = eq._get_ess_scale(alpha, order)
    surf_scale = surf._get_ess_scale(alpha, order)
    axis_scale = axis._get_ess_scale(alpha, order)
    zsurf_scale = zsurf._get_ess_scale(alpha, order)
    planar_coil_scale = planar_coil._get_ess_scale(alpha, order)
    xy_coil_scale = xy_coil._get_ess_scale(alpha, order)
    xyz_coil_scale = xyz_coil._get_ess_scale(alpha, order)
    rz_coil_scale = rz_coil._get_ess_scale(alpha, order)

    # FourierRZCoil
    assert rz_coil_scale.keys() == set(rz_coil.optimizable_params)
    np.testing.assert_allclose(
        rz_coil_scale["R_n"],
        np.exp(-alpha * np.linalg.norm(rz_coil.R_basis.modes, axis=1)) / np.exp(-alpha),
    )
    np.testing.assert_allclose(
        rz_coil_scale["Z_n"],
        np.exp(-alpha * np.linalg.norm(rz_coil.Z_basis.modes, axis=1)) / np.exp(-alpha),
    )
    for key in rz_coil_scale.keys():
        if key in ["R_n", "Z_n"]:
            continue
        np.testing.assert_allclose(rz_coil_scale[key], default)

    # FourierPlanarCoil
    assert planar_coil_scale.keys() == set(planar_coil.optimizable_params)
    np.testing.assert_allclose(
        planar_coil_scale["r_n"],
        np.exp(-alpha * np.linalg.norm(planar_coil.r_basis.modes, axis=1))
        / np.exp(-alpha),
    )
    for key in planar_coil_scale.keys():
        if key in ["r_n"]:
            continue
        np.testing.assert_allclose(planar_coil_scale[key], default)

    # FourierXYCoil
    assert xy_coil_scale.keys() == set(xy_coil.optimizable_params)
    np.testing.assert_allclose(
        xy_coil_scale["X_n"],
        np.exp(-alpha * np.linalg.norm(xy_coil.X_basis.modes, axis=1)) / np.exp(-alpha),
    )
    np.testing.assert_allclose(
        xy_coil_scale["Y_n"],
        np.exp(-alpha * np.linalg.norm(xy_coil.Y_basis.modes, axis=1)) / np.exp(-alpha),
    )
    for key in xy_coil_scale.keys():
        if key in ["X_n", "Y_n"]:
            continue
        np.testing.assert_allclose(xy_coil_scale[key], default)

    # FourierXYZCoil
    assert xyz_coil_scale.keys() == set(xyz_coil.optimizable_params)
    np.testing.assert_allclose(
        xyz_coil_scale["X_n"],
        np.exp(-alpha * np.linalg.norm(xyz_coil.X_basis.modes, axis=1))
        / np.exp(-alpha),
    )
    np.testing.assert_allclose(
        xyz_coil_scale["Y_n"],
        np.exp(-alpha * np.linalg.norm(xyz_coil.Y_basis.modes, axis=1))
        / np.exp(-alpha),
    )
    np.testing.assert_allclose(
        xyz_coil_scale["Z_n"],
        np.exp(-alpha * np.linalg.norm(xyz_coil.Z_basis.modes, axis=1))
        / np.exp(-alpha),
    )
    for key in xyz_coil_scale.keys():
        if key in ["X_n", "Y_n", "Z_n"]:
            continue
        np.testing.assert_allclose(xyz_coil_scale[key], default)

    # FourierRZCurve
    assert axis_scale.keys() == set(axis.optimizable_params)
    np.testing.assert_allclose(
        axis_scale["R_n"],
        np.exp(-alpha * np.linalg.norm(axis.R_basis.modes, axis=1)) / np.exp(-alpha),
    )
    np.testing.assert_allclose(
        axis_scale["Z_n"],
        np.exp(-alpha * np.linalg.norm(axis.Z_basis.modes, axis=1)) / np.exp(-alpha),
    )
    for key in axis_scale.keys():
        if key in ["R_n", "Z_n"]:
            continue
        np.testing.assert_allclose(axis_scale[key], default)

    # FourierRZToroidalSurface
    assert surf_scale.keys() == set(surf.optimizable_params)
    np.testing.assert_allclose(
        surf_scale["R_lmn"],
        np.exp(-alpha * np.linalg.norm(surf.R_basis.modes, axis=1)) / np.exp(-alpha),
    )
    np.testing.assert_allclose(
        surf_scale["Z_lmn"],
        np.exp(-alpha * np.linalg.norm(surf.Z_basis.modes, axis=1)) / np.exp(-alpha),
    )
    for key in surf_scale.keys():
        if key in ["R_lmn", "Z_lmn"]:
            continue
        np.testing.assert_allclose(surf_scale[key], default)

    # ZernikeRZToroidalSection
    assert zsurf_scale.keys() == set(zsurf.optimizable_params)
    np.testing.assert_allclose(
        zsurf_scale["R_lmn"],
        np.exp(-alpha * np.linalg.norm(zsurf.R_basis.modes, axis=1)) / np.exp(-alpha),
    )
    np.testing.assert_allclose(
        zsurf_scale["Z_lmn"],
        np.exp(-alpha * np.linalg.norm(zsurf.Z_basis.modes, axis=1)) / np.exp(-alpha),
    )
    for key in zsurf_scale.keys():
        if key in ["R_lmn", "Z_lmn"]:
            continue
        np.testing.assert_allclose(zsurf_scale[key], default)

    # Equilibrium
    assert eq_scale.keys() == set(eq.optimizable_params)
    np.testing.assert_allclose(
        eq_scale["R_lmn"],
        np.exp(-alpha * np.linalg.norm(eq.R_basis.modes, axis=1)) / np.exp(-alpha),
    )
    np.testing.assert_allclose(
        eq_scale["Z_lmn"],
        np.exp(-alpha * np.linalg.norm(eq.Z_basis.modes, axis=1)) / np.exp(-alpha),
    )
    np.testing.assert_allclose(
        eq_scale["L_lmn"],
        np.exp(-alpha * np.linalg.norm(eq.L_basis.modes, axis=1)) / np.exp(-alpha),
    )
    np.testing.assert_allclose(eq_scale["Ra_n"], axis_scale["R_n"])
    np.testing.assert_allclose(eq_scale["Za_n"], axis_scale["Z_n"])
    np.testing.assert_allclose(eq_scale["Rb_lmn"], surf_scale["R_lmn"])
    np.testing.assert_allclose(eq_scale["Zb_lmn"], surf_scale["Z_lmn"])
    for key in eq_scale.keys():
        if key in ["R_lmn", "Z_lmn", "L_lmn", "Rb_lmn", "Zb_lmn", "Ra_n", "Za_n"]:
            continue
        np.testing.assert_allclose(eq_scale[key], default)

    eq2 = eq.copy()
    eq2.surface = FourierCurrentPotentialField.from_surface(eq.surface)
    eq2.surface.change_Phi_resolution(3, 4)
    eq2_scale = eq2._get_ess_scale(alpha, order)
    assert eq2_scale.keys() == set(eq_scale.keys()).union({"I", "G", "Phi_mn"})
    np.testing.assert_allclose(
        eq2_scale["Phi_mn"],
        np.exp(-alpha * np.linalg.norm(eq2.surface.Phi_basis.modes, axis=1))
        / np.exp(-alpha),
    )
    np.testing.assert_allclose(eq2_scale["I"], default)
    np.testing.assert_allclose(eq2_scale["G"], default)


@pytest.mark.unit
def test_linear_constraint_x_scale():
    """Test how x_scale is handled with linear constraints."""
    eq = desc.examples.get("SOLOVEV")
    with pytest.warns(UserWarning, match="Reducing radial"):
        eq.change_resolution(2, 2, 0, 4, 4, 0)
    obj = ObjectiveFunction(ForceBalance(eq=eq))
    constraints = maybe_add_self_consistency(eq, get_fixed_boundary_constraints(eq=eq))
    con = ObjectiveFunction(constraints)

    # a fixed scale can be combined with a pre-built projection, since the
    # projection only normalizes magnitudes
    _, out = Optimizer("lsq-exact").optimize(
        eq, LinearConstraintProjection(obj, con), x_scale="ess", maxiter=1, copy=True
    )
    np.testing.assert_allclose(
        eq.pack_params(out["x_scale"][0]), eq.pack_params(eq._get_ess_scale())
    )
    # the projection's own scale is set separately, and the old name is deprecated
    # given scales are used as is, and zeros use the automatic scale
    xps = np.full(eq.dim_x, 2.0)
    xps[::2] = 0
    lcp = LinearConstraintProjection(obj, con, x_projection_scale=xps)
    lcp.build(verbose=0)
    x0 = np.abs(eq.pack_params(eq.params_dict))
    np.testing.assert_allclose(lcp._D[xps != 0], 2.0)
    np.testing.assert_allclose(lcp._D[xps == 0], np.where(x0 < 1e2, 1, x0)[xps == 0])
    with pytest.warns(FutureWarning, match="renamed to x_projection_scale"):
        lcp = LinearConstraintProjection(obj, con, x_scale=xps)
    assert lcp._x_projection_scale is xps
    with pytest.warns(FutureWarning, match="renamed to x_projection_scale"):
        Optimizer("lsq-exact").optimize(
            eq,
            obj,
            constraints,
            maxiter=1,
            copy=True,
            options={"linear_constraint_options": {"x_scale": "auto"}},
        )

    lcp = LinearConstraintProjection(obj, con)
    lcp.build(verbose=0)
    # nullspace of the scaled constraints, with zero rows for the fixed parameters
    Z = np.asarray(lcp._feasible_tangents) / np.asarray(lcp._D)[:, None]

    def reduced_scale(spec):
        """Scale the optimizer sees for the reduced variables, 0 means adaptive."""
        xsc = eq.pack_params(_parse_x_scale(spec, [eq], {})[0])
        return np.asarray(_project_x_scale_linear(xsc, [eq], lcp)), xsc

    assert (reduced_scale("auto")[0] == 0).all()
    # for fixed scales, each reduced variable gets the average scale of the full
    # variables making it up, weighted by the squared entries of Z
    ess, S = reduced_scale("ess")
    np.testing.assert_allclose(ess, np.diag(Z.T @ np.diag(S) @ Z))
    # a reduced variable is only adaptive if none of the variables that make it up
    # have a fixed scale, which here can only be lambda coefficients
    spec = {key: 2.0 for key in eq.params_dict}
    spec["L_lmn"] = "auto"
    mixed, _ = reduced_scale(spec)
    np.testing.assert_allclose(mixed[mixed != 0], 2.0)
    assert 0 < (mixed == 0).sum() <= eq.L_basis.num_modes
