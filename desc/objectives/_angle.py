"""Poloidal-angle gauge conditions for fixed-boundary equilibrium solves.

DESC solves two force-balance equations (radial and helical) for three unknown
functions R, Z and lambda. In the continuum, any reparametrization
theta -> theta + omega(rho, theta, zeta) with omega = 0 on the boundary leaves the
physical equilibrium unchanged, so the interior poloidal angle is a gauge freedom
that the force residual does not fix. At finite resolution this shows up as
near-null directions of the force-balance Jacobian.

The objectives here add one extra scalar condition per collocation point that
picks a poloidal angle, in the spirit of the angle conditions in SPEC/SPECTRE
(spectral condensation, the "star-like" length constraint, and the Henneberg
interface representation). In the continuum each can be satisfied together with
force balance, so adding it as a least-squares residual next to ForceBalance does
not change the physical solution, only the parametrization.
"""

import numpy as np

from desc.backend import jax, jnp
from desc.grid import Grid, LinearGrid
from desc.transform import Transform

from .normalization import compute_scaling_factors
from .objective_funs import _Objective


def _default_grid(eq, rho_min=0.0):
    nr = max(eq.L_grid, 2)
    rho = np.linspace(0, 1, nr + 1)[1:]
    rho = rho[rho > rho_min]
    return LinearGrid(
        rho=rho, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP, sym=False, axis=False
    )


class StarLikeAngle(_Objective):
    """Star-like poloidal angle: lines of constant theta are rays from the axis.

    Residual at each node (rho > 0):

        f = [(R - R_0) Z_rho - (Z - Z_0) R_rho] / a^2

    where (R_0, Z_0) is the magnetic axis at the same zeta. f = 0 means the radial
    coordinate line through the node points straight at the axis. This is the
    continuum analogue of SPEC's "star-like" poloidal-angle (minimal length)
    constraint between neighbouring interfaces. It involves the radial derivative,
    so it can be satisfied right up to the fixed boundary.
    """

    _scalar = False
    _linear = False
    _units = "(dimensionless)"
    _print_value_fmt = "Star-like angle error: "
    _coordinates = "rtz"

    def __init__(
        self,
        eq,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        grid=None,
        name="star-like angle",
        jac_chunk_size=None,
        deriv_mode="auto",
    ):
        if target is None and bounds is None:
            target = 0
        self._grid = grid
        super().__init__(
            things=eq,
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            name=name,
            jac_chunk_size=jac_chunk_size,
            deriv_mode=deriv_mode,
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays."""
        eq = self.things[0]
        grid = self._grid if self._grid is not None else _default_grid(eq)
        nodes = np.array(grid.nodes)
        ax_nodes = nodes.copy()
        ax_nodes[:, 0] = 0.0
        axgrid = Grid(ax_nodes, sort=False, jitable=True)
        derivs = np.array([[0, 0, 0], [1, 0, 0]])
        self._constants = {
            "tR": Transform(grid, eq.R_basis, derivs=derivs, build=True),
            "tZ": Transform(grid, eq.Z_basis, derivs=derivs, build=True),
            "tRax": Transform(axgrid, eq.R_basis, derivs=0, build=True),
            "tZax": Transform(axgrid, eq.Z_basis, derivs=0, build=True),
        }
        self._dim_f = grid.num_nodes
        self._constants["quad_weights"] = np.ones(self._dim_f)
        if self._normalize:
            self._normalization = compute_scaling_factors(eq)["a"] ** 2
        super().build(use_jit=use_jit, verbose=verbose)

    def compute(self, params, constants=None):
        """Compute star-like angle residual."""
        c = self.constants if constants is None else constants
        R = c["tR"].transform(params["R_lmn"], 0, 0, 0)
        Z = c["tZ"].transform(params["Z_lmn"], 0, 0, 0)
        R_r = c["tR"].transform(params["R_lmn"], 1, 0, 0)
        Z_r = c["tZ"].transform(params["Z_lmn"], 1, 0, 0)
        R0 = c["tRax"].transform(params["R_lmn"])
        Z0 = c["tZax"].transform(params["Z_lmn"])
        return (R - R0) * Z_r - (Z - Z0) * R_r


class SpectralCondensation(_Objective):
    """VMEC/SPEC-style spectral condensation on each flux surface.

    Residual at each node: the tangential gradient of the per-surface spectral
    width  M = sum m^p (R_mn^2 + Z_mn^2) / sum (R_mn^2 + Z_mn^2),

        f = [R_theta (X - M R) + Z_theta (Y - M Z)] / a^2,   X = sum m^p R_mn ...,

    which is the same condition SPEC uses (forces_mod.F90, lforce, IIl). It is
    local to each surface, so on rho = 1 it is fixed by the given boundary
    parametrization; by default it is only applied for rho < rho_max.
    """

    _scalar = False
    _linear = False
    _units = "(dimensionless)"
    _print_value_fmt = "Spectral condensation error: "
    _coordinates = "rtz"

    def __init__(
        self,
        eq,
        p=2,
        rho_max=0.95,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        grid=None,
        name="spectral condensation",
        jac_chunk_size=None,
        deriv_mode="auto",
    ):
        if target is None and bounds is None:
            target = 0
        self._grid = grid
        self._p = p
        self._rho_max = rho_max
        super().__init__(
            things=eq,
            target=target,
            bounds=bounds,
            weight=weight,
            normalize=normalize,
            normalize_target=normalize_target,
            name=name,
            jac_chunk_size=jac_chunk_size,
            deriv_mode=deriv_mode,
        )

    def build(self, use_jit=True, verbose=1):
        """Build constant arrays."""
        eq = self.things[0]
        if self._grid is None:
            nr = max(eq.L_grid, 2)
            rho = np.linspace(0, 1, nr + 1)[1:]
            rho = rho[rho <= self._rho_max]
            grid = LinearGrid(
                rho=rho, M=eq.M_grid, N=eq.N_grid, NFP=eq.NFP, sym=False, axis=False
            )
        else:
            grid = self._grid
        derivs = np.array([[0, 0, 0], [0, 1, 0]])
        self._nrho = grid.num_rho
        self._constants = {
            "tR": Transform(grid, eq.R_basis, derivs=derivs, build=True),
            "tZ": Transform(grid, eq.Z_basis, derivs=derivs, build=True),
            "mpR": np.abs(eq.R_basis.modes[:, 1]) ** self._p,
            "mpZ": np.abs(eq.Z_basis.modes[:, 1]) ** self._p,
            "rho_idx": np.asarray(grid.inverse_rho_idx),
            "rho_cnt": np.bincount(np.asarray(grid.inverse_rho_idx)).astype(float),
        }
        self._dim_f = grid.num_nodes
        self._constants["quad_weights"] = np.ones(self._dim_f)
        if self._normalize:
            self._normalization = compute_scaling_factors(eq)["a"] ** 2
        super().build(use_jit=use_jit, verbose=verbose)

    def compute(self, params, constants=None):
        """Compute spectral condensation residual."""
        c = self.constants if constants is None else constants
        R = c["tR"].transform(params["R_lmn"], 0, 0, 0)
        Z = c["tZ"].transform(params["Z_lmn"], 0, 0, 0)
        R_t = c["tR"].transform(params["R_lmn"], 0, 1, 0)
        Z_t = c["tZ"].transform(params["Z_lmn"], 0, 1, 0)
        X = c["tR"].transform(c["mpR"] * params["R_lmn"], 0, 0, 0)
        Y = c["tZ"].transform(c["mpZ"] * params["Z_lmn"], 0, 0, 0)
        # per-surface sums of squared Fourier coefficients via Parseval:
        # sum_mn f_mn^2 = 2 <f^2> - <f>^2,  sum_mn m^p f_mn^2 = 2 <f X>
        idx = c["rho_idx"]
        cnt = c["rho_cnt"]
        n = cnt.shape[0]

        def avg(f):
            return jax.ops.segment_sum(f, idx, num_segments=n) / cnt

        N = 2 * avg(R * X + Z * Y)
        D = 2 * avg(R * R + Z * Z) - avg(R) ** 2 - avg(Z) ** 2
        M = (N / D)[idx]
        return R_t * (X - M * R) + Z_t * (Y - M * Z)
