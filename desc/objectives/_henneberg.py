"""Henneberg-style poloidal angle condition as a linear constraint on R and Z.

Following Henneberg, Helander & Drevlak (J. Plasma Phys. 87, 2021) and the
``inface_repr="henn"`` surfaces in SPECTRE, a flux surface is written as

    R = R0(phi) + rho(theta, phi) cos(a phi) - zeta_rot(theta, phi) sin(a phi)
    Z = Z0(phi) + rho(theta, phi) sin(a phi) + zeta_rot(theta, phi) cos(a phi)
    zeta_rot = Q(phi) + b(phi) sin(theta - s a phi)

with a = alpha_fac * NFP / 2. The last line leaves no freedom in the poloidal
angle: it fixes theta on each cross-section by the rotated vertical coordinate
zeta_rot = -R sin(a phi) + Z cos(a phi). Since zeta_rot is linear in R and Z,
asking every interior surface to have this form is a linear constraint on
(R_lmn, Z_lmn), and can be used as an exact constraint in ``eq.solve``.

DESC's theta runs the opposite way to SPECTRE's, so the default handedness is
``s = -1`` (checked on HELIOTRON and W7-X, whose boundaries satisfy the form
with alpha_fac = 1, s = -1).
"""

import numpy as np

from desc.backend import jnp
from desc.grid import LinearGrid
from desc.utils import setdefault

from .linear_objectives import _FixedObjective
from .normalization import compute_scaling_factors


def henneberg_rows(
    eq, alpha_fac=1, handedness=-1, nrho=None, ntheta=None, nzeta=None, tol=1e-8
):
    """Orthonormal rows C of the interior Henneberg angle condition C @ [R, Z] = 0.

    Rows are evaluated on interior surfaces, with the part acting on
    span{1, sin(theta - s a phi)} removed at each (rho, phi), and made orthogonal to
    the boundary coefficients so they never conflict with a fixed boundary.

    Parameters
    ----------
    eq : Equilibrium
        Equilibrium whose R and Z bases define the columns.
    alpha_fac : int
        Rotation rate of the cross-section in units of NFP/2.
    handedness : {1, -1}
        Sign s in sin(theta - s a phi). -1 for DESC's poloidal angle convention.
    nrho, ntheta, nzeta : int, optional
        Collocation sizes. Default L+2, 4M+8, 4N+8 (+ room for the rotation).
    tol : float
        Relative singular value cutoff.

    Returns
    -------
    C : ndarray, shape (k, R_basis.num_modes + Z_basis.num_modes)
    info : dict
        ``rank_raw``, ``rank`` and ``nbnd`` (rank of boundary row space removed).

    """
    NFP = eq.NFP
    alpha = 0.5 * NFP * alpha_fac
    nrho = setdefault(nrho, eq.L + 2)
    ntheta = setdefault(ntheta, 4 * eq.M + 8)
    nzeta = setdefault(nzeta, 4 * eq.N + 4 * int(np.ceil(abs(alpha) / NFP)) + 8)
    rho = (np.arange(nrho) + 0.5) / nrho
    th = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    phis = np.linspace(0, 2 * np.pi / NFP, nzeta, endpoint=False)
    g = LinearGrid(rho=rho, theta=th, zeta=phis, NFP=NFP)
    BR = np.asarray(eq.R_basis.evaluate(g.nodes))
    BZ = np.asarray(eq.Z_basis.evaluate(g.nodes))
    ph = np.asarray(g.nodes[:, 2])
    rows = np.hstack(
        [-np.sin(alpha * ph)[:, None] * BR, np.cos(alpha * ph)[:, None] * BZ]
    ).reshape(nzeta, nrho, ntheta, -1)
    out = []
    for j, p in enumerate(phis):
        Bm = np.stack([np.ones(ntheta), np.sin(th - handedness * alpha * p)], 1)
        Bm, _ = np.linalg.qr(Bm)
        P = np.eye(ntheta) - Bm @ Bm.T
        for i in range(nrho):
            out.append(P @ rows[j, i])
    C = np.concatenate(out, 0)
    _, s, vt = np.linalg.svd(C, full_matrices=False)
    V = vt[s > tol * s[0]]
    # remove the boundary (rho=1) row space so the rows never conflict with it
    gb = LinearGrid(rho=1.0, theta=th, zeta=phis, NFP=NFP)
    bR = np.asarray(eq.R_basis.evaluate(gb.nodes))
    bZ = np.asarray(eq.Z_basis.evaluate(gb.nodes))
    Bb = np.block(
        [
            [bR, np.zeros((bR.shape[0], bZ.shape[1]))],
            [np.zeros((bZ.shape[0], bR.shape[1])), bZ],
        ]
    )
    _, sb, vbt = np.linalg.svd(Bb, full_matrices=False)
    Qb = vbt[sb > 1e-10 * sb[0]]
    V = V - (V @ Qb.T) @ Qb
    _, s2, vt2 = np.linalg.svd(V, full_matrices=False)
    keep = s2 > 1e-6
    info = dict(
        rank_raw=int((s > tol * s[0]).sum()), rank=int(keep.sum()), nbnd=len(Qb)
    )
    return vt2[keep], info


class HennebergAngle(_FixedObjective):
    """Henneberg-style poloidal angle on every interior flux surface.

    Exact linear constraint C @ [R_lmn, Z_lmn] = 0 (see ``henneberg_rows``) that
    removes the poloidal angle relabeling freedom inside the plasma by asking each
    surface to be of Henneberg's form, as in SPECTRE's ``"henn"`` surfaces. Pass it
    in ``constraints`` of ``eq.solve``. The boundary should already be in Henneberg
    form (see ``devtools/angle_gauge/henneberg.py`` to convert one); otherwise
    surfaces near the edge cannot satisfy it.

    Note the Henneberg angle couples theta and phi, so an equilibrium typically
    needs more toroidal modes to be represented in it than in DESC's usual angle.

    Parameters
    ----------
    eq : Equilibrium
        Equilibrium that will be optimized to satisfy the Objective.
    alpha_fac : int
        Rotation rate of the cross-section in units of NFP/2. Default 1.
    handedness : {1, -1}
        Sign in sin(theta - s a phi). Default -1 (DESC's theta convention).
    target, bounds, weight, normalize, normalize_target, name
        As for other objectives. Target defaults to 0.
    nrho, ntheta, nzeta : int, optional
        Collocation sizes used to build the rows.

    """

    _fixed = False
    _units = "(m)"
    _print_value_fmt = "Henneberg angle error: "

    def __init__(
        self,
        eq,
        alpha_fac=1,
        handedness=-1,
        target=None,
        bounds=None,
        weight=1,
        normalize=True,
        normalize_target=True,
        nrho=None,
        ntheta=None,
        nzeta=None,
        name="Henneberg angle",
    ):
        self._alpha_fac = alpha_fac
        self._handedness = handedness
        self._grid_sizes = (nrho, ntheta, nzeta)
        self._target_from_user = setdefault(bounds, target)
        super().__init__(
            things=eq,
            target=target,
            bounds=bounds,
            weight=weight,
            name=name,
            normalize=normalize,
            normalize_target=normalize_target,
        )

    def build(self, use_jit=False, verbose=1):
        """Build constant arrays."""
        eq = self.things[0]
        nrho, ntheta, nzeta = self._grid_sizes
        C, info = henneberg_rows(
            eq, self._alpha_fac, self._handedness, nrho, ntheta, nzeta
        )
        self._info = info
        nR = eq.R_basis.num_modes
        self._A = C
        self._AR = C[:, :nR]
        self._AZ = C[:, nR:]
        self._dim_f = C.shape[0]
        self.target, self.bounds = self._parse_target_from_user(
            self._target_from_user,
            np.zeros(self._dim_f),
            None,
            np.arange(self._dim_f),
        )
        if self._normalize:
            self._normalization = compute_scaling_factors(eq)["a"]
        super().build(use_jit=use_jit, verbose=verbose)

    def compute(self, params, constants=None):
        """Compute Henneberg angle residuals C @ [R_lmn, Z_lmn]."""
        return jnp.dot(self._AR, params["R_lmn"]) + jnp.dot(self._AZ, params["Z_lmn"])
