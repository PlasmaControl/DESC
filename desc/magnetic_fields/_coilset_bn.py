"""Fast normal field B·n of a CoilSet and its exact Jacobian wrt the coil parameters.

Ported from the structure of XCoil (Gil & Kaptanoglu 2026, github.com/PedroFranciscoGil/XCoil,
``xcoil/field/mixed.py``), adapted to DESC's generic coil parameterizations.

Why this is fast
----------------
DESC's default Jacobian of a Biot-Savart objective is forward-mode AD of the whole objective
with the identity as tangents: every one of the ``n = C * dim_c`` columns re-runs the
Biot-Savart sum over *all* coils, so one Jacobian costs ``n x`` (one field evaluation), i.e.
``O(C^2)`` in the number of coils. But ``B = sum_c B_c(p_c)`` is a sum over coils, so column
block ``c`` only depends on coil ``c``. Here the Jacobian is assembled per coil:

1. Coil geometry and its parameter derivatives on the quadrature points,
   ``gamma_ck, t_ck = x_s ds, I_c`` and ``d(gamma, t, I)/dp_c``, by ``jax.jacfwd`` of the coil's
   own compute function (cheap: only ``Q`` points, independent of the evaluation grid, works
   for every DESC curve type).
2. The tangent-independent partials of B·n wrt each source point and tangent, in closed form::

       u = nu . (t x D) ,  D = y - gamma
       d(B.n)/dt     = (D x nu) / |D|^3
       d(B.n)/dgamma = -(nu x t) / |D|^3 + 3 u D / |D|^5

   computed once in one fused, component-wise reduction (no ``(..., 3)`` cross products, one
   ``rsqrt``), chunked over evaluation points.
3. Symmetry folding: a symmetry copy ``j`` of base coil ``c`` is ``gamma_j = M_j gamma_c`` with
   ``M_j`` a proper rotation and current ``s_j I_c``, so its contribution equals that of the base
   coil at the rotated point ``y = M_j^T x`` with folded normal ``nu = s_j M_j^T n``. All copies are
   summed in the base coil's frame and no per-copy tensor is stored.
4. One contraction ``J_c = sum_k G_ck . dgamma_ck/dp_c + Gt_ck . dt_ck/dp_c`` per coil.

The cost of the Jacobian is a few field evaluations plus a small dense contraction, ``O(C)``.
"""

import numpy as np

from functools import partial

from desc.backend import jax, jit, jnp
from desc.batching import batch_map
from desc.utils import reflection_matrix

MU0_4PI = 1e-7


def _rot_z(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def coilset_copy_tables(coilset):
    """Copy rotations M (ncopy, 3, 3) and current signs s (ncopy,) of a CoilSet.

    Matches ``CoilSet._compute_position`` / ``_all_currents``: physical coil = M_j @ base coil,
    physical current = s_j * base current. The stellarator-symmetric copy is the composition of
    two reflections (a proper rotation) with reversed current.
    """
    NFP = int(coilset.NFP)
    Ms, ss = [], []
    flips = [False, True] if coilset.sym else [False]
    if coilset.sym:
        normal = np.array([-np.sin(np.pi / NFP), np.cos(np.pi / NFP), 0.0])
        F = np.asarray(reflection_matrix([0, 0, 1])) @ np.asarray(
            reflection_matrix(normal)
        )
    for k in range(NFP):
        Rk = _rot_z(2 * np.pi * k / NFP)
        for flip in flips:
            Ms.append(Rk @ F if flip else Rk)
            ss.append(-1.0 if flip else 1.0)
    return np.stack(Ms), np.array(ss)


def is_fast_coilset(field):
    """Whether ``field`` is a CoilSet this module can handle (uniform coils with quadrature)."""
    from desc.coils import CoilSet, MixedCoilSet, SplineXYZCoil

    if not isinstance(field, CoilSet) or isinstance(field, MixedCoilSet):
        return False
    if isinstance(field[0], SplineXYZCoil):  # Hanson-Hirshman segments, not quadrature
        return False
    dims = {c.dim_x for c in field}
    return len(dims) == 1 and all(type(c) is type(field[0]) for c in field)


def make_coil_geometry(coilset, source_grid):
    """Return geom(p_flat) -> (gamma (Q,3), t (Q,3), I ()) for one coil of ``coilset``.

    ``p_flat`` is one coil's parameters in DESC's packing order; ``t = x_s * ds``.
    """
    coil0 = coilset[0]
    from desc.compute import get_transforms
    from desc.compute.utils import _compute as compute_fun
    from desc.utils import rpz2xyz, rpz2xyz_vec
    from desc.grid import LinearGrid

    if source_grid is None:
        NFP = getattr(coil0, "NFP", 1)
        source_grid = LinearGrid(N=2 * coil0.N * NFP + 5)
    names = ["x", "x_s", "ds"]
    transforms = get_transforms(names, obj=coil0, grid=source_grid)

    def geom(p_flat):
        params = coil0.unpack_params(p_flat)
        current = params.pop("current")
        data = compute_fun(
            coil0, names, params=params, transforms=transforms, profiles={}
        )
        x_s = rpz2xyz_vec(data["x_s"], phi=data["x"][:, 1])
        x = rpz2xyz(data["x"])
        return x, x_s * data["ds"][:, None], jnp.squeeze(current)

    return geom


def _partials_block(y, nu, g, t, I):
    """Fused partials for a block of evaluation points (base-coil frame, copies on an axis).

    y, nu : (s, j, 3) folded evaluation points / normals (j = symmetry copy)
    g, t  : (c, k, 3) base coil points / tangents;  I : (c,)
    Returns r1 (s, c) unit-current B.n per coil, Gg, Gt (s, c, k, 3) partials (unit current).
    """
    yx, yy, yz = (a[:, None, None, :] for a in (y[..., 0], y[..., 1], y[..., 2]))
    nx, ny, nz = (a[:, None, None, :] for a in (nu[..., 0], nu[..., 1], nu[..., 2]))
    gx, gy, gz = (a[None, :, :, None] for a in (g[..., 0], g[..., 1], g[..., 2]))
    hx, hy, hz = (a[None, :, :, None] for a in (t[..., 0], t[..., 1], t[..., 2]))
    dx, dy, dz = yx - gx, yy - gy, yz - gz  # (s, c, k, j)
    ir = jax.lax.rsqrt(dx * dx + dy * dy + dz * dz)
    ir3 = ir * ir * ir
    u = nx * (hy * dz - hz * dy) + ny * (hz * dx - hx * dz) + nz * (hx * dy - hy * dx)
    t3 = ir3
    t5 = 3.0 * u * ir3 * ir * ir
    r1 = jnp.sum(t3 * u, axis=(2, 3))
    sj = lambda e: jnp.sum(e, axis=-1)  # sum over symmetry copies
    Gg = jnp.stack(
        [
            sj(-t3 * (ny * hz - nz * hy) + t5 * dx),
            sj(-t3 * (nz * hx - nx * hz) + t5 * dy),
            sj(-t3 * (nx * hy - ny * hx) + t5 * dz),
        ],
        -1,
    )
    Gt = jnp.stack(
        [
            sj(t3 * (dy * nz - dz * ny)),
            sj(t3 * (dz * nx - dx * nz)),
            sj(t3 * (dx * ny - dy * nx)),
        ],
        -1,
    )
    return r1, Gg, Gt


def _bn_block(y, nu, g, t, I):
    """Fused B.n (unit mu0/4pi) for a block of evaluation points: (s,)."""
    yx, yy, yz = (a[:, None, None, :] for a in (y[..., 0], y[..., 1], y[..., 2]))
    nx, ny, nz = (a[:, None, None, :] for a in (nu[..., 0], nu[..., 1], nu[..., 2]))
    gx, gy, gz = (a[None, :, :, None] for a in (g[..., 0], g[..., 1], g[..., 2]))
    hx, hy, hz = (a[None, :, :, None] for a in (t[..., 0], t[..., 1], t[..., 2]))
    dx, dy, dz = yx - gx, yy - gy, yz - gz
    ir = jax.lax.rsqrt(dx * dx + dy * dy + dz * dz)
    u = nx * (hy * dz - hz * dy) + ny * (hz * dx - hx * dz) + nz * (hx * dy - hy * dx)
    return jnp.sum(jnp.sum(u * ir * ir * ir, axis=(2, 3)) * I[None, :], axis=1)


def _fold(X, n, M, s):
    """Evaluation points and normals in the base-coil frame of every copy: (S, j, 3)."""
    y = jnp.einsum("jba,sb->sja", M, X)  # M_j^T x
    nu = jnp.einsum("jba,sb->sja", M, n) * s[None, :, None]
    return y, nu


def _chunk(S, C, Q, ncopy, chunk_size):
    if chunk_size is not None:
        return chunk_size
    budget = 1 << 24  # pair terms per fused block (bounds memory)
    return int(max(1, min(S, budget // max(1, C * Q * ncopy))))


@partial(jit, static_argnames=["geom_fun", "chunk_size"])
def coilset_bn(geom_fun, p, X, n, M, s, chunk_size=None):
    """B.n (T) at points X (S,3) with unit normals n (S,3); p (C, dim_c) coil parameters."""
    g, t, I = jax.vmap(geom_fun)(p)
    y, nu = _fold(X, n, M, s)
    cs = _chunk(X.shape[0], g.shape[0], g.shape[1], M.shape[0], chunk_size)
    bn = batch_map(lambda a: _bn_block(a[0], a[1], g, t, I), (y, nu), cs)
    return MU0_4PI * bn


@partial(jit, static_argnames=["geom_fun", "chunk_size"])
def coilset_bn_and_jac(geom_fun, p, X, n, M, s, chunk_size=None):
    """B.n (S,) and d(B.n)/dp (S, C*dim_c) in DESC's packing order of the CoilSet params."""
    C, dim_c = p.shape
    g, t, I = jax.vmap(geom_fun)(p)
    dg, dt, dI = jax.vmap(jax.jacfwd(geom_fun))(p)  # (C,Q,3,d), (C,Q,3,d), (C,d)
    y, nu = _fold(X, n, M, s)
    cs = _chunk(X.shape[0], C, g.shape[1], M.shape[0], chunk_size)
    r1, Gg, Gt = batch_map(lambda a: _partials_block(a[0], a[1], g, t, I), (y, nu), cs)
    # per-coil batched matmul (c, s, 6k) @ (c, 6k, d): one BLAS call, no einsum transposes
    S, Q = X.shape[0], g.shape[1]
    A = jnp.concatenate([Gg, Gt], -1).transpose(1, 0, 2, 3).reshape(C, S, 6 * Q)
    B = jnp.concatenate([dg, dt], 2).reshape(C, 6 * Q, dim_c)
    J = jnp.matmul(A, B).transpose(1, 0, 2)  # (s, c, d)
    J = J * I[None, :, None] + r1[:, :, None] * dI[None]
    bn = r1 @ I
    return MU0_4PI * bn, MU0_4PI * J.reshape(S, C * dim_c)
