"""Force balance Jacobian of a B-spline equilibrium from the chain rule.

The force balance residual at a collocation node is a function of

* the values at that node of R, Z, lambda and their derivatives up to second order
  (the "fields", one transform of R_lmn, Z_lmn or L_lmn each), and
* a few flux surface quantities (iota and its radial derivative when the current is
  prescribed), which are integrals of the fields over the node's flux surface.

With a ``BSplineDoubleFourierBasis`` every basis function is a product
``radial(rho) * poloidal(theta) * toroidal(zeta)``, and ``BSplineStructure`` colors
the reduced variables so that each group of structurally orthogonal variables
(color) moves one Fourier mode (m, n) of one of R_lmn, Z_lmn, L_lmn. The derivative
of a field with respect to a color at a node is then

    radial part (one value per flux surface and color)
    * poloidal part (one value per theta and color)
    * toroidal part (one value per zeta and color),

and the compressed Jacobian is

    J[r, c] = sum_k df_r/dfield_k * dfield_k/dc
              + sum_q df_r/dsurf_q * sum_(nodes s of the surface of r) dsurf_q/dfield_k(s)
                * dfield_k(s)/dc

The pointwise partial derivatives df/dfield and df/dsurf take one forward mode pass
per field (about 30 in all), and dsurf/dfield one reverse pass per surface quantity,
instead of one forward pass per color (thousands). The rest is elementwise
arithmetic on (nodes, colors) arrays.
"""

import warnings

import jax
import numpy as np

from desc.backend import jit, jnp

# colors per chunk in the factored Jacobian
_CHUNK = 64

_PARAMS = {
    "R_lmn": ("R", "R_basis"),
    "Z_lmn": ("Z", "Z_basis"),
    "L_lmn": ("L", "L_basis"),
}
_PARAM_NAME = "desc.equilibrium.equilibrium.Equilibrium"


def _closure(keys, index):
    seen, stack = set(), list(keys)
    while stack:
        k = stack.pop()
        if k in seen:
            continue
        seen.add(k)
        stack += index[k]["dependencies"]["data"]
    return seen


class FactoredJacobian:
    """Compressed force balance Jacobian from pointwise partials and basis factors.

    Parameters
    ----------
    objective : ObjectiveFunction
        Built objective with a single ``ForceBalance`` of a B-spline Equilibrium.
    structure : BSplineStructure
        Structure whose colors are grouped by (parameter, m, n).
    tangents : ndarray, shape(dim_x, dim_x_reduced)
        Feasible directions of the linear constraints.
    compressed_tangents : ndarray, shape(dim_x, num_colors)
        Sum of the feasible directions of each color.

    """

    def __init__(self, objective, structure, tangents, compressed_tangents):
        from desc.compute import data_index
        from desc.objectives import ForceBalance

        assert len(objective.objectives) == 1
        obj = objective.objectives[0]
        assert type(obj) is ForceBalance
        assert obj.bounds is None and obj._loss_function is None
        assert np.all(np.asarray(obj.target) == 0)
        eq = objective.things[0]
        index = data_index[_PARAM_NAME]
        consts = obj._constants
        grid = consts["transforms"]["grid"]
        n = grid.num_nodes
        assert obj.dim_f == 2 * n

        # fields: keys computed by one transform of one radially local parameter
        keys = _closure(obj._data_keys, index)
        fields = {}
        for k in keys:
            deps = index[k]["dependencies"]
            local = set(deps["params"]) & set(_PARAMS)
            if not local:
                continue
            assert len(local) == 1 and not deps["data"], k
            (pname,) = local
            tr = deps["transforms"]
            assert (
                list(tr) == [_PARAMS[pname][0]] and len(tr[_PARAMS[pname][0]]) == 1
            ), k
            fields[k] = (pname, tuple(int(d) for d in tr[_PARAMS[pname][0]][0]))
        assert fields

        memo = {}

        def depends(k):
            if k not in memo:
                memo[k] = False
                memo[k] = k in fields or any(
                    depends(d) for d in index[k]["dependencies"]["data"]
                )
            return memo[k]

        # flux surface quantities that the pointwise part reads directly
        surf_all = set()
        for k in keys:
            if k in fields or not depends(k):
                continue
            coords = index[k]["coordinates"]
            assert coords in ("rtz", "r"), (k, coords)
            if coords == "r":
                surf_all.add(k)
        users = set(obj._data_keys) | {
            k for k in keys if index[k]["coordinates"] == "rtz" and k not in fields
        }
        surf = sorted(
            q
            for q in surf_all
            if q in obj._data_keys
            or any(q in index[u]["dependencies"]["data"] for u in users)
        )
        self.field_keys = sorted(fields)
        self.surf_keys = surf

        # node -> flux surface, theta, zeta
        rho = np.asarray(grid.nodes[:, 0])
        rho_u, surf_idx = np.unique(rho, return_inverse=True)
        th_u, th_idx = np.unique(np.asarray(grid.nodes[:, 1]), return_inverse=True)
        ze_u, ze_idx = np.unique(np.asarray(grid.nodes[:, 2]), return_inverse=True)
        nsurf = rho_u.size
        counts = np.bincount(surf_idx, minlength=nsurf)

        # radial interval of every surface (same rule as BSplineStructure)
        knots = eq.R_basis.knots
        elem = np.clip(
            np.searchsorted(knots, rho_u, side="right") - 1, 0, eq.R_basis.L - 1
        )

        Tc = np.asarray(compressed_tangents)
        colmap = structure.colmap  # (L, num_colors)
        xkeys = list(eq.x_idx)
        T = np.asarray(tangents)
        groups = []
        for pname, (_, bname) in _PARAMS.items():
            pi = xkeys.index(pname)
            cols = np.nonzero(structure.color_group[:, 0] == pi)[0]
            if not cols.size:
                continue
            basis = getattr(eq, bname)
            idx = np.asarray(eq.x_idx[pname])
            m_c = structure.color_group[cols, 1]
            n_c = structure.color_group[cols, 2]
            ks = [k for k in self.field_keys if fields[k][0] == pname]
            ders = sorted({fields[k][1] for k in ks})
            drs = sorted({d[0] for d in ders})
            dts = sorted({d[1] for d in ders})
            dzs = sorted({d[2] for d in ders})
            # radial factor: sum over the coefficients of the color's variable in
            # each interval, which all belong to the color's Fourier mode
            var = colmap[elem][:, cols]  # (nsurf, ncols) variable of each color
            valid = var >= 0
            TP = T[idx]  # (num_modes, num_vars)
            rad = {}
            for dr in drs:
                R = np.asarray(
                    basis.radial(rho_u, basis.modes[:, 0], basis.modes[:, 1], dr=dr)
                )  # (nsurf, num_modes)
                RT = R @ TP  # (nsurf, num_vars)
                vals = np.take_along_axis(RT, np.where(valid, var, 0), axis=1)
                rad[dr] = jnp.asarray(np.where(valid, vals, 0.0))
            from desc.basis import fourier

            pol = {
                dt: jnp.asarray(fourier(th_u[:, None], m_c[None, :], 1, dt))
                for dt in dts
            }
            tor = {
                dz: jnp.asarray(fourier(ze_u[:, None], n_c[None, :], eq.NFP, dz))
                for dz in dzs
            }
            groups.append(
                dict(
                    cols=cols,
                    keys=ks,
                    ders=[fields[k][1] for k in ks],
                    rad=rad,
                    pol=pol,
                    tor=tor,
                )
            )
        self.groups = groups
        self.factored_cols = np.concatenate([g["cols"] for g in groups])
        self.mixed_cols = np.nonzero(structure.color_group[:, 0] < 0)[0]
        self.num_colors = structure.num_colors
        self._objective = objective
        self._obj = obj
        self._n = n
        self._nsurf = nsurf
        self._surf_idx = jnp.asarray(surf_idx)
        self._th_idx = jnp.asarray(th_idx)
        self._ze_idx = jnp.asarray(ze_idx)
        self._inv_count = jnp.asarray(1.0 / counts[surf_idx])
        self._Tc_mixed = jnp.asarray(Tc[:, self.mixed_cols])
        from ._bspline_structure import _ops

        self._local_index = _ops(structure)["local_index"]
        self._build_fun()

    def _build_fun(self):  # noqa: C901
        from desc.compute import compute as compute_fun

        obj = self._obj
        objective = self._objective
        names = list(obj._data_keys)
        fkeys, skeys = self.field_keys, self.surf_keys
        n, nsurf = self._n, self._nsurf
        meta = [
            dict(keys=g["keys"], ders=g["ders"], nc=g["cols"].size) for g in self.groups
        ]
        order = np.argsort(np.concatenate([self.factored_cols, self.mixed_cols]))
        # gather straight into the per-interval layout of CompressedJacobian, so
        # the (rows, colors) array is not copied into column order first
        loc_idx, rmax, amax = self._local_index
        loc_idx = [(rows, order[act]) for rows, act in loc_idx]
        has_mixed = self.mixed_cols.size > 0
        # tables are passed as arguments, so that XLA does not constant fold the
        # (nodes, colors) products of the basis factors at compile time
        cs = _CHUNK

        def chunked(a):
            # (rows, nc) -> (nchunk, rows, cs), zero padded
            a = jnp.asarray(a)
            nck = -(-a.shape[1] // cs)
            a = jnp.pad(a, ((0, 0), (0, nck * cs - a.shape[1])))
            return a.reshape(a.shape[0], nck, cs).transpose(1, 0, 2)

        self._tables = dict(
            surf_idx=self._surf_idx,
            th_idx=self._th_idx,
            ze_idx=self._ze_idx,
            inv_count=self._inv_count,
            Tc_mixed=self._Tc_mixed,
            groups=[
                {
                    t: {d: chunked(a) for d, a in g[t].items()}
                    for t in ("rad", "pol", "tor")
                }
                for g in self.groups
            ],
        )

        def residual(data):
            fr = data["F_rho"] * data["|grad(rho)|"] * data["sqrt(g)"]
            fb = data["F_helical"] * data["|e^helical*sqrt(g)|"]
            return jnp.concatenate([fr, fb])

        def fun(x, constants, tables):
            surf_idx, th_idx = tables["surf_idx"], tables["th_idx"]
            ze_idx, inv_count = tables["ze_idx"], tables["inv_count"]
            params = objective.unpack_state(x)[0][0]
            transforms, profiles = constants["transforms"], constants["profiles"]
            scale = constants["quad_weights"] * obj.weight / obj.normalization

            def comp(keys, data=None):
                return compute_fun(
                    _PARAM_NAME,
                    keys,
                    params=params,
                    transforms=transforms,
                    profiles=profiles,
                    data=data,
                )

            X = comp(fkeys)
            X = {k: X[k] for k in fkeys}

            def surf_of(Xv):
                out = comp(skeys, data=dict(Xv))
                return {q: out[q] for q in skeys}

            S = surf_of(X) if skeys else {}

            def point(Xv, Sv):
                return residual(comp(names, data={**Xv, **Sv}))

            # pointwise partials: one forward pass per field / surface quantity
            _, lin = jax.linearize(point, X, S)
            zx = {k: jnp.zeros(n) for k in fkeys}
            zs = {q: jnp.zeros(n) for q in skeys}

            def onehot_x(i):
                return {
                    k: jnp.where(j == i, 1.0, 0.0) * jnp.ones(n)
                    for j, k in enumerate(fkeys)
                }

            A = jax.vmap(lambda i: lin(onehot_x(i), zs))(jnp.arange(len(fkeys)))
            A = A * scale  # (K, 2n)
            if skeys:

                def onehot_s(i):
                    return {
                        q: jnp.where(j == i, 1.0, 0.0) * jnp.ones(n)
                        for j, q in enumerate(skeys)
                    }

                B = jax.vmap(lambda i: lin(zx, onehot_s(i)))(jnp.arange(len(skeys)))
                B = B * scale  # (Q, 2n)
                _, vjp = jax.vjp(surf_of, X)
                W = [vjp({p: inv_count * (p == q) for p in skeys})[0] for q in skeys]
            kpos = {k: i for i, k in enumerate(fkeys)}

            blocks = []
            for g, tab in zip(meta, tables["groups"]):
                nc = g["nc"]

                # one chunk of colors at a time: the (nodes, colors) products of
                # all fields of a group do not fit in memory at once for high
                # degree splines
                def chunk(t, g=g):
                    acc = jnp.zeros((2, n, _CHUNK))
                    # pointwise sums first, one segment sum per surface quantity
                    # (scatters are slow on CPU)
                    Wsum = [jnp.zeros((n, _CHUNK)) for _ in skeys]
                    for k, (dr, dt, dz) in zip(g["keys"], g["ders"]):
                        Bk = (
                            t["rad"][dr][surf_idx]
                            * t["pol"][dt][th_idx]
                            * t["tor"][dz][ze_idx]
                        )
                        acc = acc + A[kpos[k]].reshape(2, n)[:, :, None] * Bk[None]
                        for qi in range(len(skeys)):
                            Wsum[qi] = Wsum[qi] + W[qi][k][:, None] * Bk
                    Ssum = [
                        jax.ops.segment_sum(w, surf_idx, num_segments=nsurf)
                        for w in Wsum
                    ]
                    for qi in range(len(skeys)):
                        acc = acc + (
                            B[qi].reshape(2, n)[:, :, None] * Ssum[qi][surf_idx][None]
                        )
                    return acc.reshape(2 * n, _CHUNK)

                out = jax.lax.map(chunk, tab)  # (nchunk, 2n, cs)
                out = out.transpose(1, 0, 2).reshape(2 * n, -1)
                blocks.append(out[:, :nc])
            if has_mixed:
                blocks.append(objective.jvp_scaled_error(tables["Tc_mixed"].T, x).T)
            data = jnp.concatenate(blocks, axis=1)
            out = []
            for rows, cols in loc_idx:
                Xe = data[rows[:, None], cols[None, :]]
                out.append(jnp.pad(Xe, ((0, rmax - rows.size), (0, amax - cols.size))))
            return jnp.stack(out)

        self._fun = jit(fun)

    def __call__(self, x):
        """Compressed Jacobian data of the scaled error, per-interval layout.

        Shape (num intervals, rows, active colors), as ``CompressedJacobian`` with
        ``local=True``.
        """
        return self._fun(x, self._obj._constants, self._tables)


def build_factored(objective, structure, tangents, compressed_tangents):
    """Return a FactoredJacobian, or None if the objective does not allow one."""
    try:
        return FactoredJacobian(objective, structure, tangents, compressed_tangents)
    except Exception as err:  # an optimization only, never fail a solve
        warnings.warn(f"Could not set up the factored B-spline Jacobian: {err!r}")
        return None
