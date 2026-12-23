"""Device (GPU) version of the streaming-QR lsq-exact in ``streamqr.py``.

Differences from ``streamqr.StreamQR``:

- groups of whole flux surfaces are balanced and padded to one shape, so the row
  function compiles once for all groups (padding rows have zero quadrature weight);
- the fold runs on the GPU. ``fold`` is one of
    "host"  : rows copied to the host, LAPACK ``dtpqrt`` (as in ``streamqr.py``)
    "dense" : ``jnp.linalg.qr(vstack([R, A]), mode="r")``
    "tp"    : blocked triangular-pentagonal QR, only ever stores R and the p x n block
- nothing of size n x n is baked into a jitted function as a constant.
"""

import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as sla
import scipy.linalg.lapack as lapack

from desc.grid import Grid

NB = 512  # panel width of the tp fold, fastest of 128, 256, 512 (fold_bench.py)


def fold_host(R, At):
    """Fold rows (given as At = A.T) into R with LAPACK dtpqrt on the host."""
    # At is C-ordered, so At.T is a Fortran-ordered view, as LAPACK wants
    A = np.array(At).T
    n1 = A.shape[1]
    if R is None:
        Rt = sla.qr(A, mode="r", check_finite=False, overwrite_a=True)[0][:n1]
        R = np.zeros((n1, n1), order="F")
        R[: Rt.shape[0]] = Rt
        return R
    R = lapack.dtpqrt(0, 64, R, A, overwrite_a=1, overwrite_b=1)[0]
    return np.triu(R)


@partial(jax.jit, donate_argnums=(0, 1))
def fold_dense(R, At):
    """Fold with a dense QR of the stacked matrix."""
    return jnp.linalg.qr(jnp.vstack([R, At.T]), mode="r")


@partial(jax.jit, donate_argnums=(0, 1), static_argnums=2)
def fold_tp(R, Bt, nb=NB, start=0):
    """Fold B = Bt.T (p x n) into upper triangular R (n x n), blocked Householder.

    Each reflector is [e_k; v2], since the part of R under the diagonal is zero, so
    only the p x nb block V2 is needed to update the trailing columns. Columns of B
    before panel ``start`` must be zero and are skipped.
    """
    n, p = Bt.shape

    def panel(state, j, w, off):
        R, Bt = state  # Bt holds columns off..n only
        q = n - off
        Rjj = jax.lax.dynamic_slice(R, (j, j), (w, w))
        Bj = jax.lax.dynamic_slice(Bt, (j - off, 0), (w, p))
        h, tau = jnp.linalg.qr(jnp.vstack([jnp.triu(Rjj), Bj.T]), mode="raw")
        V2t = h[:, w:]  # w x p
        Rnew = jnp.triu(h[:, :w].T)
        # inverse of the compact WY factor T; tau == 0 means that reflector is identity
        dinv = jnp.where(tau == 0, 1e300, 1 / jnp.where(tau == 0, 1.0, tau))
        Tinv = jnp.triu(V2t @ V2t.T, 1) + jnp.diag(dinv)
        Rj = jax.lax.dynamic_slice(R, (j, off), (w, q))
        W = Rj + V2t @ Bt.T  # w x q
        W = jax.scipy.linalg.solve_triangular(Tinv, W, trans="T", lower=False)
        cols = jnp.arange(q) + off
        W = jnp.where(cols >= j + w, W, 0.0)  # columns left of the panel are done
        Bt = Bt - W.T @ V2t
        Rj = Rj - W
        Rj = jax.lax.dynamic_update_slice(Rj, Rnew, (0, j - off))
        R = jax.lax.dynamic_update_slice(R, Rj, (j, off))
        return R, Bt

    # segments with static trailing width, so updates don't sweep finished columns
    npan = n // nb
    nseg = min(8, max(npan, 1))
    edges = np.unique(np.linspace(0, npan, nseg + 1).astype(int))
    done = 0
    for a, b in zip(edges[:-1], edges[1:]):
        off = int(a) * nb
        Bt = Bt[off - done :]
        done = off
        R, Bt = jax.lax.fori_loop(
            jnp.clip(start, int(a), int(b)),
            int(b),
            lambda i, s: panel(s, i * nb, nb, off),
            (R, Bt),
        )
    if n % nb:
        off = npan * nb
        R, Bt = panel((R, Bt[off - done :]), off, n - off, off)
    return R


def svd_inv_null_host(A):
    """DESC's ``svd_inv_null`` on the host, without the full n x n SVD.

    Pseudoinverse and rank from the economy SVD; the nullspace is the Householder
    complement of the row space (same space, another orthonormal basis).
    """
    A = np.asarray(A)
    u, s, vh = sla.svd(A, full_matrices=False, check_finite=False)
    tol = s.max() * max(A.shape) * np.finfo(A.dtype).eps
    k = int(np.sum(s > tol))
    Ainv = vh[:k].T @ (u[:, :k] / s[:k]).T
    (qr, tau), _ = sla.qr(vh[:k].T, mode="raw", check_finite=False)
    n = A.shape[1]
    full = np.zeros((n, n), order="F")
    full[:, :k] = qr
    Q, _, info = lapack.dorgqr(full, tau, lwork=64 * n, overwrite_a=1)
    assert info == 0
    return Ainv, Q[:, k:]


def _balance(counts, k):
    """Assign surfaces to ceil(S/k) groups of at most k, with even node counts."""
    S = len(counts)
    G = -(-S // k)
    groups = [[] for _ in range(G)]
    load = np.zeros(G)
    for s in np.argsort(counts)[::-1]:
        free = [i for i in range(G) if len(groups[i]) < k]
        i = min(free, key=lambda i: load[i])
        groups[i].append(int(s))
        load[i] += counts[s]
    return [sorted(g) for g in groups]


class StreamQRDevice:
    """Streaming factor of [J | f], J along the constraint nullspace of ``lc``."""

    def __init__(self, lc, chunk=200, budget_gb=2.0, fold="tp", fold_rows=None):
        from desc.objectives import ObjectiveFunction

        self.lc, self.chunk, self.fold = lc, chunk, fold
        self.fold_rows = (
            fold_rows  # fold a group this many rows at a time (less scratch)
        )
        self.T = jnp.asarray(lc._feasible_tangents)
        self.n = self.T.shape[1]
        obj = lc._objective
        assert len(obj.objectives) == 1, "one ForceBalance objective expected"
        sub = obj.objectives[0]
        grid = sub.constants["transforms"]["grid"]
        assert grid.fft_toroidal
        nodes, spacing = np.asarray(grid.nodes), np.asarray(grid.spacing)
        nn, nz = grid.num_nodes, grid.num_zeta
        nrt = nn // nz
        per_node = sub.dim_f // nn
        rho = nodes[:nrt, 0]
        rhos, inv = np.unique(rho, return_inverse=True)
        counts = np.bincount(inv)
        S = len(rhos)
        total = sub.dim_f * (self.n + 1) * 8
        G = int(min(S, max(1, np.ceil(total / (budget_gb * 1e9)))))
        k = -(-S // G)
        # balanced groups can still go over the budget; use fewer surfaces if so
        while True:
            groups = _balance(counts, k)
            pad = [
                sum(counts[g]) + (counts.min() if len(g) < k else 0) * (k - len(g))
                for g in groups
            ]
            P = int(max(pad))
            if k == 1 or P * nz * per_node * (self.n + 1) * 8 <= 1.001e9 * budget_gb:
                break
            k -= 1
        self.per_group, self.p = k, P * nz * per_node
        qw = np.asarray(sub.constants["quad_weights"]) * np.ones(sub.dim_f)

        self.rows, leaves_all, index, self._def = [], [], [], None
        for g in groups:
            idx, nod, spa = [], [], []  # original rt index (-1 for padding)
            for s in g:
                sel = np.where(inv == s)[0]
                idx.append(sel)
                nod.append(nodes[sel])
                spa.append(spacing[sel])
            for q in range(k - len(g)):  # dummy surfaces, real spacing, zero weight
                sel = np.where(inv == np.argmin(counts))[0]
                nd = nodes[sel].copy()
                nd[:, 0] = nd[:, 0] * (1 + 1e-3 * (q + 1))
                idx.append(np.full(len(sel), -1))
                nod.append(nd)
                spa.append(spacing[sel])
            idx, nod, spa = map(np.concatenate, (idx, nod, spa))
            npad = P - len(idx)  # repeated node, zero spacing and weight
            idx = np.concatenate([idx, np.full(npad, -1)])
            nod = np.concatenate([nod, np.repeat(nod[-1:], npad, 0)])
            spa = np.concatenate([spa, np.zeros((npad, 3))])
            full = (np.arange(nz)[:, None] * nrt + idx[None]).ravel()
            real = np.tile(idx >= 0, nz)
            gn = np.tile(nod, (nz, 1))
            gn[:, 2] = np.repeat(nodes[::nrt, 2], P)
            gr = Grid(
                gn,
                spacing=np.tile(spa, (nz, 1)),
                weights=np.ones(len(gn)),
                NFP=grid.NFP,
                sort=False,
            )
            gr._fft_toroidal = True
            gr._L = gr._M = gr._N = 0
            so = type(sub)(
                sub.things[0],
                grid=gr,
                normalize=sub._normalize,
                normalize_target=sub._normalize_target,
                deriv_mode="fwd",
            )
            of = ObjectiveFunction(so)
            of.build(verbose=0)
            # poloidal indexing isn't used after the build; make its shape constant
            # (axisymmetric transforms need the real one while they are built)
            transforms = so._constants["transforms"]
            for g_ in [gr] + [
                t.grid for t in transforms.values() if hasattr(t, "grid")
            ]:
                g_._unique_poloidal_idx = np.zeros(1, int)
                g_._inverse_poloidal_idx = np.zeros(len(gn), int)
            f = np.concatenate(
                [np.where(real, full + i * nn, -1) for i in range(per_node)]
            )
            so._constants["quad_weights"] = np.where(f >= 0, qw[f], 0.0)
            leaves, treedef = jax.tree_util.tree_flatten(of)
            if self._def is None:
                self._def = treedef
            self.rows.append(f)
            index.append(
                (np.asarray(gr._unique_rho_idx), np.asarray(gr._inverse_rho_idx))
            )
            leaves_all.append([np.asarray(l) for l in leaves])
        seen = np.sort(np.concatenate(self.rows))
        assert np.array_equal(seen[seen >= 0], np.arange(sub.dim_f))
        # leaves equal in all groups are stored once
        first = [jax.device_put(l) for l in leaves_all[0]]
        self.leaves = [first]
        for lv in leaves_all[1:]:
            assert [l.shape for l in lv] == [l.shape for l in leaves_all[0]]
            self.leaves.append(
                [
                    (
                        d
                        if a is b or np.array_equal(a, b, equal_nan=a.dtype.kind == "f")
                        else jax.device_put(b)
                    )
                    for a, b, d in zip(leaves_all[0], lv, first)
                ]
            )
        # integer arrays are static in DESC pytrees, so the surface indexing, which
        # differs between groups, is passed next to the leaves
        self.leaves = [(l, jax.device_put(i)) for l, i in zip(self.leaves, index)]
        self._make_fns()

    def _make_fns(self):
        treedef, n, p = self._def, self.n, self.p
        c = min(self.chunk, n)
        starts = jnp.asarray([min(s, n - c) for s in range(0, n, c)])

        def res(leaves, x):
            leaves, (unique, inverse) = leaves
            of = jax.tree_util.tree_unflatten(treedef, leaves)
            tf = of.objectives[0]._constants["transforms"]
            for g in [tf["grid"]] + [t.grid for t in tf.values() if hasattr(t, "grid")]:
                g._unique_rho_idx, g._inverse_rho_idx = unique, inverse
            return of.compute_scaled_error(x)

        @jax.jit
        def rows(leaves, x, T):
            """Rows of [J | f], transposed: (n + 1) x p."""
            fun = lambda x: res(leaves, x)
            out = jnp.zeros((n + 1, p)).at[n].set(fun(x))

            def body(i, out):
                V = jax.lax.dynamic_slice(T, (0, starts[i]), (T.shape[0], c)).T
                J = jax.vmap(lambda v: jax.jvp(fun, (x,), (v,))[1])(V)
                return jax.lax.dynamic_update_slice(out, J, (starts[i], 0))

            return jax.lax.fori_loop(0, len(starts), body, out)

        self._res, self._rows = jax.jit(res), rows

    def check(self, y):
        """Max relative mismatch between group rows and the full residual."""
        xf = self.lc.recover(jnp.asarray(y))
        f = np.asarray(self.lc.compute_scaled_error(jnp.asarray(y)))
        err = 0.0
        for lv, r in zip(self.leaves, self.rows):
            fg = np.asarray(self._res(lv, xf))
            err = max(
                err, np.abs(fg - np.where(r >= 0, f[r], 0)).max() / np.abs(f).max()
            )
        return err

    def factor(self, y, timing=None, phase=lambda s: None):
        """R and Q^T f of J at y."""
        xf = self.lc.recover(jnp.asarray(y))
        n1 = self.n + 1
        R = None if self.fold == "host" else jnp.zeros((n1, n1))
        tr = tq = 0.0
        for lv in self.leaves:
            phase("jacobian rows")
            t = time.time()
            At = self._rows(lv, xf, self.T).block_until_ready()
            tr += time.time() - t
            phase("qr fold")
            t = time.time()
            if self.fold == "host":
                R = fold_host(R, At)
            else:
                fold = fold_tp if self.fold == "tp" else fold_dense
                w = self.fold_rows or At.shape[1]
                for s in range(0, At.shape[1], w):
                    B = At if w >= At.shape[1] else At[:, s : s + w]
                    R = fold(R, B).block_until_ready()
                    del B
            del At
            tq += time.time() - t
        if timing is not None:
            timing.setdefault("rows", []).append(tr)
            timing.setdefault("qr", []).append(tq)
        R = jnp.asarray(R)
        c = R[: self.n, self.n]
        return _lead(R), c


@partial(jax.jit, donate_argnums=0)
def _lead(R):
    return R[:-1, :-1]


@jax.jit
def _tri_solve(R, b):
    # R is stored by rows, which is R.T by columns: solving with R.T needs no copy
    return jax.scipy.linalg.solve_triangular(R.T, b, trans="T", lower=True)


@partial(jax.jit, donate_argnums=0)
def _unit_corner(R1):
    return R1.at[-1, -1].set(1.0)


@jax.jit
def _lean_pq(R1):
    # with R1 = [R z; 0 1], R1 x = e_last gives x = [-R^-1 z; 1], so p and q come from
    # solves with R1 itself and R is never copied out of it
    n1 = R1.shape[0]
    p = _tri_solve(R1, jnp.zeros(n1).at[-1].set(1.0))[:-1]
    q = jax.scipy.linalg.solve_triangular(R1.T, jnp.append(p, 0.0), lower=True)[:-1]
    return p, jnp.linalg.norm(p), jnp.linalg.norm(q)


@jax.jit
def _augment(R, z):
    n = z.size
    return jnp.zeros((n + 1, n + 1)).at[:n, :n].set(R).at[:n, n].set(z)


@partial(jax.jit, static_argnums=(0, 1))
def _diag_rows(n, w, i, v):
    # transpose of rows i..i+w of [v * I, 0]
    r = jnp.arange(w) + i
    return (
        jnp.zeros((n + 1, w))
        .at[jnp.minimum(r, n), jnp.arange(w)]
        .set(jnp.where(r < n, v, 0.0))
    )


def tr_step_lean(z, R, trust_radius, alpha, rtol=0.01, max_iter=10, w=4 * NB):
    """Boundary branch of ``trust_region_step_exact_qr`` with less memory.

    Same iteration on alpha, but sqrt(alpha)*I is folded into a copy of R, w rows at a
    time, instead of factorizing the 2n x n matrix [R; sqrt(alpha)*I].
    """
    n = R.shape[1]
    hi, lo = float(jnp.linalg.norm(z @ R)) / trust_radius, 0.0
    alpha, phi, k = float(np.clip(alpha, lo, hi)), np.inf, 0
    while abs(phi) > rtol * trust_radius and k < max_iter:
        R1 = _augment(R, z)
        for i in range(0, n, w):
            R1 = fold_tp(R1, _diag_rows(n, w, i, np.sqrt(alpha)), NB, i // NB)
        R1 = _unit_corner(R1)
        p, pn, qn = _lean_pq(R1)
        del R1
        pn, qn = float(pn), float(qn)
        phi = pn - trust_radius
        hi = alpha if phi < 0 else hi
        lo = alpha if phi > 0 else lo
        alpha = float(np.clip(alpha + (pn / qn) ** 2 * phi / trust_radius, lo, hi))
        k += 1
    return p * (trust_radius / jnp.linalg.norm(p)), True, alpha


def lsqtr_stream(
    lc,
    y0,
    sq,
    maxiter=10,
    ftol=1e-8,
    xtol=1e-12,
    gtol=1e-12,
    tr_ratio=0.1,
    tr_step="desc",
    verbose=1,
    phase=lambda s: None,
):
    """DESC's lsqtr (tr_method="qr", x_scale="jac", unbounded) on the streaming factor.

    ``tr_step`` is "desc" (DESC's trust_region_step_exact_qr) or "lean" (tr_step_lean).
    ``tr_ratio=0.1`` is what DESC's "lsq-exact" wrapper uses for the initial radius.
    """
    from desc.optimize.tr_subproblems import (
        trust_region_step_exact_qr,
        update_tr_radius,
    )
    from desc.optimize.utils import (
        compute_jac_scale,
        scale_columns,
        solve_triangular_regularized,
    )

    t0 = time.time()
    x = jnp.asarray(y0)
    fun = lc.compute_scaled_error
    phase("residual")
    f = fun(x)
    cost = 0.5 * float(f @ f)
    timing = dict(tr=[], fun=[], newton_inside=[])
    R, c = sq.factor(x, timing, phase)
    phase("trust region")
    d, scale_inv = compute_jac_scale(R)
    g = c @ R
    Rh = scale_columns(R, d)
    del R
    tr = float(jnp.linalg.norm(x * scale_inv)) * tr_ratio
    tr = tr if tr > 0 else 1.0
    alpha = 1e-6
    hist = [dict(it=0, cost=cost, t=time.time() - t0)]
    nfev, message = 1, "maxiter"
    for it in range(maxiter):
        phase("trust region")
        t = time.time()
        if tr_step == "lean" and float(jnp.min(jnp.abs(jnp.diag(Rh)))) > 0:
            p_newton = -_tri_solve(Rh, c)
        else:
            p_newton = solve_triangular_regularized(Rh, -c)
        actual, tf, stop, inside = -1.0, 0.0, None, True
        x_norm = float(jnp.linalg.norm(x * scale_inv))
        while actual <= 0:
            phase("trust region")
            # same branch as the cond in DESC's step, taken in Python so that the
            # memory of the regularized QR isn't reserved when it isn't needed
            if float(jnp.linalg.norm(p_newton)) <= tr:
                step_h, hits, alpha = p_newton, False, 0.0
            else:
                inside = False
                if tr_step == "lean":
                    step_h, hits, alpha = tr_step_lean(c, Rh, tr, alpha)
                else:
                    step_h, hits, alpha = trust_region_step_exact_qr(
                        p_newton, c, Rh, tr, alpha
                    )
            shn = float(jnp.linalg.norm(step_h))
            pred = -float((g * d) @ step_h + 0.5 * jnp.sum((Rh @ step_h) ** 2))
            x_new = x + d * step_h
            phase("residual")
            tt = time.time()
            f_new = fun(x_new).block_until_ready()
            tf += time.time() - tt
            nfev += 1
            cost_new = 0.5 * float(f_new @ f_new)
            actual = cost - cost_new
            tr_old = tr
            tr, ratio = update_tr_radius(
                tr, actual, pred, shn, hits, np.inf, 0.75, 2, 0.25, 0.25
            )
            tr = float(tr)
            alpha *= tr_old / tr
            if verbose > 1:
                print(
                    f"    tr {tr_old:.4e} |step| {shn:.6e} cost {cost_new:.10e} ratio {ratio}",
                    flush=True,
                )
            if actual <= 0 and shn < xtol * (xtol + x_norm):
                stop = "xtol"
            elif nfev > 5 * maxiter + 1:
                stop = "max_nfev"
            elif tr < np.finfo(float).eps:
                stop = "min_tr"
            if stop:
                break
        timing["fun"].append(tf)
        timing["tr"].append(time.time() - t - tf)
        timing["newton_inside"].append(inside)
        if actual <= 0:
            message = stop
            break
        rel = actual / cost
        x, cost = x_new, cost_new
        del Rh
        R, c = sq.factor(x, timing, phase)
        phase("trust region")
        d, scale_inv = compute_jac_scale(R, scale_inv)
        g = c @ R
        Rh = scale_columns(R, d)
        del R
        hist.append(dict(it=it + 1, cost=cost, t=time.time() - t0))
        if verbose:
            print(
                f"  it {it+1:3d} cost {cost:.10e} rel {rel:.2e} t {time.time()-t0:7.1f}s "
                f"rows {timing['rows'][-1]:.2f}s qr {timing['qr'][-1]:.2f}s",
                flush=True,
            )
        if rel < ftol and (ratio > 0.25):
            message = "ftol"
            break
        if float(jnp.max(jnp.abs(g * d))) < gtol:
            message = "gtol"
            break
    timing["nfev"] = nfev
    return np.asarray(x), hist, timing, message
