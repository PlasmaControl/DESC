"""Streaming-QR lsq-exact for DESC (prototype, local branch only).

The objective's grid is cut into groups of flux surfaces. For each group a copy of each sub-objective is
built on a Grid made of exactly that group's nodes (same spacing and weights), so its residual rows are rows
of the full residual. Each group's rows of [J | f] (J along DESC's constraint directions) are folded into an
(n+1) x (n+1) triangular factor with LAPACK's triangular-pentagonal QR (dtpqrt). That factor gives exactly the R
and Q^T f of lsq-exact's qr path, so DESC's own trust-region step runs on it. The Jacobian is never stored.
"""
import time

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as sla
import scipy.linalg.lapack as lapack

from desc.grid import Grid


def peak_rss_gb():
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


class StreamQR:
    def __init__(self, lc, per_group=3, chunk=200, compiled=False, budget_gb=None):
        from desc.objectives import ObjectiveFunction

        self.lc = lc
        self.chunk = chunk
        self.compiled = compiled
        obj = lc._objective
        self.T = jnp.asarray(lc._feasible_tangents)  # n_full x n_red
        self.n = self.T.shape[1]
        self.groups = []
        offset = 0
        rows_all = []
        for sub in obj.objectives:
            grid = sub.constants["transforms"]["grid"] if "transforms" in sub.constants else sub._grid
            nodes = np.asarray(grid.nodes)
            nn = grid.num_nodes
            per_node = sub.dim_f // nn
            assert per_node * nn == sub.dim_f, "objective rows must be a multiple of grid nodes"
            rhos = np.unique(nodes[:, 0])
            if budget_gb is not None:
                # surfaces per group so one group's rows of [J | f] stay under the budget
                bytes_per_surface = sub.dim_f / len(rhos) * (self.n + 1) * 8
                per_group = int(max(1, budget_gb * 1e9 // bytes_per_surface))
            self.per_group = per_group
            for s in range(0, len(rhos), per_group):
                sel = np.where(np.isin(nodes[:, 0], rhos[s : s + per_group]))[0]
                g = Grid(nodes[sel], spacing=np.asarray(grid.spacing)[sel], weights=np.asarray(grid.weights)[sel],
                         NFP=grid.NFP, sort=False)
                # whole surfaces in every zeta plane keep the zeta tensor structure, so DESC's FFT transform applies
                if grid.fft_toroidal:
                    g._fft_toroidal = True
                so = type(sub)(sub.things[0], grid=g, normalize=sub._normalize, normalize_target=sub._normalize_target)
                of = ObjectiveFunction(so)  # only its residual is used; rows are formed by our own JVPs
                of.build(verbose=0)
                rows = np.concatenate([offset + k * nn + sel for k in range(per_node)])
                # DESC scales quad weights by sqrt(num_nodes) of the grid; use the full grid's weights
                qw = sub.constants.get("quad_weights", None)
                if qw is not None and np.ndim(qw) > 0:
                    so._constants["quad_weights"] = jnp.asarray(qw)[rows - offset]
                self.groups.append(dict(obj=of, rows=rows))
                rows_all.append(rows)
            offset += sub.dim_f
        self.rows_all = np.concatenate(rows_all)
        assert np.array_equal(np.sort(self.rows_all), np.arange(obj.dim_f)), "groups must cover every row once"
        self._fns = {}

    def check(self, y):
        """Max relative mismatch between group rows and the full residual (should be ~1e-15)."""
        xf = self.lc.recover(jnp.asarray(y))
        f = np.asarray(self.lc.compute_scaled_error(jnp.asarray(y)))
        err = 0.0
        for g in self.groups:
            fg = np.asarray(g["obj"].compute_scaled_error(xf))
            err = max(err, np.abs(fg - f[g["rows"]]).max() / (np.abs(f).max() + 1e-300))
        return err

    def _group_fn(self, gi):
        if gi in self._fns:
            return self._fns[gi]
        of = self.groups[gi]["obj"]
        fun = lambda x: of.compute_scaled_error(x)
        T = self.T
        n, c = self.n, self.chunk
        nch = -(-n // c)
        pad = nch * c - n
        if self.compiled:
            Tp = jnp.concatenate([T, jnp.zeros((T.shape[0], pad))], axis=1).T.reshape(nch, c, T.shape[0])

            lin_mode = self.compiled == "lin"

            @jax.jit
            def rows(x):
                if lin_mode:  # primal computed once, tangents pushed through the linearization
                    fx, lin = jax.linearize(fun, x)
                    Jc = jax.lax.map(lambda V: jax.vmap(lin)(V), Tp)
                    return jnp.concatenate([Jc.reshape(nch * c, -1)[:n].T, fx[:, None]], axis=1)
                Jc = jax.lax.map(lambda V: jax.vmap(lambda v: jax.jvp(fun, (x,), (v,))[1])(V), Tp)  # nch, c, m
                A = Jc.reshape(nch * c, -1)
                return jnp.concatenate([A[:n].T, fun(x)[:, None]], axis=1)

            self._fns[gi] = rows
        else:
            jb = jax.jit(lambda x, V: jax.vmap(lambda v: jax.jvp(fun, (x,), (v,))[1])(V))
            fj = jax.jit(fun)

            def rows(x):
                m = self.groups[gi]["rows"].size
                A = np.empty((m, n + 1))
                for s in range(0, n, c):
                    A[:, s : min(s + c, n)] = np.asarray(jb(x, T[:, s : s + c].T)).T
                A[:, n] = np.asarray(fj(x))
                return A

            self._fns[gi] = rows
        return self._fns[gi]

    def factor(self, y, timing=None):
        xf = self.lc.recover(jnp.asarray(y))
        n = self.n
        R = None
        tj = tq = 0.0
        for gi in range(len(self.groups)):
            t = time.time()
            A = np.asfortranarray(np.asarray(self._group_fn(gi)(xf)))
            tj += time.time() - t
            t = time.time()
            if R is None:
                Rt = sla.qr(A, mode="r", check_finite=False)[0][: n + 1]
                R = np.zeros((n + 1, n + 1), order="F")
                R[: Rt.shape[0]] = Rt
            else:
                R = np.triu(lapack.dtpqrt(0, 64, R, A, overwrite_a=1, overwrite_b=1)[0])
            tq += time.time() - t
            del A
        if timing is not None:
            timing["rows"] = timing.get("rows", 0) + tj
            timing["qr"] = timing.get("qr", 0) + tq
        return R[:n, :n], R[:n, n]


def lsqtr_stream(lc, y0, sq, maxiter=50, ftol=1e-8, xtol=1e-8, gtol=1e-8, verbose=1):
    """DESC lsq-exact (qr method, x_scale='jac', 'scipy' initial radius) on the streaming factor."""
    from desc.optimize.tr_subproblems import trust_region_step_exact_qr, update_tr_radius
    from desc.optimize.utils import compute_jac_scale, solve_triangular_regularized

    t0 = time.time()
    x = np.asarray(y0)
    fun = jax.jit(lambda x: lc.compute_scaled_error(x))
    f = np.asarray(fun(jnp.asarray(x)))
    cost = 0.5 * f @ f
    timing = {}
    R, c = sq.factor(x, timing)
    scale, scale_inv = (np.asarray(a) for a in compute_jac_scale(jnp.asarray(R)))
    g = R.T @ c
    d = scale
    tr = np.linalg.norm(x * scale_inv)
    tr = tr if tr > 0 else 1.0
    alpha = 1e-6
    hist = [dict(it=0, cost=float(cost), t=time.time() - t0)]
    nfev = 1
    for it in range(maxiter):
        Rh = R * d[None, :]
        p_newton = np.asarray(solve_triangular_regularized(jnp.asarray(Rh), -jnp.asarray(c)))
        actual = -1
        while actual <= 0:
            step_h, hits, alpha = trust_region_step_exact_qr(jnp.asarray(p_newton), jnp.asarray(c), jnp.asarray(Rh), tr, alpha)
            step_h = np.asarray(step_h)
            step = d * step_h
            pred = -((g * d) @ step_h + 0.5 * np.sum((Rh @ step_h) ** 2))
            x_new = x + step
            f_new = np.asarray(fun(jnp.asarray(x_new)))
            nfev += 1
            cost_new = 0.5 * f_new @ f_new
            actual = cost - cost_new
            if verbose > 1:
                print(f"    trial tr {tr:.4e} |step_h| {np.linalg.norm(step_h):.6e} cost_new {cost_new:.6e} pred {pred:.4e}", flush=True)
            tr_old = tr
            tr, ratio = update_tr_radius(tr, actual, pred, np.linalg.norm(step_h), hits, np.inf, 0.75, 2, 0.25, 0.25)
            tr = float(tr)
            alpha *= tr_old / tr
            if actual <= 0 and np.linalg.norm(step_h) < xtol * (xtol + np.linalg.norm(x * scale_inv)):
                break
            if nfev > 5 * maxiter + 1:
                break
        if actual <= 0:
            break
        rel = actual / cost
        x, f, cost = x_new, f_new, cost_new
        R, c = sq.factor(x, timing)
        scale, scale_inv = (np.asarray(a) for a in compute_jac_scale(jnp.asarray(R), jnp.asarray(scale_inv)))
        g = R.T @ c
        d = scale
        hist.append(dict(it=it + 1, cost=float(cost), t=time.time() - t0))
        if verbose:
            print(f"  it {it+1:3d} cost {cost:.6e} rel {rel:.2e} t {time.time()-t0:7.1f}s rows {timing['rows']:.0f}s "
                  f"qr {timing['qr']:.0f}s rss {peak_rss_gb():.2f}GB", flush=True)
        if rel < ftol or np.max(np.abs(g * scale_inv)) < gtol:
            break
    return x, hist, timing
