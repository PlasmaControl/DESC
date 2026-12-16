"""Exploit the radial locality of B-spline bases in equilibrium solves.

With a ``BSplineDoubleFourierBasis``, a force balance residual at a collocation node
only depends on the spline coefficients whose radial function is nonzero in the
radial interval that contains the node. The Jacobian is therefore block banded when
unknowns and residuals are ordered radially. This module finds that structure for a
``LinearConstraintProjection`` and uses it to

* compute the Jacobian with one JVP per group of structurally orthogonal columns
  instead of one per column, and keep it in that compressed form
  (``CompressedJacobian``, shape (dim_f, num_groups)) instead of a dense matrix, and
* form the normal equations as a block banded matrix and solve the trust region
  subproblem of ``lsqtr`` with a block banded Cholesky factorization.
"""

import functools
import heapq
import warnings
import weakref

import numpy as np

from desc.backend import jit, jnp, solve_triangular, while_loop

# equilibrium parameters whose basis functions are radially local
_LOCAL = {"R_lmn": "R_basis", "Z_lmn": "Z_basis", "L_lmn": "L_basis"}
# parameters that only enter through linear constraints, not force balance
_INERT = {"Ra_n", "Za_n", "Rb_lmn", "Zb_lmn"}


def _local_objective_types():
    from desc.objectives import ForceBalance

    return (ForceBalance,)


class BSplineStructure:
    """Sparsity structure of a force balance Jacobian in a B-spline basis.

    Parameters
    ----------
    objective : ObjectiveFunction
        Objective whose Jacobian is wanted. Must only contain radially local
        objectives (``ForceBalance``) of a single Equilibrium with a B-spline basis.
    tangents : ndarray, shape(dim_x, dim_x_reduced)
        Feasible directions of the linear constraints, one per reduced variable.

    Attributes
    ----------
    color : ndarray of int, shape(dim_x_reduced,)
        Group of each reduced variable. Variables in a group affect disjoint rows.
    num_colors : int
        Number of groups, ie number of JVPs needed for the Jacobian.
    lo, hi : ndarray of int, shape(dim_x_reduced,)
        First and last radial interval whose residuals a variable can change.
    row_elem : ndarray of int, shape(dim_f,)
        Radial interval of each residual.
    colmap : ndarray of int, shape(num_intervals, num_colors)
        Variable of each group that is active in each interval, or -1.
    blk, loc : ndarray of int, shape(dim_x_reduced,)
        Block and position within the block of each variable, in the block
        banded ordering of the normal equations.
    num_blocks, bandwidth : int
        Number of blocks and number of blocks below the diagonal in the band.
    block_sizes : ndarray of int
        Number of variables in each block.
    block_vars : list of ndarray of int
        Variables of each block, in block order.

    """

    def __init__(self, objective, tangents):
        eq = objective.things[0]
        knots = eq.R_basis.knots
        L = eq.R_basis.L

        # radial interval of each residual
        row_elem = []
        for obj in objective.objectives:
            grid = obj._constants["transforms"]["grid"]
            rho = np.asarray(grid.nodes[:, 0])
            elem = np.clip(np.searchsorted(knots, rho, side="right") - 1, 0, L - 1)
            row_elem.append(np.tile(elem, obj.dim_f // grid.num_nodes))
        self.row_elem = np.concatenate(row_elem)
        self.num_elems = L

        # radial intervals each reduced variable can influence
        T = np.asarray(tangents)
        nz = np.abs(T) > 1e-12 * np.abs(T).max()
        n = T.shape[1]
        lo = np.full(n, L, dtype=int)
        hi = np.full(n, -1, dtype=int)
        is_global = np.zeros(n, dtype=bool)
        # (parameter, m, n) of each variable if it only moves one Fourier mode of
        # one radially local parameter, else -1 (see _bspline_factored)
        nlocal = np.zeros(n, dtype=int)
        gkey = np.full((n, 3), -1, dtype=int)
        mixed = np.zeros(n, dtype=bool)
        for pi, (key, idx) in enumerate(eq.x_idx.items()):
            idx = np.asarray(idx)
            if not idx.size or key in _INERT:
                continue
            if key in _LOCAL:
                basis = getattr(eq, _LOCAL[key])
                first, last = basis.radial_support(basis.modes[:, 0], basis.modes[:, 1])
                sub = nz[idx]
                lo = np.minimum(lo, np.where(sub, first[:, None], L).min(axis=0))
                hi = np.maximum(hi, np.where(sub, last[:, None], -1).max(axis=0))
                # one id per Fourier mode (m, n)
                mid = (basis.modes[:, 1] + basis.M) * (2 * basis.N + 1) + (
                    basis.modes[:, 2] + basis.N
                )
                big = np.iinfo(int).max
                mmin = np.where(sub, mid[:, None], big).min(axis=0)
                mmax = np.where(sub, mid[:, None], -1).max(axis=0)
                touched = mmax >= 0
                nlocal += touched
                mixed |= touched & (mmin != mmax)
                jj = np.nonzero(touched)[0]
                gkey[jj, 0] = pi
                gkey[jj, 1] = mmin[jj] // (2 * basis.N + 1) - basis.M
                gkey[jj, 2] = mmin[jj] % (2 * basis.N + 1) - basis.N
            else:
                is_global |= nz[idx].any(axis=0)
        is_global |= hi < lo  # nothing local found: be safe and treat as dense
        lo[is_global] = 0
        hi[is_global] = L - 1
        self.lo, self.hi = lo, hi
        self.num_global = int(is_global.sum())
        simple = (~is_global) & (nlocal == 1) & (~mixed)
        gkey[~simple] = -1

        # Interval graph coloring: variables with disjoint supports share a JVP.
        # The variables are colored per (parameter, m, n) group, so that every color
        # holds one Fourier mode of one parameter; the variables that move several
        # modes or parameters are colored together, after all others.
        groups, group_id = np.unique(gkey, axis=0, return_inverse=True)
        group_id = np.asarray(group_id).ravel()
        if n and groups[0, 0] == -1:  # the mixed group goes last
            group_id = np.where(group_id == 0, groups.shape[0], group_id)
        order = np.lexsort((hi, lo, group_id))
        color = np.zeros(n, dtype=int)
        free = []  # heap of (last interval used, color)
        ncolors = 0
        prev = None
        for j in order:
            if group_id[j] != prev:
                free, prev = [], group_id[j]
            if free and free[0][0] < lo[j]:
                _, c = heapq.heappop(free)
            else:
                c = ncolors
                ncolors += 1
            color[j] = c
            heapq.heappush(free, (hi[j], c))
        self.color = color
        self.num_colors = ncolors
        # (index of the parameter in x_idx, m, n) of every color, -1 if mixed
        self.color_group = np.full((ncolors, 3), -1, dtype=int)
        self.color_group[color] = gkey
        # colmap[e, c]: the variable of group c that is active in interval e, or -1
        colmap = np.full((L, ncolors), -1, dtype=int)
        for j in range(n):
            colmap[lo[j] : hi[j] + 1, color[j]] = j
        self.colmap = colmap
        self.elem_rows = [np.where(self.row_elem == e)[0] for e in range(L)]

        # Block banded partition of the normal equations. Variables are grouped
        # in blocks by the interval where their support starts (empty intervals
        # skipped). Two variables that share an interval start at most `span - 1`
        # intervals apart, where `span` is the longest support, so J.T@J is block
        # banded with `bandwidth = span - 1` blocks below the diagonal. Within a
        # block, variables are sorted by the end of their support, last first, so
        # that the variables of a block active in an interval come first.
        span = int(np.max(hi - lo + 1)) if n else 1
        self.span = span
        starts = np.unique(lo) if n else np.zeros(1, dtype=int)
        blk = np.searchsorted(starts, lo)
        self.num_blocks = starts.size
        self.bandwidth = min(span - 1, self.num_blocks - 1)
        loc = np.zeros(n, dtype=int)
        sizes = np.zeros(self.num_blocks, dtype=int)
        for j in np.lexsort((np.arange(n), -hi, blk)):
            loc[j] = sizes[blk[j]]
            sizes[blk[j]] += 1
        self.blk, self.loc = blk, loc
        self.block_size = int(sizes.max()) if n else 1
        self.block_sizes = sizes
        self.num_vars = n
        # variables of each block, in block order
        self.block_vars = [np.zeros(0, dtype=int)] * self.num_blocks
        for k in range(self.num_blocks):
            v = np.nonzero(blk == k)[0]
            self.block_vars[k] = v[np.argsort(loc[v])]

    @classmethod
    def from_objective(cls, objective, tangents):
        """Return the structure, or None if the objective does not have one."""
        try:
            things = objective.things
            if len(things) != 1:
                return None
            if getattr(things[0], "radial_basis", None) != "bspline":
                return None
            if not all(
                isinstance(obj, _local_objective_types())
                for obj in objective.objectives
            ):
                return None
            return cls(objective, tangents)
        except Exception as err:  # an optimization only, never fail a solve
            warnings.warn(f"Could not find the B-spline Jacobian structure: {err!r}")
            return None

    def compress(self, tangents):
        """Sum the feasible directions of each group, shape(dim_x, num_colors)."""
        import scipy.sparse

        T = np.asarray(tangents)
        n = T.shape[1]
        S = scipy.sparse.csr_matrix(
            (np.ones(n), (np.arange(n), self.color)), shape=(n, self.num_colors)
        )
        return np.asarray((S.T @ T.T).T)

    def to_blocks(self, v):
        """Vector over the variables -> tuple of one vector per block."""
        return tuple(v[idx] for idx in self.block_vars)

    def from_blocks(self, vb):
        """Tuple of one vector per block -> vector over the variables."""
        perm = np.concatenate(self.block_vars)
        out = jnp.zeros(self.num_vars, dtype=vb[0].dtype)
        return out.at[perm].set(jnp.concatenate(vb))

    def band_to_dense(self, A):
        """Dense matrix from the block banded storage of ``normal_blocks``."""
        n = self.num_vars
        B = np.zeros((n, n))
        idx = self.block_vars
        for k, row in enumerate(A):
            for d, Akd in enumerate(row):
                B[np.ix_(idx[k], idx[k - d])] = np.asarray(Akd)
                if d:
                    B[np.ix_(idx[k - d], idx[k])] = np.asarray(Akd).T
        return B


class CompressedJacobian:
    """Jacobian of a radially local objective, stored as one column per group.

    ``data[r, c]`` is the derivative of residual ``r`` with respect to the only
    variable of group ``c`` whose radial support contains the interval of ``r``
    (``structure.colmap``). It supports the operations ``lsqtr`` needs without ever
    forming the dense (dim_f, dim_x) matrix.

    Parameters
    ----------
    structure : BSplineStructure
        Sparsity structure.
    data : ndarray, shape(dim_f, num_colors)
        Output of the grouped JVPs. It is stored per radial interval (see ``_ops``).
    local : bool
        Whether ``data`` is already in the per interval layout.

    """

    def __init__(self, structure, data, local=False):
        self.structure = structure
        self._ops = _ops(structure)
        if not local:
            data = self._ops["local"](data)
        self.data = data  # shape(num_intervals, rows per interval, active columns)
        self.shape = (structure.row_elem.size, structure.num_vars)
        self.dtype = data.dtype

    def block_until_ready(self):
        """Wait for the data to be computed (as for a jax array)."""
        self.data = self.data.block_until_ready()
        return self

    def matvec(self, v):
        """J @ v."""
        return self._ops["matvec"](self.data, jnp.asarray(v))

    def rmatvec(self, u):
        """J.T @ u."""
        return self._ops["rmatvec"](self.data, jnp.asarray(u))

    def __matmul__(self, v):
        return self.matvec(v)

    def column_norms(self):
        """2-norm of every column."""
        return self._ops["column_norms"](self.data)

    def scale_columns(self, d):
        """Return J * d (columns scaled by d), reusing the buffer of J."""
        data = self._ops["scale"](self.data, jnp.asarray(d))
        self.data = None  # the buffer was donated
        return CompressedJacobian(self.structure, data, local=True)

    def todense(self):
        """Dense (dim_f, dim_x) Jacobian, as a jax array (also works under jit)."""
        return self._ops["todense"](self.data)

    def normal_blocks(self):
        """J.T @ J as a block banded matrix.

        Returns
        -------
        A : tuple of tuples of ndarray
            ``A[k][d]`` is the block (k, k - d) of J.T @ J, for
            d = 0..min(k, bandwidth), with the variables of block k given by
            ``structure.block_vars[k]``.

        """
        return self._ops["normal_blocks"](self.data)


_OPS_CACHE = weakref.WeakKeyDictionary()


def _ops(st):  # noqa: C901
    """Jitted operations on the data of a CompressedJacobian, cached per structure.

    The data is kept per radial interval: ``X[e]`` holds the rows of the residuals in
    interval ``e`` and the columns of the variables active there (``local``), so
    that products and the normal equations are dense matrix operations on small
    blocks. The index arrays of the structure are compile time constants.
    """
    if st in _OPS_CACHE:
        return _OPS_CACHE[st]
    L, n = st.num_elems, st.num_vars
    nrows = st.row_elem.size
    valid = st.colmap >= 0  # (L, num_colors)

    # rows of each interval, padded with an out of range index
    rmax = max(max((r.size for r in st.elem_rows), default=0), 1)
    rows_pad = np.full((L, rmax), nrows, dtype=int)
    # groups active in each interval, sorted by (block, position in block) of
    # their variable, and that variable (n if padding). seg[e] lists, for each
    # block with variables active in interval e, (block, first column, count);
    # the active variables of a block are the first `count` ones of the block.
    amax = max(int(valid.sum(axis=1).max()) if L else 0, 1)
    act_pad = np.zeros((L, amax), dtype=int)
    var_pad = np.full((L, amax), n, dtype=int)
    seg = []
    for e, rows in enumerate(st.elem_rows):
        rows_pad[e, : rows.size] = rows
        act = np.nonzero(valid[e])[0]
        var = st.colmap[e, act]
        o = np.lexsort((st.loc[var], st.blk[var]))
        act, var = act[o], var[o]
        act_pad[e, : act.size] = act
        var_pad[e, : act.size] = var
        se = []
        for k in np.unique(st.blk[var]):
            cols = np.nonzero(st.blk[var] == k)[0]
            assert np.array_equal(st.loc[var[cols]], np.arange(cols.size))
            se.append((int(k), int(cols[0]), int(cols.size)))
        seg.append(se)
    real_col = var_pad < n
    K, w, sizes = st.num_blocks, st.bandwidth, st.block_sizes

    def take_cols(v):
        # value of v for every (interval, active column), 0 on padding
        return jnp.take(v, var_pad, mode="fill", fill_value=0)

    loc_idx = []
    for e, rows in enumerate(st.elem_rows):
        na = int(real_col[e].sum())
        loc_idx.append((rows, act_pad[e, :na]))

    @jit
    def local(data):
        # one gather of (rows, active columns) per interval: gathering all colors
        # of the rows first needs several times the memory of the result
        out = []
        for rows, act in loc_idx:
            Xe = data[rows[:, None], act[None, :]]
            out.append(jnp.pad(Xe, ((0, rmax - rows.size), (0, amax - act.size))))
        return jnp.stack(out)

    @jit
    def matvec(X, v):
        y = jnp.einsum("era,ea->er", X, take_cols(v))
        return jnp.zeros(nrows, dtype=y.dtype).at[rows_pad].set(y, mode="drop")

    @jit
    def rmatvec(X, u):
        ul = jnp.take(u, rows_pad, mode="fill", fill_value=0)
        g = jnp.einsum("era,er->ea", X, ul)
        return jnp.zeros(n, dtype=g.dtype).at[var_pad].add(g, mode="drop")

    @jit
    def column_norms(X):
        s = jnp.sum(X**2, axis=1)
        return jnp.zeros(n, dtype=s.dtype).at[var_pad].add(s, mode="drop") ** 0.5

    @functools.partial(jit, donate_argnums=0)
    def scale(X, d):
        return X * take_cols(d)[:, None, :]

    @jit
    def todense(X):
        out = jnp.zeros((nrows, n), dtype=X.dtype)
        return out.at[rows_pad[:, :, None], var_pad[:, None, :]].set(X, mode="drop")

    @jit
    def normal_blocks(X):
        # A[k][d] is the block (k, k - d) of J.T@J, d = 0..bandwidth. Only the
        # blocks on and below the diagonal are formed.
        A = [
            [jnp.zeros((sizes[k], sizes[k - d]), dtype=X.dtype) for d in range(w + 1)]
            for k in range(K)
        ]
        A = [row[: min(w, k) + 1] for k, row in enumerate(A)]
        for e in range(L):
            for k1, c1, n1 in seg[e]:
                X1 = X[e, :, c1 : c1 + n1]
                for k2, c2, n2 in seg[e]:
                    if k2 > k1:
                        continue
                    G = X1.T @ X[e, :, c2 : c2 + n2]
                    A[k1][k1 - k2] = A[k1][k1 - k2].at[:n1, :n2].add(G)
        return tuple(tuple(row) for row in A)

    ops = dict(
        local=local,
        local_index=(loc_idx, rmax, amax),
        matvec=matvec,
        rmatvec=rmatvec,
        column_norms=column_norms,
        scale=scale,
        todense=todense,
        normal_blocks=normal_blocks,
    )
    _OPS_CACHE[st] = ops
    return ops


@jit
def _block_cholesky(A, shift):
    """Cholesky factor of a block banded matrix with ``shift`` on the diagonal.

    ``A`` is the storage of ``normal_blocks``: ``A[k][d]`` is the block (k, k - d).
    Returns the inverses ``Li[k]`` of the diagonal blocks of the factor and the
    blocks ``Lf[k][d]`` (k, k - d), d >= 1, of the factor (``Lf[k][0]`` is None).
    The loop over blocks is unrolled and every block is a separate array, so no
    block is ever copied out of a stacked array, and the explicit inverses make the
    solves matrix-vector products.
    """
    K = len(A)
    Li = [None] * K
    Lf = [None] * K
    for k in range(K):
        w = len(A[k]) - 1
        Lk = [None] * (w + 1)
        for d in range(w, 0, -1):  # columns j = k - d, left to right
            j = k - d
            S = A[k][d]
            for i in range(k - w, j):  # blocks left of j in row k
                if 0 < j - i < len(Lf[j]):
                    S = S - Lk[k - i] @ Lf[j][j - i].T
            Lk[d] = S @ Li[j].T
        S = A[k][0] + shift * jnp.eye(A[k][0].shape[0], dtype=A[k][0].dtype)
        for d in range(1, w + 1):
            S = S - Lk[d] @ Lk[d].T
        Lkk = jnp.linalg.cholesky(S)
        Li[k] = solve_triangular(Lkk, jnp.eye(S.shape[0], dtype=S.dtype), lower=True)
        Lf[k] = tuple(Lk)
    return tuple(Li), tuple(Lf)


@jit
def _block_chol_failed(Li):
    """Whether a block Cholesky factor is unusable because the matrix was singular.

    The factorization returns nan when a pivot is not positive, but a pivot at the
    level of rounding errors completes and gives a useless factor, so both count as
    a failure.
    """
    d = 1 / jnp.concatenate([jnp.diagonal(L) for L in Li])  # pivots of the factor
    nan = jnp.any(jnp.stack([jnp.any(jnp.isnan(L)) for L in Li]))
    dmax = jnp.max(jnp.abs(d))
    dmin = jnp.min(d)
    tol = d.size * jnp.finfo(d.dtype).eps
    return nan | jnp.any(jnp.isnan(d)) | (dmin**2 <= tol * dmax**2)


def _block_solve_unjitted(fac, rhs):
    Li, Lf = fac
    K = len(Li)
    y = [None] * K
    for k in range(K):
        r = rhs[k]
        for d in range(1, len(Lf[k])):
            r = r - Lf[k][d] @ y[k - d]
        y[k] = Li[k] @ r
    x = [None] * K
    for k in reversed(range(K)):
        r = y[k]
        for j in range(k + 1, K):
            if j - k < len(Lf[j]):
                r = r - x[j] @ Lf[j][j - k]
        x[k] = r @ Li[k]
    return tuple(x)


@jit
def _block_solve(fac, rhs):
    """Solve with the factor from ``_block_cholesky``; ``rhs`` is one vector per
    block (``BSplineStructure.to_blocks``)."""
    return _block_solve_unjitted(fac, rhs)


_PCG_CACHE = weakref.WeakKeyDictionary()


def _pcg(st):
    """Jitted preconditioned CG for (J.T@J + alpha*I) p = -g, cached per structure.

    The preconditioner is the block Cholesky factor (Ld, Lo) and the products with
    J.T@J are computed through J, so the accuracy is set by the condition number of
    J rather than J.T@J. With an exact factorization this converges in one or two
    steps (like iterative refinement). After a shift by delta it still resolves the
    directions with singular values below about sqrt(delta), which the shifted
    factor alone would damp.
    """
    if st in _PCG_CACHE:
        return _PCG_CACHE[st]
    ops = _ops(st)

    def normal(data, v, alpha):
        return ops["rmatvec"](data, ops["matvec"](data, v)) + alpha * v

    def apply(fac, r):
        return st.from_blocks(_block_solve_unjitted(fac, st.to_blocks(r)))

    @functools.partial(jit, static_argnums=5)
    def pcg(data, fac, g, alpha, tol, maxiter):
        p = apply(fac, -g)
        r = -g - normal(data, p, alpha)
        z = apply(fac, r)
        stop = tol * jnp.linalg.norm(g)

        def cond_fun(state):
            p, r, z, d, rz, k, ok = state
            return ok & (k < maxiter) & (jnp.linalg.norm(r) > stop)

        def body(state):
            p, r, z, d, rz, k, ok = state
            Ad = normal(data, d, alpha)
            dAd = d @ Ad
            ok = dAd > 0
            a = jnp.where(ok, rz / jnp.where(ok, dAd, 1.0), 0.0)
            p = p + a * d
            r = r - a * Ad
            z = apply(fac, r)
            rz_new = r @ z
            d = z + jnp.where(ok, rz_new / rz, 0.0) * d
            return p, r, z, d, rz_new, k + 1, ok

        state = (p, r, z, z, r @ z, 0, jnp.array(True))
        p, r, _, _, _, k, _ = while_loop(cond_fun, body, state)
        return p, k, jnp.linalg.norm(r) / jnp.linalg.norm(g)

    _PCG_CACHE[st] = pcg
    return pcg


def trust_region_step_block(
    f,
    J,
    A,
    trust_radius,
    initial_alpha,
    rtol=0.01,
    max_iter=10,
    cg_tol=1e-10,
    cg_maxiter=50,
    reuse_ratio=10.0,
    reuse_maxiter=30,
):
    """Solve min_p ||J p + f||^2, ||p|| <= trust_radius, with J.T@J block banded.

    Same algorithm as ``trust_region_step_exact_cho`` (Nocedal & Wright 4.3) with a
    block banded Cholesky factorization of ``J.T@J + alpha*I``. ``J.T@J`` is
    often singular or very ill conditioned, so the factorization is only used as the
    preconditioner of conjugate gradients whose products are computed through ``J``
    instead of ``J.T@J`` (see ``_pcg``), and the accuracy of the step depends on the
    condition number of ``J``. The factorization is shifted by at least a small
    ``delta`` just above the level of rounding errors, so it does not fail. With an
    exact factorization (``alpha >= delta``) the conjugate gradients are one or two
    steps of iterative refinement.

    Parameters
    ----------
    f : ndarray
        Residuals.
    J : CompressedJacobian
        Jacobian.
    A : tuple of tuples of ndarray
        Block banded ``J.T@J`` from ``J.normal_blocks()``.
    trust_radius : float
        Radius of the trust region.
    initial_alpha : float
        Initial guess for the Levenberg-Marquardt parameter.
    rtol : float
        Relative tolerance on the step length when the step is on the boundary.
    max_iter : int
        Maximum number of iterations for alpha.
    cg_tol : float
        Conjugate gradients stop when the residual of the normal equations is below
        ``cg_tol * norm(J.T@f)``.
    cg_maxiter : int
        Maximum number of conjugate gradient iterations per solve.
    reuse_ratio : float
        A factorization of ``J.T@J + s*I`` is reused as the preconditioner for a
        shift within a factor ``reuse_ratio`` of ``s``.
    reuse_maxiter : int
        Conjugate gradient iterations allowed with a reused factorization before a
        new one is computed.

    Returns
    -------
    p : ndarray
        Step.
    hits_boundary : bool
        Whether the step is on the boundary of the trust region.
    alpha : float
        Levenberg-Marquardt parameter of the step.

    """
    st = J.structure
    n = st.num_vars
    g = J.rmatvec(f)
    diag_max = jnp.max(jnp.concatenate([jnp.diagonal(row[0]) for row in A]))
    delta = 4 * n * jnp.finfo(g.dtype).eps * diag_max

    # Factorizations and the alpha=0 step are kept on J, so the steps after a
    # rejected one (same J, smaller radius) reuse them.
    cache = J.__dict__.setdefault("_tr_cache", {})
    if cache.get("blocks") is not A:
        cache.clear()
        cache["blocks"] = A
    pcg = _pcg(st)

    def factor(shift):
        fac = _block_cholesky(A, shift)
        for _ in range(3):
            if not bool(_block_chol_failed(fac[0])):
                break
            # can only happen through rounding errors in A
            shift = 100 * shift
            fac = _block_cholesky(A, shift)
        cache["factor"] = (float(shift), fac)
        return fac

    def solve(alpha):
        # The factorization is only a preconditioner, so it can use a shift of at
        # least delta: B + alpha*I can be singular to working precision when alpha
        # is below delta, and the conjugate gradients make up for the difference.
        # A factorization with a shift within a factor reuse_ratio of the one
        # wanted is reused as the preconditioner: the conjugate gradients then take
        # a few more iterations (each one a product with J and J.T and a solve
        # with the factor), which costs much less than a new factorization.
        shift = float(jnp.maximum(alpha, delta))
        old = cache.get("factor")
        if old is not None and old[0] / reuse_ratio <= shift <= old[0] * reuse_ratio:
            fac = old[1]
            p, _, res = pcg(J.data, fac, g, alpha, cg_tol, reuse_maxiter)
            if float(res) <= cg_tol:
                return p, fac, True
        fac = factor(shift)
        p, _, _ = pcg(J.data, fac, g, alpha, cg_tol, cg_maxiter)
        return p, fac, False

    if "newton" not in cache:
        cache["newton"] = solve(0.0)[0]
    p = cache["newton"]
    if bool(jnp.all(jnp.isfinite(p))) and float(jnp.linalg.norm(p)) <= trust_radius:
        return p, False, 0.0

    alpha_upper = float(jnp.linalg.norm(g)) / trust_radius
    alpha_lower = 0.0
    alpha = float(np.clip(initial_alpha, alpha_lower, alpha_upper))
    for _ in range(max_iter):
        p, fac, reused = solve(alpha)
        p_norm = float(jnp.linalg.norm(p))
        phi = p_norm - trust_radius
        if phi < 0:
            alpha_upper = alpha
        else:
            alpha_lower = alpha
        if abs(phi) <= rtol * trust_radius:
            break
        # ||q||^2 = p.T @ inv(J.T@J + alpha*I) @ p
        if reused:  # the factorization is not the one of this alpha: use CG
            q = pcg(J.data, fac, -p, alpha, 1e-6, reuse_maxiter)[0]
        else:
            q = st.from_blocks(_block_solve(fac, st.to_blocks(p)))
        q_norm2 = float(p @ q)
        alpha += p_norm**2 / q_norm2 * phi / trust_radius
        alpha = float(np.clip(alpha, alpha_lower, alpha_upper))
    p = p * (trust_radius / jnp.linalg.norm(p))
    return p, True, alpha
