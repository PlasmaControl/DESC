"""Time one residual and one Jacobian of the projected force balance problem.

Usage: python probe_profile.py NAME degree intervals nq [axis_power] [cut] [chunk]
(degree 0: Zernike with L=intervals, L_grid=nq)
"""
import json, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import jax
import desc.examples
from desc.equilibrium import Equilibrium
from desc.objectives import ForceBalance, ObjectiveFunction, get_fixed_boundary_constraints
from desc.objectives import maybe_add_self_consistency
from desc.optimize._constraint_wrappers import LinearConstraintProjection

name, p, Ls, nq = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
ap = sys.argv[5] if len(sys.argv) > 5 else "full"
ap = ap if ap == "full" else int(ap)
cut = float(sys.argv[6]) if len(sys.argv) > 6 else 0.0
chunk = sys.argv[7] if len(sys.argv) > 7 else "600"
chunk = None if chunk == "none" else int(chunk)
ref = desc.examples.get(name)
kw = dict(Psi=ref.Psi, NFP=ref.NFP, sym=ref.sym, M=ref.M, N=ref.N, M_grid=ref.M_grid,
          N_grid=ref.N_grid, surface=ref.surface.copy(), pressure=ref.pressure,
          iota=ref.iota, current=ref.current, ensure_nested=False)
if p == 0:
    eq = Equilibrium(L=Ls, L_grid=nq, spectral_indexing=ref.spectral_indexing, **kw)
else:
    eq = Equilibrium(L=Ls, L_grid=nq * Ls, radial_basis="bspline", spline_degree=p,
                     spline_axis_power=ap, spline_radial_cut=cut, **kw)
obj = ObjectiveFunction(ForceBalance(eq), jac_chunk_size=chunk)
obj.build(verbose=0)
cons = maybe_add_self_consistency(eq, get_fixed_boundary_constraints(eq))
lin = ObjectiveFunction(cons)
lin.build(verbose=0)
lcp = LinearConstraintProjection(obj, lin)
lcp.build(verbose=0)
x = lcp.x(eq)
st = lcp.structure


def tm(f, n=2):
    jax.block_until_ready(f())
    t0 = time.time()
    for _ in range(n):
        out = jax.block_until_ready(f())
    return (time.time() - t0) / n


t_f = tm(lambda: lcp.compute_scaled_error(x), 3)
if getattr(lcp, "_structure_jac", False):
    t_j = tm(lambda: lcp.jac_scaled_error_compressed(x).data, 1)
    ncol = st.num_colors
else:
    t_j = tm(lambda: lcp.jac_scaled_error(x), 1)
    ncol = lcp._dim_x_reduced
nodes = obj.objectives[0]._constants["transforms"]["grid"].num_nodes
print(json.dumps(dict(name=name, degree=p, L=Ls, nq=nq, cut=cut, chunk=chunk,
      modes=int(eq.R_basis.num_modes), nodes=int(nodes), dim_x=int(lcp._dim_x_reduced),
      dim_f=int(lcp.dim_f), jvps=int(ncol), t_f=t_f, t_jac=t_j,
      t_per_jvp_ms=1e3 * t_j / ncol)), flush=True)

# linear algebra of one trust region step on the banded path
if getattr(lcp, "_structure_jac", False) and len(sys.argv) > 8 and sys.argv[8] == "la":
    from desc.optimize._bspline_structure import (
        _block_cholesky, _pcg, trust_region_step_block)
    J = lcp.jac_scaled_error_compressed(x)
    f = lcp.compute_scaled_error(x)
    st = J.structure
    print("blocks", st.num_blocks, "block_size", st.block_size, "span", st.span, flush=True)
    t_nb = tm(lambda: J.normal_blocks(), 1)
    D, E = J.normal_blocks()
    real = jnp_real = np.arange(st.block_size)[None, :] < st.block_sizes[:, None]
    import jax.numpy as jnp
    sh = jnp.where(jnp.asarray(real), 1e-3 * float(jnp.max(jnp.diagonal(D, axis1=1, axis2=2))), 0.0)
    t_ch = tm(lambda: _block_cholesky(D, E, sh), 1)
    Ld, Lo = _block_cholesky(D, E, sh)
    g = J.rmatvec(f)
    pcg = _pcg(st)
    t_cg1 = tm(lambda: pcg(J.data, Ld, Lo, g, 0.0, 1e-10, 1)[0], 1)
    t_cg50 = tm(lambda: pcg(J.data, Ld, Lo, g, 0.0, 1e-10, 50)[0], 1)
    _, k, rel = pcg(J.data, Ld, Lo, g, 0.0, 1e-10, 50)
    t_mv = tm(lambda: J.rmatvec(J @ g), 3)
    t_step = tm(lambda: trust_region_step_block(f, J, D, E, 1e-3 * float(jnp.linalg.norm(x)), 0.0)[0], 1)
    print(json.dumps(dict(t_normal_blocks=t_nb, t_cholesky=t_ch, t_cg1=t_cg1, t_cg50=t_cg50,
          cg_iters=int(k), cg_rel=float(rel), t_matvec_pair=t_mv, t_tr_step=t_step)), flush=True)
