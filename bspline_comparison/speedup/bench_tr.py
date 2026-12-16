import sys, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, jax, jax.numpy as jnp, desc.examples
from desc.equilibrium import Equilibrium
from desc.objectives import ForceBalance, ObjectiveFunction, get_fixed_boundary_constraints, maybe_add_self_consistency
from desc.optimize._constraint_wrappers import LinearConstraintProjection
from desc.optimize._bspline_structure import _block_cholesky, _pcg, CompressedJacobian
name=sys.argv[1]; Ls=int(sys.argv[2]); p=int(sys.argv[3]); cut=float(sys.argv[4]); nq=int(sys.argv[5]) if len(sys.argv)>5 else 2
ref=desc.examples.get(name)
eq=Equilibrium(L=Ls, L_grid=nq*Ls, radial_basis="bspline", spline_degree=p, spline_axis_power="full", spline_radial_cut=cut,
  Psi=ref.Psi, NFP=ref.NFP, sym=ref.sym, M=ref.M, N=ref.N, M_grid=ref.M_grid, N_grid=ref.N_grid, surface=ref.surface.copy(),
  pressure=ref.pressure, iota=ref.iota, current=ref.current, ensure_nested=False)
obj=ObjectiveFunction(ForceBalance(eq), jac_chunk_size=600); obj.build(verbose=0)
lin=ObjectiveFunction(maybe_add_self_consistency(eq, get_fixed_boundary_constraints(eq))); lin.build(verbose=0)
lcp=LinearConstraintProjection(obj, lin); lcp.build(verbose=0)
st=lcp.structure; x=lcp.x(eq)
def T(f, *a, n=3):
    r=jax.block_until_ready(f(*a)); t=time.time()
    for _ in range(n): r=jax.block_until_ready(f(*a))
    return r,(time.time()-t)/n
J=lcp.jac_scaled_error_compressed(x); J.block_until_ready()
print("local shape", J.data.shape, "blocks", st.num_blocks, st.block_size, "sizes", list(st.block_sizes), "dim_f", J.shape[0], "vars", st.num_vars, "colors", st.num_colors, "span", st.span, flush=True)
import numpy as _np
print("rows per interval", [r.size for r in st.elem_rows], "active per interval", list((_np.asarray(st.colmap)>=0).sum(1)), flush=True)
d=1/np.maximum(np.asarray(J.column_norms()),1e-300)
Jh=J.scale_columns(jnp.asarray(d))
f=jnp.asarray(lcp.compute_scaled_error(x))
v=jnp.asarray(np.random.default_rng(0).normal(size=st.num_vars))
_,t=T(Jh.matvec,v); print("matvec",t)
_,t=T(Jh.rmatvec,f); print("rmatvec",t)
t0=time.time(); A=jax.block_until_ready(Jh.normal_blocks()); print("normal_blocks first (compile)", time.time()-t0, flush=True)
A,t=T(Jh.normal_blocks,n=2); print("normal_blocks",t, flush=True)
g=Jh.rmatvec(f)
t0=time.time(); fac=jax.block_until_ready(_block_cholesky(A,1e-8)); print("chol first (compile)", time.time()-t0, flush=True)
fac,t=T(_block_cholesky,A,1e-8,n=2); print("chol",t, flush=True)
pcg=_pcg(st)
for a in [1e-8,1e-4]:
    fac=_block_cholesky(A,a)
    t0=time.time(); pp,k,res=jax.block_until_ready(pcg(Jh.data,fac,g,a,1e-10,200)); print(f"pcg a={a} iters {int(k)} res {float(res):.1e} t {time.time()-t0:.2f}")
    for r in [2,10]:
        t0=time.time(); pp,k,res=jax.block_until_ready(pcg(Jh.data,fac,g,a*r,1e-10,200)); print(f"   stale x{r} iters {int(k)} res {float(res):.1e} t {time.time()-t0:.2f}")
