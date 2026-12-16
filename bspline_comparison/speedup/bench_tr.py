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
print("local shape", J.data.shape, "blocks", st.num_blocks, st.block_size, flush=True)
d=1/np.maximum(np.asarray(J.column_norms()),1e-300)
Jh=J.scale_columns(jnp.asarray(d))
f=jnp.asarray(lcp.compute_scaled_error(x))
v=jnp.asarray(np.random.default_rng(0).normal(size=st.num_vars))
_,t=T(Jh.matvec,v); print("matvec",t)
_,t=T(Jh.rmatvec,f); print("rmatvec",t)
(D,E),t=T(Jh.normal_blocks,n=2); print("normal_blocks",t, flush=True)
real=jnp.asarray(np.arange(st.block_size)[None,:]<st.block_sizes[:,None])
g=Jh.rmatvec(f)
diag_max=float(jnp.max(jnp.where(real,jnp.diagonal(D,axis1=1,axis2=2),0)))
delta=4*st.num_vars*np.finfo(float).eps*diag_max
print("diag_max",diag_max,"delta",delta)
pcg=_pcg(st)
for a0 in [1e-8*diag_max, 1e-5*diag_max, 1e-3*diag_max]:
    (Ld,Lo),t=T(_block_cholesky,D,E,jnp.where(real,a0,0.0),n=1); print(f"chol a0={a0:.2e}",t, flush=True)
    for ratio in [1,2,4,10,1/2,1/4,1/10]:
        a=a0*ratio
        t0=time.time(); pp,k,res=jax.block_until_ready(pcg(Jh.data,Ld,Lo,g,a,1e-10,200)); dt=time.time()-t0
        print(f"  alpha/a0={ratio:g} iters={int(k)} res={float(res):.1e} t={dt:.2f} |p|={float(jnp.linalg.norm(pp)):.4e}", flush=True)
