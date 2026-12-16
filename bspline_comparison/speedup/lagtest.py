import sys, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, jax, jax.numpy as jnp, desc.examples
from desc.equilibrium import Equilibrium
from desc.grid import LinearGrid
from desc.objectives import ForceBalance, ObjectiveFunction, get_fixed_boundary_constraints, maybe_add_self_consistency
from desc.optimize._constraint_wrappers import LinearConstraintProjection
from desc.optimize._bspline_structure import _block_cholesky, _pcg, trust_region_step_block
Ls,p=int(sys.argv[1]),int(sys.argv[2])
ref=desc.examples.get("NCSX")
eq=Equilibrium(L=Ls, L_grid=2*Ls, radial_basis="bspline", spline_degree=p, spline_axis_power="full", spline_radial_cut=0.5,
  Psi=ref.Psi, NFP=ref.NFP, sym=ref.sym, M=ref.M, N=ref.N, M_grid=ref.M_grid, N_grid=ref.N_grid, surface=ref.surface.copy(),
  pressure=ref.pressure, iota=ref.iota, current=ref.current, ensure_nested=False)
igrid=LinearGrid(rho=np.linspace(0,1,6*Ls+12)[1:], M=2*ref.M, N=2*ref.N, NFP=ref.NFP)
zd=ref.compute(["R","Z","lambda"], grid=igrid); eq.set_initial_guess(igrid, zd["R"], zd["Z"], zd["lambda"]); eq.axis=eq.get_axis()
obj=ObjectiveFunction(ForceBalance(eq), jac_chunk_size=600); obj.build(verbose=0)
lin=ObjectiveFunction(maybe_add_self_consistency(eq, get_fixed_boundary_constraints(eq))); lin.build(verbose=0)
lcp=LinearConstraintProjection(obj, lin); lcp.build(verbose=0)
st=lcp.structure; x=lcp.x(eq); pcg=_pcg(st)
real=jnp.asarray(np.arange(st.block_size)[None,:]<st.block_sizes[:,None])
def scaled(x):
    J=lcp.jac_scaled_error_compressed(x); d=1/np.maximum(np.asarray(J.column_norms()),1e-300)
    return J.scale_columns(jnp.asarray(d)), jnp.asarray(d)
J0,d0=scaled(x); f0=jnp.asarray(lcp.compute_scaled_error(x))
D,E=J0.normal_blocks()
xs=[x]
for radius in [1e2, 1e3, 1e4]:
    step,hit,alpha=trust_region_step_block(f0,J0,D,E,radius,1e-6)
    x1=x+d0*step
    f1=jnp.asarray(lcp.compute_scaled_error(x1))
    print(f"radius {radius:g} alpha {alpha:.2e} cost0 {0.5*float(f0@f0):.3e} cost1 {0.5*float(f1@f1):.3e}", flush=True)
    J1,d1=scaled(x1); g1=J1.rmatvec(f1)
    for a in [max(alpha,1e-8), 1e-4, 1e-2]:
        Ld,Lo=_block_cholesky(D,E,jnp.where(real,a,0.0))
        _,k,res=pcg(J1.data,Ld,Lo,g1,a,1e-10,300)
        D1,E1=J1.normal_blocks(); Ld1,Lo1=_block_cholesky(D1,E1,jnp.where(real,a,0.0))
        _,k1,res1=pcg(J1.data,Ld1,Lo1,g1,a,1e-10,300)
        print(f"   shift {a:.1e}: stale iters {int(k)} res {float(res):.1e} | fresh iters {int(k1)} res {float(res1):.1e}", flush=True)
