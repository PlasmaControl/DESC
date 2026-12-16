import sys, warnings, numpy as np, jax, jax.numpy as jnp; warnings.filterwarnings("ignore")
import desc.examples, desc.io
from desc.equilibrium import Equilibrium
from desc.objectives import ForceBalance, ObjectiveFunction, get_fixed_boundary_constraints, maybe_add_self_consistency
from desc.optimize._constraint_wrappers import LinearConstraintProjection
from desc.optimize._bspline_structure import CompressedJacobian
ref=desc.examples.get("NCSX")
eq=Equilibrium(L=16, L_grid=48, radial_basis="bspline", spline_degree=5, spline_axis_power="full", spline_radial_cut=0.5,
  Psi=ref.Psi, NFP=ref.NFP, sym=ref.sym, M=ref.M, N=ref.N, M_grid=ref.M_grid, N_grid=ref.N_grid, surface=ref.surface.copy(),
  pressure=ref.pressure, iota=ref.iota, current=ref.current, ensure_nested=False)
e0=desc.io.load(sys.argv[1]); eq.R_lmn=e0.R_lmn; eq.Z_lmn=e0.Z_lmn; eq.L_lmn=e0.L_lmn
obj=ObjectiveFunction(ForceBalance(eq), jac_chunk_size=600); obj.build(verbose=0)
lin=ObjectiveFunction(maybe_add_self_consistency(eq, get_fixed_boundary_constraints(eq))); lin.build(verbose=0)
lcp=LinearConstraintProjection(obj, lin); lcp.build(verbose=0)
xr=lcp.x(eq); x=lcp.recover(xr)
J=CompressedJacobian(lcp._structure, lcp._factored(x), local=True)
v=np.random.default_rng(0).normal(size=lcp._dim_x_reduced); Jv=J@v
f=lambda t: lcp.compute_scaled_error(xr+t*v)
f0=f(0.0); print("|f|max", float(jnp.max(jnp.abs(f0))), "|Jv|max", float(jnp.max(jnp.abs(Jv))))
for r in [1e-3,1e-4,1e-5,1e-6,1e-7,1e-8]:
    h=r*(np.linalg.norm(xr)+1)/np.linalg.norm(v)
    d1=(f(h)-f(-h))/(2*h); d2=(f(h/2)-f(-h/2))/h; rich=(4*d2-d1)/3
    e=lambda a: float(jnp.max(jnp.abs(Jv-a))/jnp.max(jnp.abs(a)))
    i=int(jnp.argmax(jnp.abs(Jv-rich)))
    print(f"{r:g} cd {e(d2):.2e} rich {e(rich):.2e} worst row {i} Jv {float(Jv[i]):.3e} rich {float(rich[i]):.3e}", flush=True)
