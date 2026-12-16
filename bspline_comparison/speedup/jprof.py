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
import time
from desc.optimize._bspline_factored import FactoredJacobian
fj=lcp._factored
def t(fn, n=3):
    jax.block_until_ready(fn()); ts=[]
    for _ in range(n):
        t0=time.time(); jax.block_until_ready(fn()); ts.append(time.time()-t0)
    return min(ts)
print("factored", t(lambda: fj(x)))
print("residual", t(lambda: obj.compute_scaled_error(x)))
import desc.optimize._bspline_factored as bf
for cs in (64, 128):
    bf._CHUNK=cs; fj2=FactoredJacobian(obj, lcp._structure, lcp._feasible_tangents, lcp._compressed_tangents)
    print("chunk", cs, t(lambda: fj2(x), 2), flush=True)
