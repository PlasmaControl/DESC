import sys, time, warnings; warnings.filterwarnings("ignore")
import numpy as np, jax, desc.examples
from desc.equilibrium import Equilibrium
from desc.objectives import ForceBalance, ObjectiveFunction, get_fixed_boundary_constraints, maybe_add_self_consistency
from desc.optimize._constraint_wrappers import LinearConstraintProjection
name=sys.argv[1]; Ls=int(sys.argv[2]); p=int(sys.argv[3]); cut=float(sys.argv[4]); nq=int(sys.argv[5]) if len(sys.argv)>5 else 2
ref=desc.examples.get(name)
eq=Equilibrium(L=Ls, L_grid=nq*Ls, radial_basis="bspline", spline_degree=p, spline_axis_power="full", spline_radial_cut=cut,
  Psi=ref.Psi, NFP=ref.NFP, sym=ref.sym, M=ref.M, N=ref.N, M_grid=ref.M_grid, N_grid=ref.N_grid, surface=ref.surface.copy(),
  pressure=ref.pressure, iota=ref.iota, current=ref.current, ensure_nested=False)
obj=ObjectiveFunction(ForceBalance(eq), jac_chunk_size=600); obj.build(verbose=0)
lin=ObjectiveFunction(maybe_add_self_consistency(eq, get_fixed_boundary_constraints(eq))); lin.build(verbose=0)
t0=time.time()
lcp=LinearConstraintProjection(obj, lin); lcp.build(verbose=0)
print("build", time.time()-t0, "colors", lcp.structure.num_colors, "vars", lcp._dim_x_reduced, "factored", lcp._factored is not None, flush=True)
fj=lcp._factored
print("fields", len(fj.field_keys), "surf", fj.surf_keys, "mixed cols", fj.mixed_cols.size)
x=lcp.x(eq)
# perturb x so derivatives are generic
x = x + 1e-3*np.random.default_rng(1).normal(size=x.size)*np.abs(x).max()*0
xf=lcp.recover(x)
t0=time.time(); D=jax.block_until_ready(fj(xf)); print("factored first", time.time()-t0, flush=True)
t0=time.time(); D=jax.block_until_ready(fj(xf)); print("factored", time.time()-t0, flush=True)
t0=time.time(); R=jax.block_until_ready(obj.jvp_scaled_error(lcp._compressed_tangents.T, xf)).T; print("jvp", time.time()-t0, flush=True)
err=np.abs(np.asarray(D)-np.asarray(R)).max()/np.abs(np.asarray(R)).max()
print("max rel err", err, "colwise worst", np.argmax(np.abs(np.asarray(D)-np.asarray(R)).max(axis=0)))
