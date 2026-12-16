"""Span and colour count of the banded structure for a B-spline equilibrium.

Usage: python probe_span.py NAME intervals degree cut
"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, desc.examples
from desc.equilibrium import Equilibrium
from desc.objectives import ForceBalance, ObjectiveFunction, get_fixed_boundary_constraints, maybe_add_self_consistency
from desc.optimize._constraint_wrappers import LinearConstraintProjection
name=sys.argv[1]; Ls=int(sys.argv[2]); p=int(sys.argv[3]); cut=float(sys.argv[4])
ref=desc.examples.get(name)
eq=Equilibrium(L=Ls, L_grid=2*Ls, radial_basis="bspline", spline_degree=p, spline_axis_power="full", spline_radial_cut=cut,
  Psi=ref.Psi, NFP=ref.NFP, sym=ref.sym, M=ref.M, N=ref.N, M_grid=ref.M_grid, N_grid=ref.N_grid, surface=ref.surface.copy(),
  pressure=ref.pressure, iota=ref.iota, current=ref.current, ensure_nested=False)
obj=ObjectiveFunction(ForceBalance(eq)); obj.build(verbose=0)
lin=ObjectiveFunction(maybe_add_self_consistency(eq, get_fixed_boundary_constraints(eq))); lin.build(verbose=0)
lcp=LinearConstraintProjection(obj, lin); lcp.build(verbose=0)
st=lcp.structure
span=st.hi-st.lo+1
print("n", st.num_vars, "global", st.num_global, "colors", st.num_colors, "span max", span.max(), "hist", np.bincount(span))
T=np.asarray(lcp._feasible_tangents); nz=np.abs(T)>1e-12*np.abs(T).max()
long=np.where(span==span.max())[0][:5]
for key, idx in eq.x_idx.items():
    idx=np.asarray(idx)
    if idx.size: print(key, nz[idx][:, long].sum(axis=0))
idx=np.asarray(eq.x_idx["R_lmn"])
for j in long[:3]:
    rows=np.where(nz[idx][:, j])[0]
    print("var", j, "lo hi", st.lo[j], st.hi[j], "modes", eq.R_basis.modes[rows].tolist(), "supp", [tuple(np.asarray(a)[0] for a in eq.R_basis.radial_support(eq.R_basis.modes[r,0], eq.R_basis.modes[r,1])) for r in rows])
j=long[0]; col=T[:, j]; print("col max", np.abs(col).max(), "vals", np.sort(np.abs(col[np.abs(col)>0]))[:12])
# how many columns have tiny fill-in: entries between 1e-12 and 1e-8 relative to the column max
rel=np.abs(T)/np.abs(T).max(axis=0, keepdims=True)
print("cols with entries in (1e-12,1e-8) rel:", int(((rel>1e-12)&(rel<1e-8)).any(axis=0).sum()), "of", T.shape[1])
print("global T max", np.abs(T).max())
