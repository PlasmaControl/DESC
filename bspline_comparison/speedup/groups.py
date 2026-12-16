import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, desc.examples
from desc.equilibrium import Equilibrium
from desc.objectives import ForceBalance, ObjectiveFunction, get_fixed_boundary_constraints, maybe_add_self_consistency
from desc.optimize._constraint_wrappers import LinearConstraintProjection
ref=desc.examples.get("NCSX")
for Ls,p in [(16,3),(16,5),(24,5)]:
    eq=Equilibrium(L=Ls, L_grid=2*Ls, radial_basis="bspline", spline_degree=p, spline_axis_power="full", spline_radial_cut=0.5,
      Psi=ref.Psi, NFP=ref.NFP, sym=ref.sym, M=ref.M, N=ref.N, M_grid=ref.M_grid, N_grid=ref.N_grid, surface=ref.surface.copy(),
      pressure=ref.pressure, iota=ref.iota, current=ref.current, ensure_nested=False)
    obj=ObjectiveFunction(ForceBalance(eq)); obj.build(verbose=0)
    lin=ObjectiveFunction(maybe_add_self_consistency(eq, get_fixed_boundary_constraints(eq))); lin.build(verbose=0)
    from desc.objectives.utils import factorize_linear_constraints
    from desc.optimize._bspline_structure import BSplineStructure
    lcp=LinearConstraintProjection(obj, lin); lcp._use_factored=False
    lcp.build(verbose=0); st=lcp.structure
    print(Ls,p,"vars",st.num_vars,"span",st.span,"per lo:",np.bincount(st.lo,minlength=Ls).tolist(), "global", st.num_global, flush=True)
