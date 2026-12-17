import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from desc.examples import get
from desc.objectives import ObjectiveFunction, ForceBalance, get_fixed_boundary_constraints, FixModeLambda
from desc.optimize._constraint_wrappers import LinearConstraintProjection
name = sys.argv[1]
eq = get(name)
for v in ["none", "lam0", "lam1", "lam2"]:
    con = get_fixed_boundary_constraints(eq)
    if v != "none":
        k = int(v[3:]); md = eq.L_basis.modes
        sel = (md[:, 0] > np.abs(md[:, 1]) + 2 * k) & ~((md[:, 1] == 0) & (md[:, 2] == 0))
        con = con + (FixModeLambda(eq, modes=md[sel]),)
    obj = ObjectiveFunction(ForceBalance(eq))
    proj = LinearConstraintProjection(obj, ObjectiveFunction(con)); proj.build(verbose=0)
    J = np.asarray(proj.jac_scaled_error(proj.x(eq)))
    s = np.linalg.svd(J, compute_uv=False)
    print(f"{name} {v}: dofs {J.shape[1]}, cond {s[0]/s[-1]:.1e}, #sigma<1e-6 smax {np.sum(s<1e-6*s[0])}, #sigma<1e-8 smax {np.sum(s<1e-8*s[0])}, smin/smax {s[-1]/s[0]:.1e}")
