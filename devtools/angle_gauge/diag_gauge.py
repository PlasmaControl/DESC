"""Check whether poloidal-angle gauge directions are near-null directions of DESC's
force-balance Jacobian (after the fixed-boundary linear constraints are removed)."""
import sys, time
import numpy as np
from desc.examples import get
from desc.grid import LinearGrid
from desc.objectives import ObjectiveFunction, ForceBalance, get_fixed_boundary_constraints
from desc.optimize._constraint_wrappers import LinearConstraintProjection

name = sys.argv[1]
eq = get(name)
if len(sys.argv) > 2:
    L, M, N = map(int, sys.argv[2:5])
    eq.change_resolution(L=L, M=M, N=N, L_grid=2 * L, M_grid=2 * M, N_grid=2 * N)
    eq.solve(verbose=0, ftol=1e-4, maxiter=100)
print(name, "L M N", eq.L, eq.M, eq.N, "NFP", eq.NFP)
obj = ObjectiveFunction(ForceBalance(eq))
con = ObjectiveFunction(get_fixed_boundary_constraints(eq))
proj = LinearConstraintProjection(obj, con)
proj.build(verbose=0)
x0 = proj.x(eq)
t = time.time()
J = np.asarray(proj.jac_scaled_error(x0))
print("J shape", J.shape, "time", time.time() - t)
U, s, Vt = np.linalg.svd(J, full_matrices=False)
print("sigma max %.3e min %.3e cond %.3e" % (s[0], s[-1], s[0] / s[-1]))

# gauge directions: theta -> theta + omega, omega = rho^m (1-rho^2) rho^(2j) sin(m t - n NFP z)
grid = LinearGrid(L=3 * eq.L, M=3 * eq.M, N=3 * eq.N + 1, NFP=eq.NFP, sym=False, axis=True)
d = eq.compute(["R_t", "Z_t", "lambda_t"], grid=grid)
rho, th, ze = grid.nodes.T
AR = eq.R_basis.evaluate(grid); AZ = eq.Z_basis.evaluate(grid); AL = eq.L_basis.evaluate(grid)
pR, pZ, pL = np.linalg.pinv(AR), np.linalg.pinv(AZ), np.linalg.pinv(AL)
G = []
labels = []
for m in range(1, eq.M + 1):
    for n in range(-eq.N, eq.N + 1):
        for j in range(0, max(1, (eq.L - m) // 2)):
            om = rho**m * (1 - rho**2) * rho ** (2 * j) * np.sin(m * th - n * eq.NFP * ze)
            dR, dZ, dL = d["R_t"] * om, d["Z_t"] * om, om * (1 + d["lambda_t"])
            eq2 = eq.copy()
            eps = 1e-6
            eq2.R_lmn = eq.R_lmn + eps * pR @ dR
            eq2.Z_lmn = eq.Z_lmn + eps * pZ @ dZ
            eq2.L_lmn = eq.L_lmn + eps * pL @ dL
            g = (proj.x(eq2) - x0) / eps
            if np.linalg.norm(g) > 0:
                G.append(g); labels.append((m, n, j))
G = np.array(G).T  # (n_red, n_gauge)
Q, _ = np.linalg.qr(G)
print("gauge dirs", G.shape[1], "of", J.shape[1], "reduced dofs")
# Rayleigh quotient of each gauge direction
rq = np.linalg.norm(J @ G, axis=0) / np.linalg.norm(G, axis=0)
print("||J g||/||g|| for gauge dirs: median %.3e max %.3e;  sigma median %.3e" % (np.median(rq), rq.max(), np.median(s)))
# percentile of gauge rayleigh quotients in the singular spectrum
pct = [np.mean(s < r) * 100 for r in rq]
print("gauge RQ percentile in sigma spectrum: median %.1f%%, max %.1f%%" % (np.median(pct), max(pct)))
# overlap: how much of the k smallest right singular vectors lies in gauge span
k = G.shape[1]
V = Vt.T
for kk in [k // 4, k // 2, k, 2 * k]:
    kk = max(kk, 1)
    Vs = V[:, -kk:]
    ov = np.linalg.norm(Q.T @ Vs) ** 2 / kk
    rnd = k / J.shape[1]
    print(f"smallest {kk:4d} sing vecs: frac in gauge span {ov:.3f} (random expectation {rnd:.3f})")
np.savez(f"/root/work/diag_{name}.npz", s=s, rq=rq)
print("singular values (ascending, first 40):", np.array2string(s[::-1][:40], precision=2))
for thr in [1e-10, 1e-6, 1e-4, 1e-3]:
    idx = s < thr * s[0]
    nk = idx.sum()
    if nk:
        Vs = V[:, idx]
        ov = np.linalg.norm(Q.T @ Vs) ** 2 / nk
        print(f"sigma < {thr:g} smax: {nk} vecs, frac in gauge span {ov:.3f}")
# which parameter blocks do the tiny vectors live in? recover to full x
order = np.argsort(rq)
print("gauge dirs sorted by RQ/smax (m,n,j):")
for i in list(order[:8]) + list(order[-4:]):
    print("  ", labels[i], "%.2e" % (rq[i] / s[0]), "pct %.1f" % pct[i])
lo = [i for i, l in enumerate(labels) if l[0] <= 3 and l[2] <= 1]
print("low-order (m<=3,j<=1) RQ/smax:", np.array2string(rq[lo] / s[0], precision=2))
