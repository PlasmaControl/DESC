"""How much of (unconverged run - converged reference) is a pure poloidal-angle gauge change?
Fit: x_run - x_ref ~ G c (gauge directions at x_ref, linearised) + residual."""
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from desc.examples import get
import desc.io
from desc.grid import LinearGrid
name, fn = sys.argv[1], sys.argv[2]
ref = get(name)
run = desc.io.load(fn)
grid = LinearGrid(L=2 * ref.L, M=2 * ref.M, N=2 * ref.N + 1, NFP=ref.NFP, sym=False, axis=True)
d = ref.compute(["R_t", "Z_t", "lambda_t"], grid=grid)
rho, th, ze = np.asarray(grid.nodes).T
AR = ref.R_basis.evaluate(grid); AZ = ref.Z_basis.evaluate(grid); AL = ref.L_basis.evaluate(grid)
pR, pZ, pL = np.linalg.pinv(AR), np.linalg.pinv(AZ), np.linalg.pinv(AL)
cols = []
for m in range(0, ref.M + 1):
    for n in range(-ref.N, ref.N + 1):
        if m == 0 and n <= 0:
            continue
        for j in range(0, max(1, (ref.L - m) // 2)):
            om = rho**m * (1 - rho**2) * rho ** (2 * j) * np.sin(m * th - n * ref.NFP * ze)
            cols.append(np.concatenate([pR @ (d["R_t"] * om), pZ @ (d["Z_t"] * om), pL @ (om * (1 + d["lambda_t"]))]))
G = np.array(cols).T
# scale blocks by typical size so R,Z (m) and lambda (rad) are comparable: use minor radius
a = float(np.sqrt(abs(ref.Rb_lmn[np.argmax(np.abs(ref.Rb_lmn))]) * 0 + 1))
d1 = run.compute(["R", "Z", "lambda"], grid=grid); d0 = ref.compute(["R", "Z", "lambda"], grid=grid)
dx = np.concatenate([pR @ (d1["R"] - d0["R"]), pZ @ (d1["Z"] - d0["Z"]), pL @ (d1["lambda"] - d0["lambda"])])
c, *_ = np.linalg.lstsq(G, dx, rcond=None)
res = dx - G @ c
nR, nZ = len(ref.R_lmn), len(ref.Z_lmn)
def blk(v):
    return np.linalg.norm(v[:nR + nZ]), np.linalg.norm(v[nR + nZ:])
print(f"{name}: |dx| R,Z = {blk(dx)[0]:.2e} m, lambda = {blk(dx)[1]:.2e} rad")
print(f"  after removing best-fit gauge change: R,Z = {blk(res)[0]:.2e} m, lambda = {blk(res)[1]:.2e} rad")
print(f"  fraction of |dx|^2 explained by gauge: {1 - (res@res)/(dx@dx):.3f}")
