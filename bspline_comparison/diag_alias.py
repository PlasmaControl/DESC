"""Where does a solved equilibrium's force error live: radial or angular under-resolution?"""
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import desc.io
from desc.grid import LinearGrid, QuadratureGrid
from desc.objectives._equilibrium import _default_force_grid

eq = desc.io.load(sys.argv[1])
if isinstance(eq, (list, tuple)):
    eq = eq[-1]
print("L M N", eq.L, eq.M, eq.N, "grids", eq.L_grid, eq.M_grid, eq.N_grid, "basis", eq.radial_basis)
g0 = _default_force_grid(eq)
print("collocation nodes", g0.num_nodes, "rho nodes", g0.num_rho, "theta per full surface", g0.num_theta, "zeta", g0.num_zeta)


def fe(grid, tag):
    d = eq.compute(["|F|", "|grad(|B|^2)|/2mu0", "sqrt(g)"], grid=grid)
    w = np.abs(d["sqrt(g)"]) * grid.weights
    v = (d["|F|"] * w).sum() / (d["|grad(|B|^2)|/2mu0"] * w).sum()
    print("%-40s nodes %6d  <|F|>/<|gradp|> %.3e  rms(|F|/norm) at nodes %.3e" % (
        tag, grid.num_nodes, v,
        np.sqrt(np.mean(d["|F|"] ** 2)) / np.mean(d["|grad(|B|^2)|/2mu0"])), flush=True)


fe(g0, "own collocation grid")
qL, qM, qN = 2 * 24 + 1, 2 * eq.M_grid, 2 * eq.N_grid
fe(QuadratureGrid(36, 18, 12, eq.NFP), "QuadratureGrid(36,18,12)")
fe(QuadratureGrid(72, 18, 12, eq.NFP), "QuadratureGrid(72,18,12) more radial")
fe(QuadratureGrid(36, 36, 24, eq.NFP), "QuadratureGrid(36,36,24) more angular")
fe(QuadratureGrid(72, 36, 24, eq.NFP), "QuadratureGrid(72,36,24)")
