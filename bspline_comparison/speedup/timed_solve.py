"""Short instrumented spline solve: time per part of each iteration.
Usage: python timed_solve.py NAME degree L nq cut maxiter [init=stock] [pst=0,1] [stage=..]"""
import sys, time, json, warnings, collections
if "warn=1" not in sys.argv: warnings.filterwarnings("ignore")
import numpy as np, jax, desc.examples
from desc.equilibrium import Equilibrium
from desc.grid import LinearGrid
from desc.objectives import ForceBalance, ObjectiveFunction
import desc.optimize._bspline_structure as bs
import desc.optimize.least_squares as lsq
from desc.optimize._constraint_wrappers import LinearConstraintProjection as LCP
name=sys.argv[1]; p=int(sys.argv[2]); Ls=int(sys.argv[3]); nq=int(sys.argv[4]); cut=float(sys.argv[5]); maxiter=int(sys.argv[6])
opts=dict(a.split("=") for a in sys.argv[7:])
T=collections.defaultdict(float); C=collections.Counter()
def wrap(mod, attr, key, block=True):
    f=getattr(mod, attr)
    def g(*a, **k):
        t0=time.time(); out=f(*a, **k)
        if block: jax.block_until_ready(out if not hasattr(out,'data') else out.data)
        T[key]+=time.time()-t0; C[key]+=1; return out
    setattr(mod, attr, g)
wrap(LCP, "jac_scaled_error_compressed", "jac")
wrap(bs.CompressedJacobian, "normal_blocks", "normal_blocks")
wrap(bs, "_block_cholesky", "cholesky")
wrap(lsq, "trust_region_step_block", "tr_step")
_pcg=bs._pcg
def pcg_w(st):
    f=_pcg(st)
    def g(*a):
        t0=time.time(); out=jax.block_until_ready(f(*a)); T["pcg"]+=time.time()-t0; C["pcg"]+=1; C["pcg_iters"]+=int(out[1]); return out
    return g
bs._pcg=pcg_w
ref=desc.examples.get(name)
zern=opts.get("basis")=="zernike"
if zern:
  eq=Equilibrium(L=Ls, L_grid=nq, M=ref.M, N=ref.N, M_grid=ref.M_grid, N_grid=ref.N_grid, spectral_indexing=ref.spectral_indexing,
    Psi=ref.Psi, NFP=ref.NFP, sym=ref.sym, surface=ref.surface.copy(), pressure=ref.pressure, iota=ref.iota, current=ref.current, ensure_nested=False)
else:
 eq=Equilibrium(L=Ls, L_grid=nq*Ls, radial_basis="bspline", spline_degree=p, spline_axis_power="full", spline_radial_cut=cut,
  Psi=ref.Psi, NFP=ref.NFP, sym=ref.sym, M=ref.M, N=ref.N, M_grid=ref.M_grid, N_grid=ref.N_grid, surface=ref.surface.copy(),
  pressure=ref.pressure, iota=ref.iota, current=ref.current, ensure_nested=False)
if opts.get("init","stock").endswith(".h5"):
    import desc.io; e0=desc.io.load(opts["init"]); eq.R_lmn=e0.R_lmn; eq.Z_lmn=e0.Z_lmn; eq.L_lmn=e0.L_lmn; eq.axis=eq.get_axis()
elif opts.get("init","stock")=="stock":
    igrid=LinearGrid(rho=np.linspace(0,1,6*Ls+12)[1:], M=2*ref.M, N=2*ref.N, NFP=ref.NFP)
    zd=ref.compute(["R","Z","lambda"], grid=igrid); eq.set_initial_guess(igrid, zd["R"], zd["Z"], zd["lambda"]); eq.axis=eq.get_axis()
stages=[float(v) for v in opts.get("pst","1").split(",")]
t_all=0; nit=0
for k, ps in enumerate(stages):
    if k: 
        import gc; del obj, res; gc.collect(); jax.clear_caches(); gc.collect()
    pres=ref.pressure.copy(); pres.params=np.asarray(ref.pressure.params)*ps; eq.pressure=pres
    obj=ObjectiveFunction(ForceBalance(eq), jac_chunk_size=600); obj.build(verbose=0)
    T.clear(); C.clear()
    t0=time.time()
    _, res = eq.solve(objective=obj, ftol=float(opts.get("ftol",1e-8)), xtol=1e-12, gtol=1e-12,
        maxiter=maxiter if k==len(stages)-1 else int(opts.get("stage",25)), verbose=int(opts.get("verbose",1)),
        options={"tr_method":"qr" if zern else "banded"})
    dt=time.time()-t0; t_all+=dt; nit+=int(res["nit"])
    if "save" in opts: eq.save(opts["save"].replace(".h5", f"_stage{k}.h5"))
    print(json.dumps(dict(stage=ps, time=dt, nit=int(res["nit"]), nfev=int(res["nfev"]), cost=float(res["cost"]),
        parts={k_: round(v,2) for k_,v in T.items()}, counts=dict(C))), flush=True)
from desc.grid import QuadratureGrid
d=eq.compute(["<|F|>_vol","<|grad(|B|^2)|/2mu0>_vol"], grid=QuadratureGrid(2*ref.L_grid,2*ref.M_grid,2*ref.N_grid,ref.NFP))
print(json.dumps(dict(total=t_all, nit=nit, F_norm=float(d["<|F|>_vol"]/d["<|grad(|B|^2)|/2mu0>_vol"]))), flush=True)
if "save" in opts: eq.save(opts["save"])
