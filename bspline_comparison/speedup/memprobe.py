"""Run timed_solve.py under an RSS watcher: log peak RSS per labelled phase, exit at a cap."""
import os, sys, threading, time, runpy, traceback
CAP=float(os.environ.get("CAP_GB","8.5"))*1e9
phase=["start"]; peak={}
def rss():
    with open("/proc/self/statm") as f: return int(f.read().split()[1])*os.sysconf("SC_PAGE_SIZE")
def watch():
    while True:
        r=rss(); p=phase[0]; peak[p]=max(peak.get(p,0),r)
        if r>CAP:
            print("CAP HIT in phase", p, "rss", r/1e9, flush=True)
            for f in traceback.format_stack(sys._current_frames()[threading.main_thread().ident])[-45:]: print(f, end="")
            print("peaks", {k: round(v/1e9,2) for k,v in peak.items()}, flush=True); os._exit(3)
        time.sleep(0.05)
threading.Thread(target=watch, daemon=True).start()
import jax
import desc.optimize._bspline_structure as bs, desc.optimize.least_squares as lsq
from desc.optimize._constraint_wrappers import LinearConstraintProjection as LCP
def tag(mod, attr, name):
    f=getattr(mod, attr)
    def g(*a, **k):
        old=phase[0]; phase[0]=name
        try:
            out=f(*a, **k)
            try: jax.block_until_ready(out if not hasattr(out,"data") else out.data)
            except Exception: pass
            return out
        finally:
            print("  leave", name, "rss", round(rss()/1e9,2), "peak", round(peak.get(name,0)/1e9,2), flush=True); phase[0]=old
    setattr(mod, attr, g)
tag(LCP,"build","lcp_build"); tag(LCP,"jac_scaled_error_compressed","jac")
tag(bs.CompressedJacobian,"normal_blocks","normal"); tag(bs,"_block_cholesky","chol")
tag(lsq,"trust_region_step_block","tr_step")
import desc.optimize._bspline_factored as bf
tag(bf.FactoredJacobian,"__call__","factored_call")
from desc.objectives.objective_funs import ObjectiveFunction as OF
tag(OF,"jvp_scaled_error","jvp")
tag(LCP,"compute_scaled_error","lcp_f"); tag(bs.CompressedJacobian,"__init__","cj_init"); tag(bs.CompressedJacobian,"matvec","cj_matvec")
tag(LCP,"recover","recover")

import atexit; atexit.register(lambda: print("peaks", {k: round(v/1e9,2) for k,v in peak.items()}, flush=True))
sys.argv=["timed_solve.py"]+sys.argv[1:]
runpy.run_path("timed_solve.py", run_name="__main__")
