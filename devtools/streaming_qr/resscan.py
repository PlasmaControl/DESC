"""One run of the resolution scan: dense or streaming lsq-exact, one JSON per run.

python resscan.py <precise_QH|NCSX> L M N <dense|stream> --chunk 200 --budget 2 --fold tp
"""

import argparse
import json
import os
import resource
import subprocess
import sys
import time
import traceback

os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
# without preallocation JAX still caps itself at 75% of the GPU unless told otherwise
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.97")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("case")
ap.add_argument("L", type=int)
ap.add_argument("M", type=int)
ap.add_argument("N", type=int)
ap.add_argument("solver", choices=["dense", "stream"])
ap.add_argument("--chunk", type=int, default=200)
ap.add_argument("--budget", type=float, default=2.0)
ap.add_argument("--fold", default="tp")
ap.add_argument("--tr", choices=["desc", "lean"], default="desc")
ap.add_argument(
    "--no-autotune", action="store_true", help="XLA_FLAGS=--xla_gpu_autotune_level=0"
)
ap.add_argument(
    "--setup-cpu",
    action="store_true",
    help="build the constraint projection on the CPU",
)
ap.add_argument("--fold-rows", type=int, default=None)
ap.add_argument("--maxiter", type=int, default=10)
ap.add_argument("--tag", default="")
ap.add_argument("--out", default="results/resscan")
a = ap.parse_args()
if a.no_autotune:
    os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=0"
os.makedirs(a.out, exist_ok=True)
base = f"{a.out}/{a.case}_{a.L}_{a.M}_{a.N}_{a.solver}_c{a.chunk}{a.tag}"

smi = ["nvidia-smi", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0")]
busy = subprocess.run(
    smi + ["--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
    capture_output=True,
    text=True,
).stdout.strip()
assert not busy, f"GPU in use: {busy}"
gpu = subprocess.run(
    smi + ["--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
    capture_output=True,
    text=True,
).stdout.strip()

import desc  # noqa: E402

desc.set_device("gpu")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import desc.examples  # noqa: E402
import desc.optimize.least_squares as ls  # noqa: E402
from desc.objectives import (  # noqa: E402
    ForceBalance,
    ObjectiveFunction,
    get_fixed_boundary_constraints,
    maybe_add_self_consistency,
)
from desc.optimize import LinearConstraintProjection  # noqa: E402

compile_s = [0.0]
jax.monitoring.register_event_duration_secs_listener(
    lambda name, dur, **kw: (
        compile_s.__setitem__(0, compile_s[0] + dur)
        if name.startswith("/jax/core/compile/")
        else None
    )
)
dev = jax.devices()[0]
assert dev.platform == "gpu"
commit = subprocess.run(
    ["git", "-C", os.path.dirname(desc.__file__), "rev-parse", "HEAD"],
    capture_output=True,
    text=True,
).stdout.strip()
res = dict(
    vars(a),
    gpu=gpu,
    devices=str(jax.devices()),
    jax=jax.__version__,
    cuda=getattr(dev.client, "platform_version", ""),
    desc=desc.__version__,
    commit=commit,
    host=os.uname().nodename,
    mem_limit=dev.memory_stats()["bytes_limit"],
    mem_fraction=os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"],
    ok=False,
)
smi_log = open(base + ".smi", "w")
sampler = subprocess.Popen(
    smi + ["--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "500"],
    stdout=smi_log,
)

phase = ["setup"]


def setphase(s):
    phase[0] = s


def timed(name, fn, store, key):
    def wrapped(*args, **kw):
        setphase(name)
        t = time.time()
        out = jax.block_until_ready(fn(*args, **kw))
        store.setdefault(key, []).append(time.time() - t)
        return out

    return wrapped


y = eqs = None
try:
    eq = desc.examples.get(a.case)
    # change_resolution keeps the example's grid unless told otherwise; 2x is DESC's default
    eq.change_resolution(a.L, a.M, a.N, L_grid=2 * a.L, M_grid=2 * a.M, N_grid=2 * a.N)
    obj = ObjectiveFunction(
        ForceBalance(eq), deriv_mode="batched", jac_chunk_size=a.chunk
    )
    cons = get_fixed_boundary_constraints(eq)
    T = {}
    if (
        a.setup_cpu
    ):  # nullspace from an economy SVD and Householder complement on the host
        from streamqr_gpu import svd_inv_null_host

        import desc.objectives.utils as ou

        ou.svd_inv_null = svd_inv_null_host
    if a.solver == "dense":
        ends, costs, last, tc = [], [], [None], []
        LC = LinearConstraintProjection
        jac0, fun0 = LC.jac_scaled_error, LC.compute_scaled_error
        jac_t, fun_t = timed("jacobian", jac0, T, "jac"), timed(
            "residual", fun0, T, "fun"
        )

        def fun(self, *args, **kw):
            f = fun_t(self, *args, **kw)
            last[0] = 0.5 * float(f @ f)
            return f

        def jac(self, *args, **kw):
            res.update(n=int(self._dim_x_reduced), m=int(self._dim_f))
            costs.append(last[0])
            J = jac_t(self, *args, **kw)
            ends.append(time.time())
            tc.append(compile_s[0])
            setphase("column scaling / after jacobian")
            return J

        LC.jac_scaled_error, LC.compute_scaled_error = jac, fun
        ls.qr_multiply = timed("qr", ls.qr_multiply, T, "qr")
        ls.trust_region_step_exact_qr = timed(
            "trust region", ls.trust_region_step_exact_qr, T, "tr"
        )
        t0 = time.time()
        eqs, info = eq.solve(
            objective=obj,
            constraints=cons,
            optimizer="lsq-exact",
            ftol=1e-8,
            xtol=1e-12,
            gtol=1e-12,
            maxiter=a.maxiter,
            verbose=3,
            copy=True,
        )
        res["t_solve"] = time.time() - t0
        assert obj._jac_chunk_size == a.chunk
        nit = len(ends) - 1
        res.update(nit=nit, nfev=int(info["nfev"]), message=str(info["message"]))
        t_end = [e - t0 for e in ends]
    else:
        from streamqr_gpu import StreamQRDevice, lsqtr_stream

        t0 = time.time()
        lc = LinearConstraintProjection(
            obj, ObjectiveFunction(maybe_add_self_consistency(eq, cons))
        )
        if a.setup_cpu:
            # DESC's nullspace SVD needs several n_full x n_full arrays; keep them on the host
            with jax.default_device(jax.devices("cpu")[0]):
                lc.build(verbose=0)
            Z, D, xp = (
                jax.device_put(np.asarray(v), dev)
                for v in (lc._feasible_tangents, lc._D, lc._xp)
            )
            lc._feasible_tangents, lc._D, lc._xp = Z, D, xp
            for h in (lc._project, lc._recover):
                h.feasible_tangents, h.D, h.xp = Z, D, xp
            del Z
        else:
            lc.build(verbose=0)
        res["peak_setup_gb"] = dev.memory_stats()["peak_bytes_in_use"] / 1e9
        res.update(n=int(lc._dim_x_reduced), m=int(lc._dim_f))
        y0 = lc.x(eq)
        sq = StreamQRDevice(
            lc, chunk=a.chunk, budget_gb=a.budget, fold=a.fold, fold_rows=a.fold_rows
        )
        res.update(
            groups=len(sq.rows),
            per_group=sq.per_group,
            p=sq.p,
            t_setup=time.time() - t0,
        )
        print(
            "groups",
            res["groups"],
            "rows per group",
            sq.p,
            "n",
            res["n"],
            "m",
            res["m"],
            flush=True,
        )
        t1 = time.time()
        y, hist, T, msg = lsqtr_stream(
            lc, y0, sq, maxiter=a.maxiter, tr_step=a.tr, phase=setphase
        )
        res["t_solve"] = time.time() - t0
        costs, nit = [h["cost"] for h in hist], len(hist) - 1
        t_end = [h["t"] + t1 - t0 for h in hist]
        res.update(nit=nit, nfev=T.pop("nfev"), message=msg)
    st = np.diff(t_end)
    res.update(
        costs=costs,
        cost=costs[-1],
        t_first_eval=t_end[0],
        t_steps=st.tolist(),
        t_step=float(np.mean(st[1:])) if len(st) > 1 else None,
        t_step_median=float(np.median(st[1:])) if len(st) > 1 else None,
        timing=T,
        compile_s=compile_s[0],
        ok=True,
    )
except Exception as e:
    txt = traceback.format_exc()
    print(txt)
    res.update(
        error=f"{type(e).__name__}: {str(e)[:400]}",
        traceback=txt[-3000:],
        failed_in=phase[0],
        oom="RESOURCE_EXHAUSTED" in txt or "ut of memory" in txt,
        timing=T if "T" in globals() else {},
        compile_s=compile_s[0],
    )

ms = dev.memory_stats()
res.update(
    peak_gb=ms["peak_bytes_in_use"] / 1e9,
    rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9,
)
sampler.terminate()
smi_log.close()
v = [float(l) for l in open(base + ".smi") if l.strip().replace(".", "").isdigit()]
res["smi_peak_gb"] = max(v, default=0) * 1.048576e-3
os.remove(base + ".smi")
if "n" in res:
    res.update(
        J_gb=8e-9 * res["m"] * res["n"], R_gb=8e-9 * res["n"] ** 2, nodes=res["m"] // 2
    )
json.dump(res, open(base + ".json", "w"), indent=1, default=float)
print(
    "RESULT",
    json.dumps(
        {
            k: res.get(k)
            for k in [
                "case",
                "L",
                "M",
                "N",
                "solver",
                "ok",
                "n",
                "m",
                "J_gb",
                "R_gb",
                "nit",
                "cost",
                "t_step",
                "t_solve",
                "compile_s",
                "peak_gb",
                "smi_peak_gb",
                "rss_gb",
                "failed_in",
                "message",
                "error",
            ]
        },
        default=float,
    ),
    flush=True,
)
if res["ok"]:  # after the peak is recorded
    try:
        if a.solver == "stream":
            row_check = float(sq.check(y0))
            res["row_check"] = row_check
            st = lc._objective.unpack_state(lc.recover(jnp.asarray(y)))
            while isinstance(st, (list, tuple)):
                st = st[0]
        else:
            st = eqs.params_dict
        np.savez(
            base + ".npz", **{k: np.asarray(st[k]) for k in ["R_lmn", "Z_lmn", "L_lmn"]}
        )
    except Exception as e:
        res["post_error"] = str(e)[:400]
    json.dump(res, open(base + ".json", "w"), indent=1, default=float)
    print("row_check", res.get("row_check"), res.get("post_error"))
