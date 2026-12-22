"""Step 0.1: correctness and speed of the QR folds on one resolution (NCSX 24/12/8)."""

import json
import os
import sys
import time

os.environ["JAX_ENABLE_X64"] = "1"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.97")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import desc

desc.set_device("gpu")
import jax
import jax.numpy as jnp
import numpy as np
from streamqr_gpu import StreamQRDevice

import desc.examples
from desc.backend import qr_multiply
from desc.objectives import *
from desc.objectives import maybe_add_self_consistency
from desc.optimize import LinearConstraintProjection

budgets = [float(b) for b in sys.argv[1].split(",")]
out = sys.argv[2]
eq = desc.examples.get("NCSX")
lc = LinearConstraintProjection(
    ObjectiveFunction(ForceBalance(eq), deriv_mode="batched", jac_chunk_size=200),
    ObjectiveFunction(
        maybe_add_self_consistency(eq, get_fixed_boundary_constraints(eq))
    ),
)
lc.build(verbose=0)
y = jnp.asarray(lc.x(eq))
J = lc.jac_scaled_error(y).block_until_ready()
f = lc.compute_scaled_error(y)
n = J.shape[1]
print("J", J.shape)
qr_multiply(J, f, mode="right")
t = time.time()
c0, R0 = jax.block_until_ready(qr_multiply(J, f, mode="right"))
tdense = time.time() - t


def norm_sign(R, c):
    s = np.sign(np.diag(R))
    return s[:, None] * R, s * c


def cmp(R, c, R0, c0):
    R, c = norm_sign(np.asarray(R), np.asarray(c))
    Rr, cr = norm_sign(np.asarray(R0), np.asarray(c0))
    return float(np.abs(R - Rr).max() / np.abs(Rr).max()), float(
        np.abs(c - cr).max() / np.abs(cr).max()
    )


# reference spread: host LAPACK dense QR of the same J against the GPU dense QR
import scipy.linalg as sla

A = np.column_stack([np.asarray(J), np.asarray(f)])
Rl = sla.qr(A, mode="r")[0][: n + 1]
rows = [
    dict(
        fold="LAPACK dense QR (reference spread)",
        budget=None,
        R_err=cmp(Rl[:n, :n], Rl[:n, n], R0, c0)[0],
        c_err=cmp(Rl[:n, :n], Rl[:n, n], R0, c0)[1],
    )
]
G0 = np.asarray(J.T @ J)
g0 = np.asarray(f @ J)
rows[0]["cond_R"] = float(
    np.linalg.cond(np.asarray(R0) / np.linalg.norm(np.asarray(R0), axis=0))
)
print(rows[0], "gpu dense qr", tdense, flush=True)
for b in budgets:
    for fold in sys.argv[3].split(","):
        sq = StreamQRDevice(lc, chunk=200, budget_gb=b, fold=fold)
        chk = sq.check(y)
        sq.factor(y)
        tm = {}
        for _ in range(3):
            R, c = sq.factor(y, tm)
        e = cmp(R, c, R0, c0)
        Rn = np.asarray(R)
        cn = np.asarray(c)
        rows.append(
            dict(
                fold=fold,
                budget=b,
                groups=len(sq.rows),
                p=sq.p,
                n=n,
                m=J.shape[0],
                row_check=chk,
                R_err=e[0],
                c_err=e[1],
                gram_err=float(np.abs(Rn.T @ Rn - G0).max() / np.abs(G0).max()),
                g_err=float(np.abs(Rn.T @ cn - g0).max() / np.abs(g0).max()),
                rows_s=min(tm["rows"]),
                qr_s=min(tm["qr"]),
                dense_qr_s=tdense,
            )
        )
        print(
            {
                k: (float(f"{v:.3g}") if isinstance(v, float) else v)
                for k, v in rows[-1].items()
            },
            flush=True,
        )
json.dump(rows, open(out, "w"), indent=1)
