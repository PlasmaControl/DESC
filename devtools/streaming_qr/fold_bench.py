"""Time and peak memory of one GPU fold on random rows at the scan's sizes.

python fold_bench.py <fold: dense|tp> <nb> <n:p,n:p,...> <out.json>
"""

import json
import os
import sys
import time

os.environ.update(JAX_ENABLE_X64="1", XLA_PYTHON_CLIENT_PREALLOCATE="false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.97")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import desc

desc.set_device("gpu")
import jax
import jax.numpy as jnp
from streamqr_gpu import fold_dense, fold_tp

fold, nb = sys.argv[1], int(sys.argv[2])
f = fold_dense if fold == "dense" else lambda R, B: fold_tp(R, B, nb)
out = []
for s in sys.argv[3].split(","):
    n, p = map(int, s.split(":"))
    try:
        R = jnp.zeros((n, n))
        ts = []
        for i in range(3):
            B = jax.random.normal(jax.random.key(i), (n, p)).block_until_ready()
            t = time.time()
            R = f(R, B).block_until_ready()
            ts.append(time.time() - t)
            del B
        t = min(ts[1:])
    except Exception as e:
        t = str(e)[:100]
    R = B = None
    ms = jax.devices()[
        0
    ].memory_stats()  # peak is cumulative, so sizes go in ascending order
    out.append(
        dict(fold=fold, nb=nb, n=n, p=p, t=t, peak_gb=ms["peak_bytes_in_use"] / 1e9)
    )
    print(out[-1], flush=True)
json.dump(out, open(sys.argv[4], "w"), indent=1)
