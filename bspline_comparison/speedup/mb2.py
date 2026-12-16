import time, numpy as np, jax, jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
from desc.optimize._bspline_structure import _block_solve
b=1911; K=6
A=np.random.default_rng(0).normal(size=(K,b,b)); L=np.tril(A)+b*np.eye(b)
Ld=jnp.asarray(L); Lo=jnp.asarray(A*0.01); r=jnp.asarray(np.random.default_rng(1).normal(size=(K,b)))
def T(f,*a,n=5):
    jax.block_until_ready(f(*a)); t=time.time()
    for _ in range(n): jax.block_until_ready(f(*a))
    return (time.time()-t)/n
print("block_solve", T(_block_solve, Ld, Lo, r))
f1=jax.jit(lambda L,v: solve_triangular(L,v,lower=True))
print("trsv one", T(f1, Ld[0], r[0]))
f2=jax.jit(lambda L,v: L@v)
print("gemv one", T(f2, Ld[0], r[0]))
f3=jax.jit(lambda L,v: jax.lax.linalg.triangular_solve(L,v[:,None],left_side=True,lower=True)[:,0])
print("lax trsv one", T(f3, Ld[0], r[0]))
f4=jax.jit(lambda L,v: solve_triangular(L,v,lower=True,trans=1))
print("trsv trans", T(f4, Ld[0], r[0]))
f5=jax.jit(lambda L,v: solve_triangular(L.T,v,lower=False))
print("trsv via .T", T(f5, Ld[0], r[0]))
def bs2(Ld, Lo, rhs):
    b = Ld.shape[1]
    Lleft = jnp.concatenate([jnp.zeros((1, b, b), dtype=Ld.dtype), Lo[:-1]])
    def fwd(yprev, x):
        Lkk, C, r = x
        y = solve_triangular(Lkk, r - C @ yprev, lower=True)
        return y, y
    _, y = jax.lax.scan(fwd, jnp.zeros(b, dtype=Ld.dtype), (Ld, Lleft, rhs))
    def bwd(xnext, x):
        Lkk, C, yk = x
        xk = solve_triangular(Lkk, yk - xnext @ C, lower=True, trans=1)
        return xk, xk
    _, x = jax.lax.scan(bwd, jnp.zeros(b, dtype=Ld.dtype), (Ld, Lo, y), reverse=True)
    return x
bs2j=jax.jit(bs2)
print("block_solve trans", T(bs2j, Ld, Lo, r))
print("diff", float(jnp.abs(bs2j(Ld,Lo,r)-_block_solve(Ld,Lo,r)).max()))
def bs3(Ld, Lo, rhs):
    K, b = rhs.shape
    ys=[]; y=None
    for k in range(K):
        r=rhs[k] if k==0 else rhs[k]-Lo[k-1]@y
        y=solve_triangular(Ld[k], r, lower=True); ys.append(y)
    xs=[None]*K; xn=None
    for k in reversed(range(K)):
        r=ys[k] if k==K-1 else ys[k]-xn@Lo[k]
        xn=solve_triangular(Ld[k], r, lower=True, trans=1); xs[k]=xn
    return jnp.stack(xs)
bs3j=jax.jit(bs3)
print("block_solve unrolled", T(bs3j, Ld, Lo, r))
print("diff", float(jnp.abs(bs3j(Ld,Lo,r)-_block_solve(Ld,Lo,r)).max()))
Li=jnp.linalg.inv(Ld)
def bs4(Li, Lo, rhs):
    K, b = rhs.shape
    ys=[]; y=None
    for k in range(K):
        r=rhs[k] if k==0 else rhs[k]-Lo[k-1]@y
        y=Li[k]@r; ys.append(y)
    xs=[None]*K; xn=None
    for k in reversed(range(K)):
        r=ys[k] if k==K-1 else ys[k]-xn@Lo[k]
        xn=r@Li[k]; xs[k]=xn
    return jnp.stack(xs)
bs4j=jax.jit(bs4)
print("block_solve inverse unrolled", T(bs4j, Li, Lo, r))
fi=jax.jit(lambda L: solve_triangular(L, jnp.eye(L.shape[0]), lower=True))
print("tri inverse one block", T(fi, Ld[0], n=2))
Lil=[Li[k] for k in range(6)]; Lol=[Lo[k] for k in range(6)]
def bs5(Li, Lo, rhs):
    K = len(Li)
    ys=[]; y=None
    for k in range(K):
        r=rhs[k] if k==0 else rhs[k]-Lo[k-1]@y
        y=Li[k]@r; ys.append(y)
    xs=[None]*K; xn=None
    for k in reversed(range(K)):
        r=ys[k] if k==K-1 else ys[k]-xn@Lo[k]
        xn=r@Li[k]; xs[k]=xn
    return jnp.stack(xs)
bs5j=jax.jit(bs5)
print("block_solve inverse list", T(bs5j, Lil, Lol, r))
