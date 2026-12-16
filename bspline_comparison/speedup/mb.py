import time, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
r, nc, b = 1478, 2828, 1911
X = jnp.asarray(np.random.rand(r, nc))
f = jax.jit(lambda X: X.T @ X)
f(X).block_until_ready(); t=time.time(); f(X).block_until_ready(); print("gemm", time.time()-t)
Xa = X[:, :2548]
f(Xa).block_until_ready(); t=time.time(); f(Xa).block_until_ready(); print("gemm active", time.time()-t)
Xf = Xa.astype(jnp.float32)
f(Xf).block_until_ready(); t=time.time(); f(Xf).block_until_ready(); print("gemm f32", time.time()-t)
p = jnp.asarray(np.random.permutation(2*b)[:nc])
g = jax.jit(lambda G, p: jnp.zeros((2*b,2*b)).at[p[:,None], p[None,:]].add(G))
G = f(X)
g(G,p).block_until_ready(); t=time.time(); g(G,p).block_until_ready(); print("scatter", time.time()-t)
A = jnp.asarray(np.random.rand(b,b)); A = A@A.T + b*jnp.eye(b)
c = jax.jit(jnp.linalg.cholesky); c(A).block_until_ready(); t=time.time(); c(A).block_until_ready(); print("chol b", time.time()-t)
mm = jax.jit(lambda C: C@C.T); mm(A).block_until_ready(); t=time.time(); mm(A).block_until_ready(); print("CCt b", time.time()-t)
from jax.scipy.linalg import solve_triangular
L = c(A); st = jax.jit(lambda L, E: solve_triangular(L, E, lower=True)); st(L,A).block_until_ready(); t=time.time(); st(L,A).block_until_ready(); print("trsm b", time.time()-t)
# matvec current style vs per-interval
data = jnp.asarray(np.random.rand(16*r, nc)); re = jnp.asarray(np.repeat(np.arange(16), r)); V = jnp.asarray(np.random.rand(16, nc))
mv = jax.jit(lambda d, V: jnp.sum(d*V[re], axis=1)); mv(data,V).block_until_ready(); t=time.time(); mv(data,V).block_until_ready(); print("matvec gather", time.time()-t)
d3 = data.reshape(16, r, nc)
mv2 = jax.jit(lambda d, V: jnp.einsum("erc,ec->er", d, V)); mv2(d3,V).block_until_ready(); t=time.time(); mv2(d3,V).block_until_ready(); print("matvec blocked", time.time()-t)
