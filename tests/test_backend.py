"""Tests for backend functions."""

import subprocess
import sys

import numpy as np
import pynvml
import pytest

import desc
from desc.backend import (
    _lstsq,
    jax,
    jnp,
    put,
    qr,
    qr_multiply,
    root,
    root_scalar,
    sign,
    solve_triangular,
    vmap,
)


@pytest.mark.unit
def test_put():
    """Test put function as replacement for fancy array indexing."""
    a = np.array([0, 0, 0])
    b = np.array([1, 2, 3])
    a = put(a, np.array([0, 1, 2]), np.array([1, 2, 3]))
    np.testing.assert_array_equal(a, b)


@pytest.mark.unit
def test_sign():
    """Test modified sign function to return +1 for x=0."""
    assert sign(4) == 1
    assert sign(0) == 1
    assert sign(-10.3) == -1


@pytest.mark.unit
def test_vmap():
    """Test lax numpy implementation of Python's map function."""
    a = np.arange(6)
    inputs = np.stack([a, a[::-1], -a])

    def f(x):
        return x[: x.size // 2] ** 3

    outputs = np.array([[0, 1, 8], [125, 64, 27], [0, -1, -8]])
    np.testing.assert_allclose(vmap(f)(inputs), outputs)
    np.testing.assert_allclose(vmap(f, out_axes=1)(inputs), outputs.T)


@pytest.mark.unit
def test_set_device_gpu_without_nvidia_driver(monkeypatch):
    """Test set_device("gpu") falls back to CPU without the NVIDIA driver."""

    def nvml_init():
        raise pynvml.NVMLError_LibraryNotFound()

    monkeypatch.setattr(pynvml, "nvmlInit", nvml_init)
    monkeypatch.setattr(desc, "config", {"kind": None})
    for key in ["JAX_PLATFORMS", "CUDA_DEVICE_ORDER"]:
        monkeypatch.delenv(key, raising=False)
    with pytest.warns(UserWarning, match="No usable NVIDIA driver"):
        desc.set_device("gpu")
    assert desc.config["kind"] == "cpu"


@pytest.mark.unit
def test_set_device_gpu_without_jax_gpu(monkeypatch):
    """Test DESC falls back to CPU with a warning if JAX finds no GPU."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    code = "import desc; desc.config['kind'] = 'gpu'; import desc.backend; "
    code += "print(desc.config['kind'])"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout == "cpu\n", out.stderr
    assert "JAX failed to detect GPU" in out.stderr


@pytest.mark.unit
def test_root():
    """Test root and its derivative works properly."""

    def fun(x, a):
        return a * x - 1

    def find_root(a):
        x0 = jnp.zeros_like(a)
        xk = root(fun, x0, args=(a,))
        return xk

    def find_root_full(a):
        x0 = jnp.zeros_like(a)
        xk, aux = root(fun, x0, args=(a,), full_output=True)
        return xk, aux

    a = 2 * jnp.ones(10)
    x = find_root(a)
    x_full, _ = find_root_full(a)

    exact = 1 / a
    np.testing.assert_allclose(x, exact)
    np.testing.assert_allclose(x_full, exact)

    J = jax.jit(jax.jacfwd(find_root))(a)
    J_rev = jax.jit(jax.jacrev(find_root))(a)
    J_full, _ = jax.jit(jax.jacfwd(find_root_full))(a)
    J_full_rev, _ = jax.jit(jax.jacrev(find_root_full))(a)
    J_exact = jnp.diag(-1 / a**2)

    np.testing.assert_allclose(J, J_exact)
    np.testing.assert_allclose(J_full, J_exact)
    np.testing.assert_allclose(J_rev, J_exact)
    np.testing.assert_allclose(J_full_rev, J_exact)


@pytest.mark.unit
def test_root_scalar():
    """Test root_scalar and its derivative works properly."""

    def fun(x, a):
        return a * x - 1

    def find_root(a):
        x0 = 0.0
        xk = root_scalar(fun, x0, args=(a,))
        return xk

    def find_root_full(a):
        x0 = 0.0
        xk, aux = root_scalar(fun, x0, args=(a,), full_output=True)
        return xk, aux

    a = 2.0
    x = find_root(a)
    x_full, _ = find_root_full(a)

    exact = 1 / a
    np.testing.assert_allclose(x, exact)
    np.testing.assert_allclose(x_full, exact)

    J = jax.jit(jax.jacfwd(find_root))(a)
    J_rev = jax.jit(jax.jacrev(find_root))(a)
    J_full, _ = jax.jit(jax.jacfwd(find_root_full))(a)
    J_full_rev, _ = jax.jit(jax.jacrev(find_root_full))(a)
    J_exact = -1 / a**2

    np.testing.assert_allclose(J, J_exact)
    np.testing.assert_allclose(J_full, J_exact)
    np.testing.assert_allclose(J_rev, J_exact)
    np.testing.assert_allclose(J_full_rev, J_exact)


@pytest.mark.unit
def test_lstsq():
    """Test cholesky factorization of least squares solution."""
    rng = np.random.default_rng(seed=0)

    # tall
    A = rng.standard_normal((10, 5))
    b = rng.standard_normal(10)
    np.testing.assert_allclose(
        _lstsq(A, b), np.linalg.lstsq(A, b, rcond=None)[0], rtol=1e-6
    )
    # wide
    A = rng.standard_normal((5, 10))
    b = rng.standard_normal(5)
    np.testing.assert_allclose(
        _lstsq(A, b), np.linalg.lstsq(A, b, rcond=None)[0], rtol=1e-6
    )
    # square
    A = rng.standard_normal((5, 5))
    b = rng.standard_normal(5)
    np.testing.assert_allclose(
        _lstsq(A, b), np.linalg.lstsq(A, b, rcond=None)[0], rtol=1e-6
    )
    # scalar
    A = rng.standard_normal((1, 5))
    b = rng.standard_normal(1)
    np.testing.assert_allclose(
        _lstsq(A, b), np.linalg.lstsq(A, b, rcond=None)[0], rtol=1e-6
    )


@pytest.mark.unit
def test_set_device_gpu_uuid(monkeypatch):
    """Test set_device("gpu") with a GPU UUID or prefix in CUDA_VISIBLE_DEVICES."""
    import pynvml

    import desc

    uuids = ["GPU-0d1c6a5e-26f4-4b4c-9a51-3a2e1b7c8d90", "GPU-8f3e2d1c-0b9a-4f8e-8d7c"]
    mem = type("Memory", (), {"total": 1, "used": 0})
    monkeypatch.setattr(pynvml, "nvmlInit", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlShutdown", lambda: None)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetCount", lambda: 2)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetHandleByIndex", lambda i: i)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetUUID", lambda h: uuids[h])
    monkeypatch.setattr(pynvml, "nvmlDeviceGetMemoryInfo", lambda h, version: mem)
    monkeypatch.setattr(pynvml, "nvmlDeviceGetName", lambda h: f"GPU {h}")
    monkeypatch.setattr(desc, "config", {"kind": None})
    for key in ["JAX_PLATFORMS", "CUDA_DEVICE_ORDER"]:  # restored after the test
        monkeypatch.delenv(key, raising=False)
    # a UUID, a prefix as HTCondor sets, and an index
    for visible in [uuids[1], "GPU-8f3e", "1"]:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
        desc.set_device("gpu")
        assert desc.config["device"] == f"GPU 1 (id={visible})"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-")
    with pytest.raises(ValueError, match="matches 2 GPUs"):
        desc.set_device("gpu")


@pytest.mark.unit
@pytest.mark.parametrize(
    "m, n",
    [
        (100, 20),  # tall
        (20, 100),  # wide
        (50, 50),  # square
        (600, 260),  # tall, and has more than nb columns
    ],
)
@pytest.mark.parametrize("cond", [None, 1e8])
def test_qr_multiply(m, n, cond):
    """Test qr_multiply matches forming Q explicitly."""

    def _qr_multiply_ref(a, c, mode="right"):
        """Reference qr_multiply that forms Q explicitly."""
        Q, R = qr(a, mode="economic")
        if mode == "right":
            cq = Q.T @ c if c.ndim == 1 else c @ Q
        else:
            cq = Q @ c
        return cq, R

    rng = np.random.default_rng(seed=0)
    k = min(m, n)

    if cond is None:
        # gaussian matrices are usually well conditioned
        A = rng.standard_normal((m, n))
    else:
        # create some ill conditioned matrix using reverse SVD
        # this is still full rank
        U = np.linalg.qr(rng.standard_normal((m, k)))[0]
        V = np.linalg.qr(rng.standard_normal((n, k)))[0]
        A = (U * np.logspace(0, -np.log10(cond), k)) @ V.T
    b = rng.standard_normal(m)
    print(
        f"Running {m=} {n=} {cond=}, actual condition number is {np.linalg.cond(A):.3e}"
    )

    # mode="right" with 1D c is Q.T@b
    Qtb, R = qr_multiply(A, b, mode="right")
    Qtb_ref, R_ref = _qr_multiply_ref(A, b, mode="right")
    assert R.shape == (k, n)
    np.testing.assert_allclose(R, R_ref, rtol=1e-12, atol=1e-12 * np.abs(A).max())
    np.testing.assert_allclose(Qtb, Qtb_ref, rtol=1e-10, atol=1e-10)

    # mode="right" with 2D c is c@Q
    C = rng.standard_normal((3, m))
    CQ, _ = qr_multiply(A, C, mode="right")
    np.testing.assert_allclose(CQ, _qr_multiply_ref(A, C, "right")[0], atol=1e-10)

    # mode="left" is Q@c, with c=I recovers Q
    Q, _ = qr_multiply(A, np.eye(k), mode="left")
    np.testing.assert_allclose(Q, _qr_multiply_ref(A, np.eye(k), "left")[0], atol=1e-10)
    np.testing.assert_allclose(Q.T @ Q, np.eye(k), atol=1e-10)
    np.testing.assert_allclose(Q @ R, A, atol=1e-10 * np.abs(A).max())
    y = rng.standard_normal(k)
    Qy, _ = qr_multiply(A, y, mode="left")
    np.testing.assert_allclose(Qy, _qr_multiply_ref(A, y, "left")[0], atol=1e-10)

    # solve A@x = b
    if m >= n:
        x = solve_triangular(R, Qtb)
        x_ref = solve_triangular(R_ref, Qtb_ref)
    else:
        # for wide A, use the QR of A.T
        Q1, R1 = qr_multiply(A.T, np.eye(k), mode="left")
        Q1_ref, R1_ref = _qr_multiply_ref(A.T, np.eye(k), mode="left")
        x = Q1 @ solve_triangular(R1.T, b, lower=True)
        x_ref = Q1_ref @ solve_triangular(R1_ref.T, b, lower=True)
    x_np = np.linalg.lstsq(A, b, rcond=None)[0]
    np.testing.assert_allclose(x, x_ref, rtol=1e-8, atol=1e-8 * np.abs(x_np).max())
    np.testing.assert_allclose(x, x_np, rtol=1e-8, atol=1e-8 * np.abs(x_np).max())


@pytest.mark.unit
def test_cgroup_memory_limit(tmp_path):
    """The tightest memory limit on the process's cgroup and its parents counts."""
    from desc import _cgroup_memory_limit

    gib = 1024**3
    proc = tmp_path / "proc_cgroup"
    # cgroup v2, as in a Slurm job: limits on parents of the task, none on the task
    (tmp_path / "job" / "step" / "task").mkdir(parents=True)
    (tmp_path / "job" / "memory.max").write_text(f"{4 * gib}\n")
    (tmp_path / "job" / "step" / "memory.max").write_text(f"{8 * gib}\n")
    (tmp_path / "job" / "step" / "task" / "memory.max").write_text("max\n")
    proc.write_text("0::/job/step/task\n")
    assert _cgroup_memory_limit(str(proc), str(tmp_path)) == 4 * gib
    # cgroup v1 memory controller
    (tmp_path / "memory" / "job").mkdir(parents=True)
    (tmp_path / "memory" / "job" / "memory.limit_in_bytes").write_text(f"{gib}\n")
    proc.write_text("12:cpuset:/job\n4:memory:/job\n")
    assert _cgroup_memory_limit(str(proc), str(tmp_path)) == gib
    # no cgroup, and a line that is not a cgroup entry
    proc.write_text("0::/\n\n")
    assert _cgroup_memory_limit(str(proc), str(tmp_path)) == float("inf")
    assert _cgroup_memory_limit(str(tmp_path / "none")) == float("inf")


@pytest.mark.unit
def test_set_device_cpu_cgroup_limit(monkeypatch):
    """On CPU, the available memory is no more than the cgroup limit."""
    import desc

    if desc.config["kind"] != "cpu":
        pytest.skip("only on CPU")
    for key in ["kind", "device", "avail_mem"]:
        monkeypatch.setitem(desc.config, key, desc.config[key])
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setattr(desc, "_cgroup_memory_limit", lambda: 0.5 * 1024**3)
    desc.set_device("cpu")
    assert desc.config["avail_mem"] == 0.5


@pytest.mark.unit
def test_jax_available_memory(monkeypatch):
    """On a GPU, what is left in JAX's memory pool counts, not all free memory."""
    from desc import backend

    class FakeGPU:
        def __init__(self, stats):
            self.stats = stats

        def memory_stats(self):
            return self.stats

    gib = 1024**3
    monkeypatch.setitem(backend.desc_config, "avail_mem", 15.0)
    for stats, avail_mem in [
        ({"bytes_limit": 12 * gib, "bytes_in_use": gib}, 11),  # JAX's 75% pool
        ({"bytes_limit": 32 * gib, "bytes_in_use": 0}, 15),  # pool > free memory
        (None, 15),  # no pool, eg XLA_PYTHON_CLIENT_ALLOCATOR=platform
    ]:
        monkeypatch.setattr(backend.jax, "local_devices", lambda s=stats: [FakeGPU(s)])
        assert backend._jax_available_memory() == avail_mem
