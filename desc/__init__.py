"""DESC: a 3D MHD equilibrium solver and stellarator optimization suite."""

import importlib
import os
import sys
import warnings

import colorama
from termcolor import colored

from ._version import get_versions

__version__ = get_versions()["version"]
del get_versions

colorama.init()


__all__ = [
    "basis",
    "coils",
    "compute",
    "continuation",
    "derivatives",
    "equilibrium",
    "examples",
    "geometry",
    "grid",
    "io",
    "magnetic_fields",
    "objectives",
    "optimize",
    "particles",
    "perturbations",
    "plotting",
    "profiles",
    "random",
    "set_device",
    "transform",
    "vmec",
]


def __getattr__(name):
    if name in __all__:
        return importlib.import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_BANNER = r"""
 ____  ____  _____   ___
|  _ \| ___|/  ___|/ ___|
| | \ | |_  | (__ | |
| | | |  _| \___ \| |
| |_/ | |__  ___) | |___
|____/|____||____/ \____|

"""

BANNER = colored(_BANNER, "magenta")


config = {"device": None, "avail_mem": None, "kind": None}


def _cgroup_memory_limit(proc="/proc/self/cgroup", root="/sys/fs/cgroup"):
    """Tightest cgroup memory limit on this process, in bytes, or inf if none.

    Batch systems (e.g. Slurm, PBS) and containers limit the memory of a job with a
    cgroup, which ``psutil`` does not see. The limit can be on a parent of the
    process's own cgroup (Slurm sets it on the job, above its step and task), so
    the parents are read too. Both cgroup v2 and v1 are read.
    """
    limit = float("inf")
    try:
        with open(proc) as f:
            lines = f.read().splitlines()
    except OSError:
        return limit
    for line in lines:
        fields = line.split(":", 2)
        if len(fields) != 3:
            continue
        _, controllers, path = fields
        if controllers == "":  # cgroup v2
            base, name = root, "memory.max"
        elif "memory" in controllers.split(","):  # cgroup v1
            base, name = os.path.join(root, "memory"), "memory.limit_in_bytes"
        else:
            continue
        parts = [p for p in path.split("/") if p]
        for i in range(len(parts) + 1):
            try:
                with open(os.path.join(base, *parts[:i], name)) as f:
                    limit = min(limit, int(f.read()))
            except (OSError, ValueError):  # no such file, or "max"
                pass
    return limit


def set_device(kind="cpu", gpuid=None):
    """Sets the device to use for computation.

    Only affects JAX, the GPUs visible to non-JAX codes are not changed. Must be called
    before importing JAX or anything else from DESC.

    Parameters
    ----------
    kind : {``'cpu'``, ``'gpu'``, ``'tpu'``}
        Which device to use.
    gpuid : int, optional
        Index of the GPU to use among the visible ones. If ``None``, uses all visible
        GPUs.

    """
    if kind not in ["cpu", "gpu", "tpu"]:
        raise ValueError(f"kind must be 'cpu', 'gpu' or 'tpu', got {kind}")
    if "jax" in sys.modules and config["kind"] not in [None, kind]:
        warnings.warn(
            f"JAX has already been initialized on {config['kind']}, switching "
            f"to {kind} will have no effect. Call set_device before importing "
            "anything else from DESC."
        )

    config["kind"] = kind
    if kind == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
        import psutil

        config["device"] = "CPU"
        # in a batch job or a container, its cgroup memory limit applies as well
        config["avail_mem"] = (
            min(psutil.virtual_memory().available, _cgroup_memory_limit()) / 1024**3
        )
    else:
        os.environ.pop("JAX_PLATFORMS", None)
    if kind == "gpu":
        # so that the ids assigned by CUDA match those from nvidia-smi
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        # pynvml namespace is exposed through nvidia-ml-py
        from pynvml import (
            NVMLError,
            nvmlDeviceGetCount,
            nvmlDeviceGetHandleByIndex,
            nvmlDeviceGetMemoryInfo,
            nvmlDeviceGetName,
            nvmlDeviceGetUUID,
            nvmlInit,
            nvmlMemory_v2,
            nvmlShutdown,
        )

        try:
            nvmlInit()
        except NVMLError as e:
            # without a working NVIDIA driver, JAX can't use a GPU either
            warnings.warn(f"No usable NVIDIA driver ({e}), falling back to CPU")
            config["kind"] = None
            return set_device("cpu")
        try:
            visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
            visible = [i for i in visible if i.strip()]
            visible = visible or [str(i) for i in range(nvmlDeviceGetCount())]
            if gpuid is not None:
                if not 0 <= int(gpuid) < len(visible):
                    raise ValueError(
                        f"gpuid {gpuid} is out of range for the visible GPUs {visible}"
                    )
                os.environ["JAX_CUDA_VISIBLE_DEVICES"] = str(int(gpuid))
            # physical id of the first GPU JAX will use: an index, or a GPU UUID or
            # a unique prefix of one, as CUDA accepts
            idx = visible[0 if gpuid is None else int(gpuid)].strip()
            if idx.isdigit():
                handle = nvmlDeviceGetHandleByIndex(int(idx))
            else:
                handles = map(nvmlDeviceGetHandleByIndex, range(nvmlDeviceGetCount()))
                handles = [h for h in handles if nvmlDeviceGetUUID(h).startswith(idx)]
                if len(handles) != 1:
                    raise ValueError(
                        f"{idx} in CUDA_VISIBLE_DEVICES matches {len(handles)} GPUs"
                    )
                handle = handles[0]
            # Use nvmlMemory_v2 to account for system-reserved memory
            mem = nvmlDeviceGetMemoryInfo(handle, version=nvmlMemory_v2)
            config["device"] = f"{nvmlDeviceGetName(handle)} (id={idx})"
            config["avail_mem"] = (mem.total - mem.used) / 1024**3
        finally:
            nvmlShutdown()
    if kind == "tpu":
        config["device"] = "TPU"
