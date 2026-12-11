"""Array placement and synchronized wall-clock timing for the Hayashi solvers."""

import os
import sys
from time import perf_counter

import numpy as np


def select_visible_gpu(gpu_id):
    """Expose one GPU, using the ordinal within any existing GPU allocation."""
    if gpu_id < 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        return
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        return
    devices = [device.strip() for device in visible.split(",") if device.strip() and device.strip() != "-1"]
    if gpu_id >= len(devices):
        raise ValueError(f"GPU {gpu_id} is outside CUDA_VISIBLE_DEVICES={visible!r}.")
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[gpu_id]


def cuda_module():
    """Open CUDA device 0 after the caller has restricted device visibility."""
    try:
        import cupy
    except ImportError as exc:
        raise RuntimeError("GPU physics requires CuPy. Install hayashi/requirements-gpu.txt.") from exc
    if cupy.cuda.runtime.getDeviceCount() != 1:
        raise RuntimeError("GPU physics expects exactly one visible CUDA device.")
    cupy.cuda.Device(0).use()
    return cupy


def array_module(array):
    cupy = sys.modules.get("cupy")
    return cupy if cupy is not None and isinstance(array, cupy.ndarray) else np


def to_host(array):
    xp = array_module(array)
    return array if xp is np else xp.asnumpy(array)


def device_name(xp):
    if xp is np:
        return "CPU"
    properties = xp.cuda.runtime.getDeviceProperties(xp.cuda.Device().id)
    name = properties["name"]
    return name.decode() if isinstance(name, bytes) else name


def synced_time(xp):
    if xp is not np:
        xp.cuda.get_current_stream().synchronize()
    return perf_counter()
