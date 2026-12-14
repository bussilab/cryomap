"""Array backends (numpy, torch, cupy, jax) behind the array API standard."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import numpy as np
from array_api_compat import (
    array_namespace,
    is_array_api_obj,
    is_cupy_array,
    is_jax_array,
    is_numpy_array,
    is_torch_array,
    to_device,
)
from array_api_compat import device as get_device

BACKENDS = ("numpy", "torch", "cupy", "jax")


class BackendUnavailableError(RuntimeError):
    """A backend is not installed or a device is not available."""


def require_backend(name: str) -> ModuleType:
    """Import and return the module of backend `name`."""
    if name not in BACKENDS:
        raise ValueError(f"Unknown backend '{name}'. Choose from {BACKENDS}.")
    try:
        return importlib.import_module(name)
    except ImportError as e:
        raise BackendUnavailableError(
            f"Backend '{name}' requested but '{name}' is not installed."
        ) from e


def _resolve_device(name: str, module: ModuleType, device: str | None) -> Any:
    kind, _, index = str(device or "default").lower().partition(":")
    kind = "cuda" if kind == "gpu" else kind
    index = int(index or 0)
    unavailable = BackendUnavailableError(
        f"Device '{device}' is not available for backend '{name}'."
    )

    if name == "numpy":
        if kind not in ("default", "cpu"):
            raise unavailable
        return "cpu"

    if name == "torch":
        if kind in ("default", "cpu"):
            dev = module.device("cpu")
        else:
            dev = module.device(kind, index)
        try:
            module.empty(0, device=dev)
        except (RuntimeError, AssertionError) as e:
            raise unavailable from e
        return dev

    if name == "cupy":
        if kind not in ("default", "cuda"):
            raise unavailable
        try:
            n_devices = module.cuda.runtime.getDeviceCount()
        except module.cuda.runtime.CUDARuntimeError as e:
            raise unavailable from e
        if index >= n_devices:
            raise unavailable
        return module.cuda.Device(index)

    # jax
    try:
        return module.devices(None if kind == "default" else kind)[index]
    except (RuntimeError, IndexError) as e:
        raise unavailable from e


@dataclass(frozen=True)
class Backend:
    """Array namespace `xp` of a backend, and a device."""

    name: str
    xp: ModuleType
    device: Any

    @property
    def index_dtype(self):
        """Default integer dtype for indexing."""
        try:
            info = self.xp.__array_namespace_info__()
            return info.default_dtypes(device=self.device)["indexing"]
        except (AttributeError, TypeError):
            return self.xp.int64

    def asarray(self, x, dtype=None):
        """Convert an array-like, or an array of any backend, to this backend.

        Arrays of this backend keep their autograd graph; arrays of other
        backends are copied through numpy (dropping autograd).
        """
        if isinstance(dtype, str):
            dtype = getattr(self.xp, dtype)
        if is_array_api_obj(x):
            if backend_of(x).name == self.name:
                if dtype is not None:
                    x = self.xp.astype(x, dtype, copy=False)
                return to_device(x, self.device)
            x = to_numpy(x)
        if self.name == "jax":
            import jax

            return jax.device_put(self.xp.asarray(x, dtype=dtype), self.device)
        if self.name == "cupy":
            with self.device:
                return self.xp.asarray(x, dtype=dtype)
        return self.xp.asarray(x, dtype=dtype, device=self.device)

    def asindex(self, x):
        """Convert `x` to an index array on this backend."""
        return self.asarray(x, self.index_dtype)


def get_backend(name: str = "numpy", device: str | None = None) -> Backend:
    """Backend `name` on `device` (e.g. "cpu", "cuda:1"; default device if None).

    Raises `BackendUnavailableError` if it is not installed or the device is not
    available.
    """
    module = require_backend(name)
    if name == "jax":
        xp = module.numpy
    else:
        xp = importlib.import_module(f"array_api_compat.{name}")
    return Backend(name, xp, _resolve_device(name, module, device))


_IS_ARRAY = {
    "numpy": is_numpy_array,
    "torch": is_torch_array,
    "cupy": is_cupy_array,
    "jax": is_jax_array,
}


def backend_of(x) -> Backend:
    """Backend and device of array `x`."""
    for name, is_array in _IS_ARRAY.items():
        if is_array(x):
            return Backend(name, array_namespace(x), get_device(x))
    raise TypeError(f"Unsupported array type {type(x).__name__}")


def to_numpy(x) -> np.ndarray:
    """Copy `x` to a numpy array (detached from autograd)."""
    if is_torch_array(x):
        return x.detach().cpu().numpy()
    if is_cupy_array(x):
        return x.get()
    return np.asarray(x)


def index_add(target, index, values):
    """Out-of-place ``target[index] += values`` for 1D arrays.

    Repeated indices accumulate. Differentiable on torch and jax.
    """
    name = backend_of(target).name
    if name == "torch":
        return target.index_add(0, index, values)
    if name == "jax":
        return target.at[index].add(values)
    lib = np if name == "numpy" else importlib.import_module("cupy")
    counts = lib.bincount(index, weights=values, minlength=target.shape[0])
    return target + counts.astype(target.dtype, copy=False)


def logsumexp(x, axis=None, keepdims=False):
    """Numerically stable ``log(sum(exp(x)))``, allowing ``-inf`` entries."""
    xp = array_namespace(x)
    m = xp.max(x, axis=axis, keepdims=True)
    m = xp.where(xp.isfinite(m), m, xp.zeros_like(m))
    out = xp.log(xp.sum(xp.exp(x - m), axis=axis, keepdims=True)) + m
    if not keepdims:
        out = xp.squeeze(out, axis=axis) if axis is not None else xp.reshape(out, ())
    return out


def softmax(x, axis=-1):
    """``exp(x)`` normalized along `axis`."""
    return array_namespace(x).exp(x - logsumexp(x, axis=axis, keepdims=True))
