"""Metrics comparing a `Grid` or a `GridEnsemble` with a single `Grid`.

They reduce over the voxels: a scalar for two grids, (F,) for an ensemble.
"""

from __future__ import annotations

from array_api_compat import array_namespace

from cryomap.grids.base import GridBase


def _compare(fn, a: GridBase, b: GridBase):
    if not (isinstance(a, GridBase) and isinstance(b, GridBase)):
        raise TypeError("Metrics are computed between grids")
    target = a._broadcast_with(b)
    other = (b if target is a else a).data
    if target._is_ensemble:
        return target._map_frames(lambda x: fn(x, other))
    return fn(target.data, other)


def _dot(x, y):
    return x @ y


def _rmsd(x, y):
    xp = array_namespace(x, y)
    return xp.linalg.vector_norm(x - y, axis=-1) / x.shape[-1] ** 0.5


def _correlation(x, y):
    xp = array_namespace(x, y)
    x = x - xp.mean(x, axis=-1, keepdims=True)
    y = y - xp.mean(y)
    norm = xp.linalg.vector_norm
    return (x @ y) / (norm(x, axis=-1) * norm(y))


def dot(a: GridBase, b: GridBase):
    """Dot product of the values."""
    return _compare(_dot, a, b)


def rmsd(a: GridBase, b: GridBase):
    """Root-mean-square difference of the values."""
    return _compare(_rmsd, a, b)


def correlation(a: GridBase, b: GridBase):
    """Pearson correlation of the values."""
    return _compare(_correlation, a, b)
