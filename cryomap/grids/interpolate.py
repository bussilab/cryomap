"""Interpolation of flat dense grid values at arbitrary points."""

from __future__ import annotations

import itertools

from cryomap.backends import backend_of
from cryomap.grids.params import GridParams

# Tolerance (voxel units) for points on the boundary faces
BOUNDARY_TOL = 1e-4


def _fractional_indices(params: GridParams, points):
    be = backend_of(points)
    origin = be.asarray(params.origin, points.dtype)
    return (points - origin) / be.asarray(params.delta, points.dtype)


def trilinear(values, params: GridParams, points, fill_value=0.0):
    """Trilinear interpolation of `values` (..., size) at `points` (N, 3).

    Returns (..., N), differentiable with respect to both. Points outside the
    grid get `fill_value`.
    """
    if any(n < 2 for n in params.shape):
        raise ValueError("Trilinear interpolation requires at least 2 voxels per axis")
    be = backend_of(values)
    xp = be.xp

    f = _fractional_indices(params, points)  # (N, 3)
    upper = be.asarray([n - 1 for n in params.shape], f.dtype)
    inside = xp.all((f >= -BOUNDARY_TOL) & (f <= upper + BOUNDARY_TOL), axis=-1)
    f = xp.clip(f, 0, upper)
    i0 = xp.astype(xp.floor(f), be.index_dtype)
    i0 = xp.clip(i0, 0, be.asindex([n - 2 for n in params.shape]))
    t = f - xp.astype(i0, f.dtype)  # in [0, 1]
    base = xp.sum(i0 * be.asindex(params.strides), axis=-1)

    out_shape = (*values.shape[:-1], points.shape[0])
    out = xp.zeros(out_shape, dtype=values.dtype, device=be.device)
    for corner in itertools.product((0, 1), repeat=3):
        offset = sum(c * s for c, s in zip(corner, params.strides, strict=True))
        w = xp.prod(xp.where(be.asarray(corner, "bool"), t, 1 - t), axis=-1)
        out = out + xp.astype(w, values.dtype) * xp.take(values, base + offset, axis=-1)
    return xp.where(inside, out, xp.full_like(out, fill_value))


def spline(values, params: GridParams, points, order=3, fill_value=0.0):
    """Spline interpolation of order `order` (numpy and cupy only), as `trilinear`."""
    be = backend_of(values)
    name = be.name
    if name == "numpy":
        from scipy.ndimage import map_coordinates
    elif name == "cupy":
        from cupyx.scipy.ndimage import map_coordinates
    else:
        raise NotImplementedError(
            f"Spline interpolation (order > 1) is not available for backend '{name}'"
        )
    f = _fractional_indices(params, points)
    batch = tuple(values.shape[:-1])
    arrays = be.xp.reshape(values, (-1, *params.shape))
    out = be.xp.stack(
        [
            map_coordinates(a, f.T, order=order, mode="constant", cval=fill_value)
            for a in arrays
        ]
    )
    return be.xp.reshape(out, (*batch, points.shape[0]))


def interpolate(values, params: GridParams, points, order=1, fill_value=0.0):
    """`trilinear` interpolation if `order` is 1, else `spline`."""
    if params.is_sparse:
        raise ValueError("Interpolation requires a dense grid (see `to_dense`)")
    if order == 1:
        return trilinear(values, params, points, fill_value=fill_value)
    return spline(values, params, points, order=order, fill_value=fill_value)
