"""Sections of grids with matplotlib (imported when needed, for a fast startup)."""

from __future__ import annotations

import numpy as np

from cryomap.backends import to_numpy
from cryomap.grids import Grid


def plot_slice(
    grid: Grid,
    plane="xy",
    depth=None,
    thickness=0.0,
    units="angstrom",
    fill_value=np.nan,
    func="imshow",
    ax=None,
    **kwargs,
):
    """Plot a section of `grid`, with the axes of `plane` ("xy", "zx", ...) as x and y.

    The section is at `depth` along the third axis (default: the middle of the
    box): the nearest layer of voxels, or the mean of the layers whose centers lie
    in a slab `thickness` wide. `units` of `depth` and `thickness` are "angstrom",
    "index" (voxels) or "fraction" (of the box, 0 and 1 being its faces). Voxels
    not stored in a sparse grid take `fill_value`: with NaN, so does any slab
    including them (use 0 for zero density outside the stored voxels). `func` is
    the `Axes` method used: "imshow", "pcolormesh", "contour" or "contourf";
    keyword arguments go to it. Returns the artist created by `func`.
    """
    img, x_axis, y_axis = _section(grid, plane, depth, thickness, units, fill_value)
    return _draw(img, grid.params, x_axis, y_axis, func, ax, **kwargs)


def plot_orthoslices(
    grid: Grid,
    center=None,
    thickness=0.0,
    units="angstrom",
    fill_value=np.nan,
    func="imshow",
    axes=None,
    **kwargs,
):
    """Plot the xy, xz and yz sections of `grid` through `center` on a shared scale.

    `center` (default: the middle of the box), `thickness`, `units`, `fill_value`,
    `func` and keyword arguments are as in `plot_slice`. The color scale (and
    contour levels) spans all three sections unless `vmin`, `vmax`, `norm` or
    `levels` are given. Plots on `axes` (3 `Axes`), or on a new figure. Returns the
    three artists.
    """
    if axes is None:
        import matplotlib.pyplot as plt

        _, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")

    x, y, z = (None, None, None) if center is None else center
    sections = [
        _section(grid, plane, depth, thickness, units, fill_value)
        for plane, depth in [("xy", z), ("xz", y), ("yz", x)]
    ]

    vmin = min(np.nanmin(img) for img, *_ in sections)
    vmax = max(np.nanmax(img) for img, *_ in sections)

    if "norm" not in kwargs:
        kwargs.setdefault("vmin", vmin)
        kwargs.setdefault("vmax", vmax)
    levels = kwargs.get("levels", 7)

    if func in ("contour", "contourf") and isinstance(levels, (int, np.integer)):
        # As matplotlib chooses them, but for the range of all sections
        from matplotlib.ticker import MaxNLocator

        vmin, vmax = kwargs.get("vmin", vmin), kwargs.get("vmax", vmax)
        kwargs["levels"] = MaxNLocator(int(levels) + 1).tick_values(vmin, vmax)

    return [
        _draw(img, grid.params, x_axis, y_axis, func, ax, **kwargs)
        for (img, x_axis, y_axis), ax in zip(sections, axes, strict=True)
    ]


def _section(grid: Grid, plane, depth, thickness, units, fill_value):
    """Section (y, x) of `grid` in `plane`, and the indices of its x and y axes."""
    if not isinstance(grid, Grid):
        raise TypeError(
            f"Expected a `Grid` (got {type(grid).__name__}); for an ensemble, "
            "plot e.g. `ensemble.mean()` or `ensemble[i]`"
        )
    if len(plane) != 2 or plane[0] == plane[1] or not set(plane) <= set("xyz"):
        raise ValueError(f"`plane` must be two distinct axes of 'xyz' (got {plane!r})")

    x_axis, y_axis = ["xyz".index(dim) for dim in plane]
    depth_axis = ({0, 1, 2} - {x_axis, y_axis}).pop()
    layers = _layers(grid.params, depth_axis, depth, thickness, units)

    s = tuple(layers if d == depth_axis else slice(None) for d in (0, 1, 2))
    array = to_numpy(grid.to_dense(fill_value=fill_value).array)
    img = array[s].mean(axis=depth_axis)

    if x_axis < y_axis:
        img = img.T

    return img, x_axis, y_axis


def _layers(params, axis, depth, thickness, units) -> slice:
    """Layers along `axis` whose centers lie in the slab (or the nearest one)."""
    n = params.shape[axis]
    # Position in voxels (voxel k centered at k) is (value - offset) * scale
    if units == "angstrom":
        offset, scale = params.origin[axis], 1 / params.delta[axis]
    elif units == "index":
        offset, scale = 0.0, 1.0
    elif units == "fraction":
        offset, scale = 0.5 / n, n
    else:
        raise ValueError(
            f"`units` must be 'angstrom', 'index' or 'fraction' (got {units!r})"
        )
    if thickness < 0:
        raise ValueError(f"`thickness` must be non-negative (got {thickness})")

    k = (n - 1) / 2 if depth is None else (depth - offset) * scale
    if not -0.5 <= k <= n - 0.5:
        raise ValueError(f"`depth` {depth} ({units}) is outside the grid")
    dk = thickness * scale / 2

    eps = 1e-9  # tolerance on the slab bounds, in voxels
    lo = max(int(np.ceil(k - dk - eps)), 0)
    hi = min(int(np.floor(k + dk + eps)), n - 1)
    if lo > hi:  # no voxel center in the slab
        lo = hi = min(int(np.floor(k + 0.5)), n - 1)

    return slice(lo, hi + 1)


def _draw(img, params, x_axis, y_axis, func, ax, **kwargs):
    if func not in ("imshow", "pcolormesh", "contour", "contourf"):
        raise ValueError(
            "`func` must be 'imshow', 'pcolormesh', 'contour' or 'contourf' "
            f"(got {func!r})"
        )
    if ax is None:
        import matplotlib.pyplot as plt

        ax = plt.gca()

    x_edges, y_edges = _edges(params, x_axis), _edges(params, y_axis)

    if func == "imshow":
        extent = [*x_edges[[0, -1]], *y_edges[[0, -1]]]
        out = ax.imshow(img, origin="lower", extent=extent, **kwargs)
    elif func == "pcolormesh":
        out = ax.pcolormesh(x_edges, y_edges, img, **kwargs)
    else:
        x, y = _centers(params, x_axis), _centers(params, y_axis)
        out = getattr(ax, func)(x, y, img, **kwargs)

    ax.set_xlabel(f"{'xyz'[x_axis]} (Å)")
    ax.set_ylabel(f"{'xyz'[y_axis]} (Å)")

    return out


def _centers(params, axis) -> np.ndarray:
    return params.origin[axis] + params.delta[axis] * np.arange(params.shape[axis])


def _edges(params, axis) -> np.ndarray:
    return params.origin[axis] + params.delta[axis] * (
        np.arange(params.shape[axis] + 1) - 0.5
    )
