from __future__ import annotations

import numpy as np
import pytest
from matplotlib.figure import Figure

from cryomap import Grid, plot_orthoslices, plot_slice


@pytest.fixture
def grid(params):
    # (24, 20, 22) voxels of (0.5, 0.6, 0.55) Å, first one centered at the origin
    rng = np.random.default_rng(0)
    return Grid(rng.random(params.shape), params)


def test_plot_slice(grid):
    a = grid.array
    ax = Figure().add_subplot()

    # Layer x = 2 Å, i.e. index 4; rows along z
    im = plot_slice(grid, "yz", depth=2.0, ax=ax)
    np.testing.assert_allclose(im.get_array(), a[4].T)
    np.testing.assert_allclose(im.get_extent(), [-0.3, 11.7, -0.275, 11.825])
    assert ax.get_xlabel() == "y (Å)"

    # Slab of 20% of the y layers around the middle: layers 8 to 11
    im = plot_slice(grid, "zx", depth=0.5, thickness=0.2, units="fraction", ax=ax)
    np.testing.assert_allclose(im.get_array(), a[:, 8:12].mean(axis=1))

    # Same slab of a sparse grid without the voxels of row x = 0 in layer 9
    mask = np.ones(grid.params.shape, dtype=bool)
    mask[0, 9] = False
    sparse = grid.to_sparse(mask=mask)
    kwargs = dict(plane="zx", depth=0.5, thickness=0.2, units="fraction", ax=ax)
    expected = a[:, 8:12].mean(axis=1)
    expected[0] = np.nan
    np.testing.assert_allclose(plot_slice(sparse, **kwargs).get_array(), expected)
    expected[0] = a[0, [8, 10, 11]].sum(axis=0) / 4
    im = plot_slice(sparse, fill_value=0, **kwargs)
    np.testing.assert_allclose(im.get_array(), expected)


def test_plot_orthoslices(grid):
    a = grid.array
    axes = Figure().subplots(1, 3)
    images = plot_orthoslices(grid, center=(5, 6, 7), units="index", axes=axes)
    expected = [a[:, :, 7].T, a[:, 6].T, a[5].T]
    for im, img in zip(images, expected, strict=True):
        np.testing.assert_allclose(im.get_array(), img)
    # Shared color scale
    vmin = min(img.min() for img in expected)
    vmax = max(img.max() for img in expected)
    assert all(im.get_clim() == pytest.approx((vmin, vmax)) for im in images)
