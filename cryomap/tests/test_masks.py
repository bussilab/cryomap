from __future__ import annotations

import numpy as np

from cryomap import GridParams, masks


def test_masks_match_brute_force():
    params = GridParams((14, 10, 10), delta=(0.45, 0.6, 0.65))
    rng = np.random.default_rng(0)
    coords = rng.uniform(0, 6, (8, 3))
    radii = rng.uniform(1.4, 1.9, 8)
    xyz = params.voxel_coords()
    voxel_dist = np.linalg.norm(xyz[:, None] - xyz, axis=-1)

    atom_dist = np.linalg.norm(xyz[:, None] - coords, axis=-1)
    near = np.any(atom_dist < radii + masks.RPROBE, axis=1)
    result = masks.within(params, coords, radii + masks.RPROBE, inclusive=False)
    np.testing.assert_array_equal(result.ravel(), near)

    # Voxels near the atoms, minus those closer than `rshrink` to the others,
    # including voxels outside the grid
    ijk = np.stack(np.unravel_index(np.arange(params.size), params.shape), axis=-1)
    steps = np.minimum(ijk + 1, np.array(params.shape) - ijk)
    outside_dist = np.min(steps * params.delta, axis=1)
    expected = near & ~np.any(voxel_dist[:, ~near] < masks.RSHRINK, axis=1)
    expected &= outside_dist >= masks.RSHRINK
    result = masks.molecular(params, coords, radii)
    np.testing.assert_array_equal(result.ravel(), expected)

    # Erosion of a mask that is empty on the faces of the grid
    inner = near.reshape(params.shape).copy()
    inner[[0, -1]] = inner[:, [0, -1]] = inner[:, :, [0, -1]] = False
    inner = inner.ravel()
    expected = inner & ~np.any(voxel_dist[:, ~inner] <= 1.05, axis=1)
    result = masks.erode(params, inner.reshape(params.shape), 1.05)
    np.testing.assert_array_equal(result.ravel(), expected)
