"""Voxel selections as dense boolean masks of shape `params.shape` (numpy).

Combine them with numpy logical operators and pass them to
``GridParams.sparse(mask=...)`` or ``Grid.to_sparse(mask=...)``.
"""

from __future__ import annotations

import numpy as np
from MDAnalysis import AtomGroup
from scipy import ndimage

from cryomap.backends import to_numpy
from cryomap.density import voxel_neighbors
from cryomap.grids import Grid, GridParams
from cryomap.scattering import element, get_elements

# Van der Waals radii (Å) of cctbx (cctbx/eltbx/van_der_waals_radii.py), as
# used by phenix for its solvent mask; other elements fall back to gemmi.
VDW_RADII = {
    "C": 1.775,
    "O": 1.45,
    "N": 1.50,
    "S": 1.80,
    "P": 1.9,
    "F": 1.47,
    "NA": 2.27,
    "MG": 1.73,
    "K": 2.75,
    "CL": 1.75,
}

# Probe and shrink radii (Å) of the Jiang & Brünger solvent mask
RPROBE = 1.0
RSHRINK = 1.1


def vdw_radii(ag: AtomGroup) -> np.ndarray:
    """Van der Waals radii (Å) of the atoms of `ag` (see `VDW_RADII`)."""
    unique, inverse = np.unique(get_elements(ag), return_inverse=True)
    radii = np.array([VDW_RADII.get(e) or element(e).vdw_r for e in unique])
    return radii[inverse.reshape(-1)]


def within(
    params: GridParams, coords, radius, inclusive: bool = True, chunk_size: int = 4096
) -> np.ndarray:
    """Voxels whose center lies within `radius` (Å, scalar or per point) of a point.

    `inclusive` selects distances ``<=`` rather than ``<`` the radius.
    """
    coords = np.asarray(to_numpy(coords), dtype=float).reshape(-1, 3)
    radius = np.broadcast_to(np.asarray(radius, dtype=float), (len(coords),))
    cutoff = float(radius.max(initial=0.0))
    mask = np.zeros(params.size, dtype=bool)
    for start in range(0, len(coords), chunk_size):
        sl = slice(start, start + chunk_size)
        flat, d2, valid = voxel_neighbors(coords[sl], params, cutoff)
        r2 = radius[sl, None] ** 2
        mask[flat[valid & ((d2 <= r2) if inclusive else (d2 < r2))]] = True
    return mask.reshape(params.shape)


def above(grid: Grid, threshold: float) -> np.ndarray:
    """Voxels of `grid` with a value above `threshold`."""
    mask = np.zeros(grid.params.size, dtype=bool)
    mask[grid.params.indices()] = to_numpy(grid.data) > threshold
    return mask.reshape(grid.params.shape)


# Morphology with a ball-shaped structuring element: the memory is that of the
# masks, and the time grows as (radius / delta)³. scipy's Euclidean distance
# transform is faster for large radii but needs ~50 bytes per voxel.


def _ball(radius: float, delta, inclusive: bool) -> np.ndarray:
    n = np.floor(radius / np.asarray(delta)).astype(int)
    axes = [np.arange(-k, k + 1) * d for k, d in zip(n, delta, strict=True)]
    d2 = sum(x**2 for x in np.meshgrid(*axes, indexing="ij", sparse=True))
    return d2 <= radius**2 if inclusive else d2 < radius**2


def dilate(params: GridParams, mask, radius: float, inclusive: bool = True):
    """Voxels within `radius` (Å) of a voxel of `mask`."""
    structure = _ball(radius, params.delta, inclusive)
    return ndimage.binary_dilation(np.asarray(mask, dtype=bool), structure=structure)


def erode(params: GridParams, mask, radius: float, inclusive: bool = True):
    """Voxels farther than `radius` (Å) from any voxel outside `mask`.

    Voxels outside the grid count as outside the mask.
    """
    structure = _ball(radius, params.delta, inclusive)
    return ndimage.binary_erosion(
        np.asarray(mask, dtype=bool), structure=structure, border_value=0
    )


def molecular(
    params: GridParams,
    coords,
    radii,
    rprobe: float = RPROBE,
    rshrink: float = RSHRINK,
) -> np.ndarray:
    """Molecular mask of Jiang & Brünger (1994), the complement of their solvent mask.

    1. Select voxels closer than ``radii + rprobe`` to an atom at `coords`.
    2. Drop those closer than `rshrink` to a voxel not selected in step 1,
       including voxels outside the grid (see `erode`).

    This is the mask of phenix's ``CC_mask`` (Afonine et al. 2018).
    """
    near = within(params, coords, np.asarray(radii) + rprobe, inclusive=False)
    return erode(params, near, rshrink, inclusive=False)
