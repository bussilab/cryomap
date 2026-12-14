"""Trajectory transformations to place the atoms on a map (see `ForwardDensity`).

Typically, make the solute whole, wrap the other atoms around it, then align the
solute to a reference. Wrapping must come before fitting, since rotated coordinates
no longer match the box::

    from MDAnalysis.transformations import fit_rot_trans
    from cryomap.transformations import unwrap_consecutive, wrap_around

    u.trajectory.add_transformations(
        unwrap_consecutive(solute),
        wrap_around(u.atoms - solute, solute, cutoff=10.0),
        fit_rot_trans(solute, reference),
    )

For the map alone, ``ForwardDensity(..., align=solute, reference=reference)`` can
replace `fit_rot_trans`, and also fits locally (see `ForwardDensity`).
"""

from __future__ import annotations

import itertools

import numpy as np
from MDAnalysis import AtomGroup
from MDAnalysis.lib.distances import minimize_vectors
from MDAnalysis.lib.mdamath import triclinic_vectors
from MDAnalysis.transformations.base import TransformationBase
from scipy.spatial import cKDTree

# Compounds of `wrap_around` other than "atoms" and "group", as in MDAnalysis
_COMPOUND_INDICES = {
    "residues": "resindices",
    "segments": "segindices",
    "molecules": "molnums",
    "fragments": "fragindices",
}


class unwrap_consecutive(TransformationBase):
    """Make `ag` whole by moving each atom to the image closest to the previous one.

    Unlike `MDAnalysis.transformations.unwrap`, needs no bonds, but assumes that
    consecutive atoms of `ag` are closer than half the box (as along a chain, or in
    a compact complex). The first atom stays; others move by whole box vectors.
    """

    def __init__(self, ag: AtomGroup, max_threads=None, parallelizable=True):
        super().__init__(max_threads=max_threads, parallelizable=parallelizable)
        self.ag = ag

    def _transform(self, ts):
        pos = self.ag.positions
        images, box = _images(np.diff(pos, axis=0), _dimensions(ts))
        pos[1:] += np.cumsum(images, axis=0) @ box
        self.ag.positions = pos
        return ts


class wrap_around(TransformationBase):
    """Move each compound of `ag` to its periodic image closest to an atom of `around`.

    As PLUMED's WRAPAROUND, with `compound` ("atoms", "group", "residues",
    "segments", "molecules" or "fragments") as in `MDAnalysis.transformations.wrap`:
    compounds, assumed whole, move by whole box vectors to bring their center of
    geometry closest to `around`. With a `cutoff` (Å), compounds farther than it
    from all atoms of `around` are wrapped around its center of geometry instead.
    """

    def __init__(
        self,
        ag: AtomGroup,
        around: AtomGroup,
        compound: str = "atoms",
        cutoff: float | None = None,
        max_threads=None,
        parallelizable=True,
    ):
        super().__init__(max_threads=max_threads, parallelizable=parallelizable)
        self.ag = ag
        self.around = around
        self.compound = compound
        self.cutoff = cutoff
        self._index = _compound_index(ag, compound)
        self._counts = np.bincount(self._index)

    def _transform(self, ts):
        dimensions = _dimensions(ts)
        pos = self.ag.positions
        if self.compound == "atoms":
            centers = pos
        else:
            centers = np.stack(
                [np.bincount(self._index, weights=pos[:, d]) for d in range(3)], axis=1
            )
            centers /= self._counts[:, None]

        ref = self.around.positions
        nearest = _nearest(centers, ref, dimensions, self.cutoff)
        targets = np.where(
            nearest[:, None] >= 0, ref[nearest], self.around.center_of_geometry()
        )
        images, box = _images(centers - targets, dimensions)
        pos += (images @ box)[self._index]
        self.ag.positions = pos
        return ts


def _compound_index(ag: AtomGroup, compound: str) -> np.ndarray:
    # Compound of each atom, numbered from 0 (see `wrap_around`)
    if compound == "atoms":
        return np.arange(len(ag))
    if compound == "group":
        return np.zeros(len(ag), dtype=int)
    if compound not in _COMPOUND_INDICES:
        raise ValueError(f"Unknown `compound` {compound!r}")
    ids = getattr(ag, _COMPOUND_INDICES[compound])
    return np.unique(ids, return_inverse=True)[1].reshape(-1)


def _dimensions(ts) -> np.ndarray:
    if ts.dimensions is None:
        raise ValueError("Periodic transformations need box dimensions")
    return ts.dimensions


def _images(vectors, dimensions):
    """Images (n, 3) bringing `vectors` to their minimum image, and box vectors.

    Images are integers (as floats), so that translations ``images @ box`` are
    whole box vectors up to a single rounding.
    """
    box = triclinic_vectors(dimensions).astype(np.float64)
    shifts = minimize_vectors(vectors, dimensions) - vectors
    return np.rint(shifts @ np.linalg.inv(box)), box


def _nearest(points, ref, dimensions, cutoff) -> np.ndarray:
    """Index of the nearest point of `ref` to each point (minimum image).

    -1 for points farther than `cutoff` from all of `ref` (if a cutoff is given).
    With points and `ref` wrapped around the center of `ref`, searches a KD-tree
    of the 27 images of `ref` nearest to it (enough unless the box is very skewed).
    """
    center = ref.mean(axis=0)
    points = center + minimize_vectors(points - center, dimensions)
    ref = center + minimize_vectors(ref - center, dimensions)
    lattice = np.array(list(itertools.product((-1, 0, 1), repeat=3)))
    shifts = lattice @ triclinic_vectors(dimensions)
    images = (ref + shifts[:, None]).reshape(-1, 3)  # 27 copies of `ref`
    upper = np.inf if cutoff is None else cutoff
    distances, index = cKDTree(images).query(points, distance_upper_bound=upper)
    return np.where(np.isfinite(distances), index % len(ref), -1)
