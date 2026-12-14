from __future__ import annotations

import dataclasses
import hashlib
from math import prod

import numpy as np


def _triple(x) -> tuple[float, float, float]:
    return tuple(float(v) for v in np.broadcast_to(np.asarray(x, dtype=float), (3,)))


@dataclasses.dataclass(frozen=True, eq=False, repr=False)
class GridParams:
    """Geometry of a regular grid, optionally restricted to a subset of voxels.

    Voxel (i, j, k) has its center at ``origin + (i, j, k) * delta`` (Å). Voxels
    are flattened in C order; `voxel_indices` (sparse grids) are sorted, unique
    flat indices into the full grid. Instances are immutable and hashable, with
    exact equality (see `compatible` for a tolerance).
    """

    shape: tuple[int, int, int]
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    delta: tuple[float, float, float] = (1.0, 1.0, 1.0)
    voxel_indices: np.ndarray | None = None

    def __post_init__(self):
        shape = tuple(int(n) for n in self.shape)
        if len(shape) != 3 or min(shape) <= 0:
            raise ValueError(f"`shape` must be 3 positive integers (got {self.shape})")
        delta = _triple(self.delta)
        if min(delta) <= 0:
            raise ValueError(f"`delta` must be positive (got {self.delta})")

        indices, digest = self.voxel_indices, None
        if indices is not None:
            indices = np.array(indices, dtype=np.int64).ravel()
            if np.any(np.diff(indices) <= 0):
                raise ValueError("`voxel_indices` must be sorted and unique")
            if indices.size and (indices[0] < 0 or indices[-1] >= prod(shape)):
                raise ValueError("`voxel_indices` out of range")
            indices.setflags(write=False)
            digest = hashlib.blake2b(indices.tobytes(), digest_size=16).hexdigest()

        origin = _triple(self.origin)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "delta", delta)
        object.__setattr__(self, "voxel_indices", indices)
        object.__setattr__(self, "_key", (shape, origin, delta, digest))

    def __eq__(self, other):
        if not isinstance(other, GridParams):
            return NotImplemented
        return self._key == other._key

    def __hash__(self):
        return hash(self._key)

    def __repr__(self):
        sparse = f", n_voxels={self.n_voxels}" if self.is_sparse else ""
        return (
            f"GridParams(shape={self.shape}, origin={self.origin}, "
            f"delta={self.delta}{sparse})"
        )

    @property
    def size(self) -> int:
        """Number of voxels of the full grid."""
        return prod(self.shape)

    @property
    def is_sparse(self) -> bool:
        """Whether only `voxel_indices` are stored."""
        return self.voxel_indices is not None

    @property
    def n_voxels(self) -> int:
        """Number of stored voxels."""
        return len(self.voxel_indices) if self.is_sparse else self.size

    @property
    def strides(self) -> tuple[int, int, int]:
        """Steps of the flat index along i, j and k."""
        return (self.shape[1] * self.shape[2], self.shape[2], 1)

    def compatible(self, other: GridParams, rtol=1e-6, atol=1e-6) -> bool:
        """Whether `other` has the same voxels, up to a tolerance on the geometry."""
        if self is other:
            return True
        return (
            self.shape == other.shape
            and self._key[3] == other._key[3]
            and np.allclose(self.origin, other.origin, rtol=rtol, atol=atol)
            and np.allclose(self.delta, other.delta, rtol=rtol, atol=atol)
        )

    def check_compatible(self, other: GridParams, **kwargs):
        """Raise `ValueError` if `other` is not `compatible`."""
        if not self.compatible(other, **kwargs):
            raise ValueError(f"Incompatible grid parameters: {self} and {other}")

    def replace(self, **changes) -> GridParams:
        """Copy with some fields changed."""
        return dataclasses.replace(self, **changes)

    def dense(self) -> GridParams:
        """Parameters of the full grid."""
        return self.replace(voxel_indices=None) if self.is_sparse else self

    def sparse(self, voxel_indices=None, *, mask=None) -> GridParams:
        """Restriction to flat `voxel_indices`, or to a boolean `mask` of the grid."""
        if (voxel_indices is None) == (mask is None):
            raise ValueError("Provide exactly one of `voxel_indices` or `mask`")
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            if mask.size != self.size:
                raise ValueError(f"`mask` must have {self.size} elements")
            voxel_indices = np.flatnonzero(mask)
        return self.replace(voxel_indices=np.unique(voxel_indices))

    def trim(self, margin=0.0) -> GridParams:
        """Same stored voxels, in the box around them padded by `margin` (Å).

        The box is clipped to the grid, so trimming never enlarges it: dense
        grids are returned unchanged. The origin moves to the first voxel of
        the box.
        """
        if margin < 0:
            raise ValueError(f"`margin` must be non-negative (got {margin})")
        if not self.is_sparse:
            return self
        if self.n_voxels == 0:
            raise ValueError("Cannot trim a sparse grid without stored voxels")
        ijk = np.stack(np.unravel_index(self.voxel_indices, self.shape), axis=-1)
        pad = np.ceil(np.minimum(margin / np.asarray(self.delta), self.shape))
        lo = np.maximum(ijk.min(axis=0) - pad.astype(int), 0)
        hi = np.minimum(ijk.max(axis=0) + pad.astype(int) + 1, self.shape)
        shape = tuple(int(n) for n in hi - lo)
        # Translating the voxels keeps their C order: the indices stay sorted
        return GridParams(
            shape,
            origin=np.add(self.origin, lo * np.asarray(self.delta)),
            delta=self.delta,
            voxel_indices=np.ravel_multi_index(tuple((ijk - lo).T), shape),
        )

    def indices(self) -> np.ndarray:
        """Flat indices of the stored voxels."""
        return self.voxel_indices if self.is_sparse else np.arange(self.size)

    def voxel_coords(self) -> np.ndarray:
        """Centers (n_voxels, 3) of the stored voxels."""
        ijk = np.stack(np.unravel_index(self.indices(), self.shape), axis=-1)
        return ijk * self.delta + self.origin

    def asdict(self) -> dict:
        """Fields as a dict of arrays-likes, e.g. to save with `numpy.savez`."""
        d = dict(shape=self.shape, origin=self.origin, delta=self.delta)
        if self.is_sparse:
            d["voxel_indices"] = self.voxel_indices
        return d

    @classmethod
    def from_dict(cls, d) -> GridParams:
        """Inverse of `asdict` (also accepts a loaded npz file)."""
        return cls(
            shape=tuple(np.asarray(d["shape"]).tolist()),
            origin=tuple(np.asarray(d["origin"]).tolist()),
            delta=tuple(np.asarray(d["delta"]).tolist()),
            voxel_indices=d["voxel_indices"] if "voxel_indices" in d else None,
        )
