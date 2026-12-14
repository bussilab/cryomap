"""Forward model: atomic coordinates to density values on a regular grid.

Framework-agnostic (array API standard plus `index_add`). The value of voxel
(i, j, k) is the density at its center (see `GridParams`).
"""

from __future__ import annotations

import functools

import numpy as np
from MDAnalysis import AtomGroup

from cryomap.backends import backend_of, get_backend, index_add, to_numpy
from cryomap.grids import Grid, GridParams
from cryomap.scattering import atom_gaussians


def neighbor_offsets(cutoff: float, delta) -> np.ndarray:
    """Offsets of the voxels whose center may lie within `cutoff` of a point.

    Offsets (Δ, 3) are relative to the voxel at or below the point along each
    axis.
    """
    delta = np.asarray(delta, dtype=float)
    n = np.floor(cutoff / delta).astype(int)
    ranges = [np.arange(-k, k + 2) for k in n]
    offsets = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(-1, 3)
    # The point lies in [0, 1) voxel units from offset 0 along each axis
    min_dist = np.where(offsets >= 1, offsets - 1, -offsets) * delta
    return offsets[np.sum(min_dist**2, axis=-1) <= cutoff**2]


def voxel_neighbors(points, params: GridParams, cutoff: float):
    """Voxels of the full grid whose center lies within `cutoff` of each point.

    For `points` (n, 3), returns flat indices, squared distances and a validity
    mask, each (n, Δ). Invalid entries have index 0.
    """
    be = backend_of(points)
    xp, dtype = be.xp, points.dtype
    offsets = be.asindex(neighbor_offsets(cutoff, params.delta))
    origin = be.asarray(params.origin, dtype)
    delta = be.asarray(params.delta, dtype)

    ijk = xp.astype(xp.floor((points - origin) / delta), offsets.dtype)
    ijk = ijk[:, None, :] + offsets  # (n, Δ, 3)
    diff = xp.astype(ijk, dtype) * delta + origin - points[:, None, :]
    d2 = xp.sum(diff * diff, axis=-1)
    in_grid = xp.all((ijk >= 0) & (ijk < be.asindex(params.shape)), axis=-1)
    valid = in_grid & (d2 <= cutoff**2)
    flat = xp.sum(ijk * be.asindex(params.strides), axis=-1)
    return xp.where(valid, flat, xp.zeros_like(flat)), d2, valid


@functools.lru_cache(maxsize=16)
def _support(params: GridParams, cutoff: float):
    """Cells from which an atom may lie within `cutoff` of a stored voxel.

    Cell (i, j, k) holds the points whose position in voxels rounds down to
    (i, j, k). Returns a boolean array of cells and the index `ijk0` of its first
    cell.
    """
    from cryomap.masks import dilate  # masks imports this module

    delta = np.asarray(params.delta)
    # The voxel at the corner of a cell is at most a diagonal away from its points
    reach = cutoff + np.linalg.norm(delta)
    pad = np.ceil(reach / delta).astype(int)
    if not params.is_sparse:  # the box, enlarged
        return np.ones(np.add(params.shape, 2 * pad), dtype=bool), -pad
    if params.n_voxels == 0:
        return np.zeros((0, 0, 0), dtype=bool), np.zeros(3, dtype=int)

    # Stored voxels within their bounding box, enlarged
    ijk = np.stack(np.unravel_index(params.voxel_indices, params.shape), axis=-1)
    ijk0 = ijk.min(axis=0) - pad
    stored = np.zeros(ijk.max(axis=0) - ijk0 + pad + 1, dtype=bool)
    stored[tuple((ijk - ijk0).T)] = True
    return dilate(GridParams(stored.shape, delta=delta), stored, reach), ijk0


def gaussian_density(
    coords,
    amplitude,
    inv_var,
    params: GridParams,
    *,
    cutoff: float = 4.0,
    chunk_size: int | None = None,
):
    """Density of Gaussian atoms at the voxels of `params`, shape (n_voxels,).

    ρ(x) = Σ_atoms Σ_k amplitude exp(-inv_var |x - coords|² / 2), with `coords`
    (N, 3) and `amplitude`, `inv_var` (N, K). Atoms contribute within `cutoff`
    (Å); `chunk_size` atoms are processed at a time to bound memory.
    """
    be = backend_of(coords)
    xp = be.xp
    out = xp.zeros(params.size, dtype=coords.dtype, device=be.device)
    n_atoms = coords.shape[0]
    step = max(n_atoms if chunk_size is None else chunk_size, 1)
    for start in range(0, n_atoms, step):
        sl = slice(start, start + step)
        flat, d2, valid = voxel_neighbors(coords[sl], params, cutoff)
        gaussians = amplitude[sl, None, :] * xp.exp(
            -0.5 * inv_var[sl, None, :] * d2[..., None]
        )  # (n, Δ, K)
        density = xp.where(valid, xp.sum(gaussians, axis=-1), xp.zeros_like(d2))
        out = index_add(out, xp.reshape(flat, (-1,)), xp.reshape(density, (-1,)))
    if params.is_sparse:
        out = xp.take(out, be.asindex(params.voxel_indices), axis=0)
    return out


class ForwardModel:
    """Atomic Gaussians on a backend, mapping coordinates (N, 3) to a `Grid`.

    Differentiable with respect to the coordinates. See `gaussian_density` for
    `cutoff` and `chunk_size`, and `cryomap.backends.get_backend` for `backend`
    and `device`.
    """

    def __init__(
        self,
        amplitude,
        inv_var,
        params: GridParams,
        *,
        cutoff: float = 4.0,
        backend: str = "numpy",
        device: str | None = None,
        dtype: str = "float32",
        chunk_size: int | None = None,
    ):
        self._backend = get_backend(backend, device)
        self.amplitude = self._backend.asarray(amplitude, dtype)
        self.inv_var = self._backend.asarray(inv_var, dtype)
        self.params = params
        self.cutoff = cutoff
        self.chunk_size = chunk_size

    @classmethod
    def from_atomgroup(
        cls, ag: AtomGroup, params: GridParams, *, convention: str = "itc", **kwargs
    ) -> ForwardModel:
        """Model of the atoms of `ag` (see `cryomap.scattering.atom_gaussians`).

        `convention` is "itc" or "emmivox" (see `cryomap.scattering`).
        """
        return cls(*atom_gaussians(ag, convention=convention), params, **kwargs)

    def atoms_in_range(self, coords) -> np.ndarray:
        """Indices of the atoms at `coords` (N, 3) that may reach a stored voxel.

        Selects a superset of the atoms within `cutoff` of a stored voxel, in O(N);
        pass ``coords[i]`` and ``atoms=i`` to the model. `coords` must have
        concrete values (not,
        e.g., jax tracers); the selection is computed with numpy.
        """
        support, ijk0 = _support(self.params, self.cutoff)
        coords = to_numpy(coords).astype(np.float64)
        ijk = np.floor((coords - self.params.origin) / self.params.delta)
        cells = ijk.astype(np.int64) - ijk0  # indices in `support`
        in_bounds = np.all((cells >= 0) & (cells < support.shape), axis=1)
        selected = np.zeros(len(cells), dtype=bool)
        i, j, k = cells[in_bounds].T
        selected[in_bounds] = support[i, j, k]
        return np.flatnonzero(selected)

    def __call__(self, coords, atoms=None, weights=None) -> Grid:
        """Map of the atoms at `coords` (M, 3), in Å.

        `atoms` (M,) are the indices of the atoms at `coords`, by default all
        atoms in order. Indices may repeat, to place copies of an atom.
        `weights` (M,) scale the amplitudes, as occupancies.
        """
        be = self._backend
        xp = be.xp
        coords = be.asarray(coords, self.amplitude.dtype)
        amplitude, inv_var = self.amplitude, self.inv_var
        if atoms is not None:
            atoms = be.asindex(atoms)
            amplitude, inv_var = (
                xp.take(x, atoms, axis=0) for x in (amplitude, inv_var)
            )
        if coords.shape[0] != amplitude.shape[0]:
            raise ValueError(
                f"Got {coords.shape[0]} positions for {amplitude.shape[0]} atoms"
            )
        if weights is not None:
            amplitude = amplitude * be.asarray(weights, amplitude.dtype)[:, None]
        values = gaussian_density(
            coords,
            amplitude,
            inv_var,
            self.params,
            cutoff=self.cutoff,
            chunk_size=self.chunk_size,
        )
        return Grid(values, self.params)
