from __future__ import annotations

import warnings

import gemmi
import gridData
import numpy as np

from cryomap.backends import to_numpy
from cryomap.grids.base import GridBase, as_array
from cryomap.grids.params import GridParams


class Grid(GridBase):
    """A single map, dense or sparse depending on `params`.

    `data` is flat or 3D. Without `params`, it must be 3D and the grid is
    defined by `origin` and `delta` (Å).
    """

    def __init__(
        self,
        data,
        params: GridParams | None = None,
        *,
        origin=(0.0, 0.0, 0.0),
        delta=1.0,
    ):
        data = as_array(data)
        shape = tuple(data.shape)
        if params is None:
            if data.ndim != 3:
                raise ValueError("Without `params`, `data` must be a 3D array")
            params = GridParams(shape, origin, delta)
        if data.ndim == 3:
            if params.is_sparse or shape != params.shape:
                raise ValueError(f"3D data of shape {shape} does not match {params}")
            data = data.reshape(-1)
        if data.ndim != 1:
            raise ValueError(f"Grid data must be flat or 3D (got shape {shape})")
        super().__init__(data, params)

    def _with_data(self, data, params=None):
        return Grid(data, self._params if params is None else params)

    def __repr__(self):
        return f"Grid({self._params}, backend={self.backend}, dtype={self.dtype})"

    # --- conversion and I/O ---

    @classmethod
    def from_griddata(cls, g: gridData.Grid) -> Grid:
        """Grid from a `gridData.Grid`."""
        delta = np.asarray(g.delta, dtype=float)
        if delta.ndim == 2:  # gridData may store delta as a diagonal matrix
            delta = np.diag(delta)
        return cls(np.asarray(g.grid), origin=g.origin, delta=delta)

    def to_griddata(self) -> gridData.Grid:
        """Dense copy as a `gridData.Grid`."""
        p = self._params
        array = to_numpy(self.to_dense().array)
        return gridData.Grid(grid=array, origin=p.origin, delta=p.delta)

    def write_mrc(self, path):
        """Write as a dense float32 MRC/CCP4 map."""
        array = to_numpy(self.to_dense().array).astype(np.float32)
        cell = np.multiply(array.shape, self._params.delta)
        mrc = gemmi.Ccp4Map()
        mrc.grid = gemmi.FloatGrid(array, gemmi.UnitCell(*cell, 90, 90, 90))
        mrc.update_ccp4_header(2)
        for i, value in enumerate(self._params.origin):  # ORIGIN, words 50-52
            mrc.set_header_float(50 + i, float(value))
        mrc.write_ccp4_map(str(path))

    def write_dx(self, path):
        """Write as a dense OpenDX map (values with 6 decimals)."""
        self.to_griddata().export(path, file_format="DX")

    def write_npz(self, path):
        """Write losslessly, including sparse grids (see `read_npz`)."""
        np.savez(path, data=to_numpy(self._data), **self._params.asdict())


def read_mrc(path) -> Grid:
    """Read an MRC/CCP4 map (MRC2014 format, orthogonal cells only).

    The map is placed following the MRC2014 standard and, where it is silent,
    ChimeraX. Warns when the header is ambiguous or when ChimeraX would place
    the map differently.
    """
    # Modes 0, 1, 2, 6 and 12 (converted to float32); raises for others
    mrc = gemmi.read_ccp4_map(str(path))
    angles = _words(mrc, 14, float)  # CELLB
    if np.any((angles > 0) & (angles < 180) & ~np.isclose(angles, 90)):
        raise ValueError(f"{path}: non-orthogonal cell {angles} not supported")
    # Spatial axis (1=x, 2=y, 3=z) stored as columns, rows and sections, in
    # which order the data is indexed
    axes = list(_words(mrc, 17))  # MAPC, MAPR, MAPS
    xyz = [axes.index(a) for a in (1, 2, 3)]
    array = np.array(np.transpose(np.asarray(mrc.grid), xyz), order="C")
    delta = _words(mrc, 11, float) / _words(mrc, 8)  # CELLA / (MX, MY, MZ)
    origin = _mrc_origin(mrc, xyz, delta, path)
    return Grid(array, GridParams(array.shape, origin, delta))


def _words(mrc: gemmi.Ccp4Map, first: int, kind=int) -> np.ndarray:
    """Three consecutive header words, numbered from 1 as in the MRC2014 spec."""
    get = mrc.header_float if kind is float else mrc.header_i32
    return np.array([get(first + i) for i in range(3)], dtype=kind)


_IMOD_STAMP = 1146047817


def _mrc_origin(mrc, xyz, delta, path) -> np.ndarray:
    # Center of the first voxel. Two header fields locate it:
    # - NXSTART/NYSTART/NZSTART (words 5-7, CCP4): grid units, permuted to x, y, z,
    # - ORIGIN (words 50-52, MRC2014): Å. The MRC2014 paper recommends Chimera's
    #   convention, i.e. the center of the first voxel, like ChimeraX and EMDB
    #   (although its text describes the outer corner of the first voxel).
    # The standard does not say which takes precedence: like ChimeraX, ORIGIN is
    # used unless it is zero (or not finite).
    start = _words(mrc, 5)[xyz] * delta
    origin = _words(mrc, 50, float)
    if not np.all(np.isfinite(origin)):
        origin[:] = 0.0

    # IMOD files without bit 4 of `imodFlags` (word 40) store ORIGIN with the
    # opposite, pre-MRC2014 sign (see the MRC2014 paper and IMOD's mrc_format)
    stamp, flags = mrc.header_i32(39), mrc.header_i32(40)
    if stamp == _IMOD_STAMP and not flags & 4 and np.any(origin):
        warnings.warn(
            f"{path}: IMOD origin with the pre-MRC2014 sign convention; "
            f"using {-origin} where ChimeraX uses {origin}",
            stacklevel=3,
        )
        origin = -origin

    if not np.any(origin):
        return start
    if np.any(start) and not np.allclose(origin, start, atol=1e-3):
        warnings.warn(
            f"{path}: ORIGIN {origin} and NXSTART/NYSTART/NZSTART ({start} Å) "
            "disagree and the MRC2014 standard does not say which takes "
            "precedence; using ORIGIN, as ChimeraX does",
            stacklevel=3,
        )
    return origin


def read_dx(path) -> Grid:
    """Read an OpenDX map."""
    return Grid.from_griddata(gridData.Grid(path))


def read_npz(path) -> Grid:
    """Read a grid written by `Grid.write_npz`."""
    with np.load(path) as f:
        return Grid(f["data"], GridParams.from_dict(f))
