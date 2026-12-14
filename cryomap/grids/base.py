from __future__ import annotations

import operator
from numbers import Number

import numpy as np
from array_api_compat import is_array_api_obj

from cryomap.backends import Backend, backend_of, get_backend
from cryomap.grids.interpolate import interpolate
from cryomap.grids.params import GridParams

π = np.pi


def as_array(x):
    """`x` if it is an array of a supported backend, else a numpy array."""
    return x if is_array_api_obj(x) else np.asarray(x)


class GridBase:
    """Values on a `GridParams`, stored flat: ``data.shape == (*batch, n_voxels)``.

    Supports arithmetic with numbers and with compatible single grids, which
    broadcast over the frames of an ensemble. Resampling and filtering apply to
    each frame.
    """

    _is_ensemble = False

    # Make numpy defer to our reflected operators (e.g. `np.float32(2) * grid`)
    __array_ufunc__ = None

    def __init__(self, data, params: GridParams):
        if data.ndim < 1 or data.shape[-1] != params.n_voxels:
            raise ValueError(
                f"Last axis of data must have {params.n_voxels} values "
                f"(got shape {tuple(data.shape)})"
            )
        self._data = data
        self._params = params

    # --- to be specialized by subclasses ---

    def _with_data(self, data, params=None):
        raise NotImplementedError

    def _convert_arrays(self, fn):
        return self._with_data(fn(self._data))

    def _map_frames(self, fn):
        # `fn` maps data (*batch, n_voxels) to (*batch, m); ensembles may call it
        # on blocks of frames
        return fn(self._data)

    # --- attributes ---

    @property
    def data(self):
        """Stored values, flat along the voxels."""
        return self._data

    @property
    def params(self) -> GridParams:
        """Grid parameters."""
        return self._params

    @property
    def _backend(self) -> Backend:
        return backend_of(self._data)

    @property
    def xp(self):
        """Array namespace of the data."""
        return self._backend.xp

    @property
    def backend(self) -> str:
        """Backend name of the data ("numpy", "torch", "cupy" or "jax")."""
        return self._backend.name

    @property
    def device(self):
        """Device of the data."""
        return self._backend.device

    @property
    def dtype(self):
        """Data type of the values."""
        return self._data.dtype

    @property
    def is_sparse(self) -> bool:
        """Whether only a subset of the voxels is stored."""
        return self._params.is_sparse

    @property
    def array(self):
        """Values as an array (*batch, X, Y, Z) (dense grids only)."""
        if self.is_sparse:
            raise ValueError("`array` requires a dense grid (see `to_dense`)")
        shape = (*self._data.shape[:-1], *self._params.shape)
        return self.xp.reshape(self._data, shape)

    def voxel_coords(self, dtype=None):
        """Centers (n_voxels, 3) of the stored voxels, on the grid's backend."""
        return self._backend.asarray(self._params.voxel_coords(), dtype or self.dtype)

    # --- conversions ---

    def to(self, backend: str | None = None, device: str | None = None, dtype=None):
        """Copy to another `backend`, `device` and/or `dtype`.

        Changing the backend without a `device` uses its default device.
        """
        be = self._backend
        if backend not in (None, be.name) or device is not None:
            be = get_backend(backend or be.name, device)
        return self._convert_arrays(lambda x: be.asarray(x, dtype))

    def to_dense(self, fill_value=0):
        """Values on the full grid, `fill_value` where they are not stored."""
        if not self.is_sparse:
            return self
        params, be = self._params, self._backend
        # Gather the stored values, with `fill_value` appended at position n_voxels
        positions = np.full(params.size, params.n_voxels)
        positions[params.voxel_indices] = np.arange(params.n_voxels)
        fill = be.xp.full(
            (*self._data.shape[:-1], 1), fill_value, dtype=self.dtype, device=be.device
        )
        data = be.xp.concat([self._data, fill], axis=-1)
        return self._with_data(
            be.xp.take(data, be.asindex(positions), axis=-1), params.dense()
        )

    def to_sparse(self, voxel_indices=None, *, mask=None):
        """Values at flat `voxel_indices`, or in a boolean `mask` of the full grid.

        Raises `ValueError` if a requested voxel is not stored.
        """
        params = self._params.sparse(voxel_indices, mask=mask)
        positions = params.voxel_indices
        if self.is_sparse:
            stored = self._params.voxel_indices
            positions = np.searchsorted(stored, positions)
            found = stored[np.minimum(positions, len(stored) - 1)]
            if np.any(found != params.voxel_indices):
                raise ValueError("Requested voxels are not stored in this sparse grid")
        be = self._backend
        data = be.xp.take(self._data, be.asindex(positions), axis=-1)
        return self._with_data(data, params)

    def trim(self, margin=0.0):
        """Same values in the box around the stored voxels (see `GridParams.trim`).

        The data is not copied. The result is not `compatible` with the untrimmed
        grid: trim both grids, or trim the params before computing maps.
        """
        return self._with_data(self._data, self._params.trim(margin))

    # --- resampling and filtering (each frame of an ensemble) ---

    def interpolate(self, points, order=1, fill_value=0.0):
        """Values (*batch, N) at `points` (N, 3), and `fill_value` outside the grid.

        `order=1` is trilinear (differentiable, any backend); higher orders use
        splines (numpy and cupy only).
        """
        # Which order (also for `translate` and `rotate`): trilinear averages the 8
        # neighbouring voxels, so it blurs and lowers peaks; the cubic spline
        # (order=3) follows the curvature. Error against the exact result on the 9GAT
        # model map and EMD-51188 (1.145 Å voxels): half-voxel shift 14% (order=1)
        # vs 1-3% (order=3), 10° rotation 10% vs 2%, ten 1° rotations 39% vs 9% (the
        # blur adds up). Trilinear never overshoots (the spline gives small negative
        # values next to zero density) and is differentiable on every backend: use it
        # inside torch/jax fits, order=3 to resample density maps, order=0 for masks.
        # Moving the atoms and recomputing the map (`ForwardModel`) is exact.
        points = self._backend.asarray(points, self.dtype)
        return self._map_frames(
            lambda x: interpolate(x, self._params, points, order, fill_value)
        )

    def translate(self, vector, order=1, fill_value=0.0):
        """Move the data by `vector` (Å) within a fixed frame, interpolating."""
        coords = self.voxel_coords() - self._backend.asarray(vector, self.dtype)
        return self._with_data(self.interpolate(coords, order, fill_value))

    def shift_origin(self, vector):
        """Move the frame together with the data, without interpolation."""
        origin = np.add(self._params.origin, vector)
        return self._with_data(self._data, self._params.replace(origin=origin))

    def rotate(self, R, point=(0.0, 0.0, 0.0), order=1, fill_value=0.0):
        """Rotate the data by the matrix `R` about `point`, interpolating."""
        R = self._backend.asarray(R, self.dtype)
        point = self._backend.asarray(point, self.dtype)
        coords = (self.voxel_coords() - point) @ R + point
        return self._with_data(self.interpolate(coords, order, fill_value))

    def gaussian_filter(self, *, sigma=None, tempfactor=None):
        """Convolve with an isotropic Gaussian.

        Give either its standard deviation `sigma` (Å) or the equivalent B-factor
        `tempfactor` = 8π²σ² (Å²), i.e. the Fourier envelope exp(-tempfactor k²/4)
        with k = 1/d. Negative tempfactors sharpen. The FFT treats the grid as
        periodic.
        """
        if (sigma is None) == (tempfactor is None):
            raise ValueError("Provide exactly one of `sigma` or `tempfactor`")
        if sigma is not None:
            if sigma < 0:
                raise ValueError(f"`sigma` must be non-negative (got {sigma})")
            tempfactor = 8 * π**2 * sigma**2
        if self.is_sparse:
            raise ValueError("`gaussian_filter` requires a dense grid (see `to_dense`)")

        shape, delta = self._params.shape, self._params.delta
        k = np.meshgrid(
            np.fft.fftfreq(shape[0], delta[0]),
            np.fft.fftfreq(shape[1], delta[1]),
            np.fft.rfftfreq(shape[2], delta[2]),
            indexing="ij",
            sparse=True,
        )
        envelope = np.exp(-tempfactor / 4 * sum(ki**2 for ki in k))
        envelope = self._backend.asarray(envelope, self.dtype)
        xp, axes = self.xp, (-3, -2, -1)

        def fn(x):
            batch = tuple(x.shape[:-1])
            ft = xp.fft.rfftn(xp.reshape(x, (*batch, *shape)), axes=axes)
            out = xp.fft.irfftn(ft * envelope, s=shape, axes=axes)
            return xp.reshape(xp.astype(out, self.dtype), (*batch, -1))

        return self._with_data(self._map_frames(fn))

    # --- arithmetic: between a grid or an ensemble and a number or a single grid ---

    def _broadcast_with(self, other) -> GridBase:
        # The operand whose type the result of `self ⊕ other` takes
        if isinstance(other, Number):
            return self
        if self._is_ensemble and other._is_ensemble:
            raise TypeError(
                "Operations between ensembles are not supported "
                "(use `GridEnsemble.concatenate` to join ensembles)"
            )
        self._params.check_compatible(other._params)
        if other.backend != self.backend:
            raise TypeError(
                f"Cannot combine grids on backends '{self.backend}' and "
                f"'{other.backend}' (use `.to(...)`)"
            )
        return other if other._is_ensemble else self

    def _binary(self, other, op, reflected=False):
        if not isinstance(other, (Number, GridBase)):
            return NotImplemented
        target = self._broadcast_with(other)
        other = other._data if isinstance(other, GridBase) else other
        a, b = (other, self._data) if reflected else (self._data, other)
        return target._with_data(op(a, b))

    def __neg__(self):
        return self._with_data(-self._data)

    def __abs__(self):
        return self._with_data(abs(self._data))


def _make_binary_methods(op):
    def method(self, other):
        return self._binary(other, op)

    def rmethod(self, other):
        return self._binary(other, op, reflected=True)

    return method, rmethod


for _name in ["add", "sub", "mul", "truediv", "pow"]:
    _method, _rmethod = _make_binary_methods(getattr(operator, _name))
    setattr(GridBase, f"__{_name}__", _method)
    setattr(GridBase, f"__r{_name}__", _rmethod)
