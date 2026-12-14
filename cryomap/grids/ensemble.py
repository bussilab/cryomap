from __future__ import annotations

import operator
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from cryomap.backends import logsumexp, softmax, to_numpy
from cryomap.grids.base import GridBase, as_array
from cryomap.grids.grid import Grid
from cryomap.grids.params import GridParams

# Size (bytes) of the blocks of frames processed at once when memory-mapped
MMAP_CHUNK_BYTES = 256 * 2**20

# Prefix of the frame metadata entries in ``meta.npz``
_FRAME_INFO_PREFIX = "frame_info."


class GridEnsemble(GridBase):
    """F weighted maps on the same `params`.

    `data` has shape (F, n_voxels) or (F, X, Y, Z), and may be memory-mapped.
    Frame weights are given as non-negative `weights` or as `log_weights`
    (default: uniform). `frame_info` optionally maps names to numpy arrays of
    per-frame metadata (first axis F, e.g. "time", "frame", "replica"), which
    follow the frames through indexing, concatenation and I/O but take no part
    in computations. Single grids broadcast over the frames in arithmetic, and
    reductions over the frames return a `Grid`.
    """

    _is_ensemble = True

    def __init__(
        self,
        data,
        params: GridParams,
        *,
        weights=None,
        log_weights=None,
        frame_info: Mapping | None = None,
    ):
        data = as_array(data)
        if data.ndim == 4:
            if params.is_sparse or tuple(data.shape[1:]) != params.shape:
                raise ValueError(
                    f"4D data of shape {tuple(data.shape)} does not match {params}"
                )
            data = data.reshape(data.shape[0], -1)
        if data.ndim != 2:
            raise ValueError(
                f"Ensemble data must be (F, n_voxels) or (F, X, Y, Z) "
                f"(got shape {tuple(data.shape)})"
            )
        super().__init__(data, params)
        self._log_weights = self._init_log_weights(weights, log_weights)
        self._frame_info = self._init_frame_info(frame_info)

    def _init_frame_info(self, frame_info):
        frame_info = {str(k): to_numpy(v) for k, v in (frame_info or {}).items()}
        for k, v in frame_info.items():
            if v.ndim == 0 or v.shape[0] != self.n_frames:
                raise ValueError(
                    f"frame_info[{k!r}] must have {self.n_frames} entries along "
                    f"its first axis (got shape {v.shape})"
                )
        return frame_info

    def _init_log_weights(self, weights, log_weights):
        if weights is not None and log_weights is not None:
            raise ValueError("Provide at most one of `weights` or `log_weights`")
        be, xp = self._backend, self.xp
        dtype = self.dtype if xp.isdtype(self.dtype, "real floating") else xp.float64
        if weights is None and log_weights is None:
            return xp.zeros(self.n_frames, dtype=dtype, device=be.device)
        if weights is not None:
            weights = be.asarray(weights, dtype)
            if bool(xp.any(weights < 0)):
                raise ValueError("`weights` must be non-negative")
            with np.errstate(divide="ignore"):  # log(0) = -inf is intended
                log_weights = xp.log(weights)
        else:
            log_weights = be.asarray(log_weights, dtype)
        if tuple(log_weights.shape) != (self.n_frames,):
            raise ValueError(
                f"Expected {self.n_frames} weights "
                f"(got shape {tuple(log_weights.shape)})"
            )
        if bool(xp.any(xp.isnan(log_weights) | (log_weights == xp.inf))):
            raise ValueError("Weights must be finite (log-weights may be -inf)")
        if bool(xp.all(log_weights == -xp.inf)):
            raise ValueError("At least one frame must have a non-zero weight")
        return log_weights

    def _with_data(self, data, params=None):
        params = self._params if params is None else params
        return GridEnsemble(
            data, params, log_weights=self._log_weights, frame_info=self._frame_info
        )

    def _convert_arrays(self, fn):
        return GridEnsemble(
            fn(self._data),
            self._params,
            log_weights=fn(self._log_weights),
            frame_info=self._frame_info,
        )

    def __repr__(self):
        info = f", frame_info={list(self._frame_info)}" if self._frame_info else ""
        return (
            f"GridEnsemble(n_frames={self.n_frames}, {self._params}, "
            f"backend={self.backend}, dtype={self.dtype}{info})"
        )

    # --- construction ---

    @classmethod
    def from_grids(
        cls,
        grids: Sequence[Grid],
        *,
        weights=None,
        log_weights=None,
        frame_info: Mapping | None = None,
    ) -> GridEnsemble:
        """Ensemble of compatible single grids."""
        grids = list(grids)
        if not grids or not all(isinstance(g, Grid) for g in grids):
            raise TypeError("`from_grids` expects a non-empty sequence of `Grid`")
        ref = grids[0]
        for g in grids[1:]:
            ref._broadcast_with(g)  # checks params and backend
        data = ref.xp.stack([g.data for g in grids], axis=0)
        return cls(
            data,
            ref.params,
            weights=weights,
            log_weights=log_weights,
            frame_info=frame_info,
        )

    @classmethod
    def concatenate(cls, ensembles: Sequence[GridEnsemble]) -> GridEnsemble:
        """Join the frames of ensembles, keeping their raw log-weights.

        Only the `frame_info` entries present in all ensembles are kept.
        """
        ensembles = list(ensembles)
        if not ensembles:
            raise ValueError("Need at least one ensemble")
        ref = ensembles[0]
        for e in ensembles[1:]:
            ref.params.check_compatible(e.params)
            if e.backend != ref.backend:
                raise TypeError("All ensembles must be on the same backend")
        xp = ref.xp
        keys = [k for k in ref._frame_info if all(k in e.frame_info for e in ensembles)]
        return cls(
            xp.concat([e.data for e in ensembles], axis=0),
            ref.params,
            log_weights=xp.concat([e.log_weights for e in ensembles], axis=0),
            frame_info={
                k: np.concatenate([e._frame_info[k] for e in ensembles]) for k in keys
            },
        )

    # --- frames and weights ---

    @property
    def n_frames(self) -> int:
        """Number of frames."""
        return int(self._data.shape[0])

    def __len__(self):
        return self.n_frames

    def __iter__(self):
        for i in range(self.n_frames):
            yield self[i]

    def __getitem__(self, key):
        if isinstance(key, (int, np.integer)):
            return Grid(self._data[int(key)], self._params)
        if not isinstance(key, slice):
            key = self._backend.asarray(key)
        host_key = key if isinstance(key, slice) else to_numpy(key)
        return GridEnsemble(
            self._data[key],
            self._params,
            log_weights=self._log_weights[key],
            frame_info={k: v[host_key] for k, v in self._frame_info.items()},
        )

    @property
    def frame_info(self) -> dict:
        """Per-frame metadata, as a dict of numpy arrays (first axis F)."""
        return dict(self._frame_info)

    def with_frame_info(self, **arrays) -> GridEnsemble:
        """Same ensemble with the given `frame_info` entries added or replaced."""
        return GridEnsemble(
            self._data,
            self._params,
            log_weights=self._log_weights,
            frame_info={**self._frame_info, **arrays},
        )

    @property
    def log_weights(self):
        """Unnormalized log-weights (F,)."""
        return self._log_weights

    @property
    def weights(self):
        """Normalized weights (F,)."""
        return softmax(self._log_weights)

    @property
    def ess(self):
        """Effective sample size of the weights."""
        lw = self._log_weights
        return self.xp.exp(2 * logsumexp(lw) - logsumexp(2 * lw))

    def with_weights(self, weights=None, *, log_weights=None) -> GridEnsemble:
        """Same frames with new `weights` or `log_weights` (default: uniform)."""
        return GridEnsemble(
            self._data,
            self._params,
            weights=weights,
            log_weights=log_weights,
            frame_info=self._frame_info,
        )

    # --- iteration over blocks of frames (several only when memory-mapped) ---

    def _chunks(self):
        size = self.n_frames
        if isinstance(self._data, np.memmap):
            frame_bytes = self._params.n_voxels * self._data.dtype.itemsize
            size = MMAP_CHUNK_BYTES // frame_bytes
        size = max(size, 1)
        for start in range(0, self.n_frames, size):
            sl = slice(start, start + size)
            yield sl, self._data[sl]

    def _fold(self, fn, combine=operator.add):
        out = None
        for sl, x in self._chunks():
            part = fn(sl, x)
            out = part if out is None else combine(out, part)
        return out

    def _map_frames(self, fn):
        return self.xp.concat([fn(x) for _, x in self._chunks()], axis=0)

    # --- reductions over frames ---

    def reduce(self, op: str | Callable, use_weights: bool = True, **kwargs) -> Grid:
        """Reduce over the frames into a `Grid`.

        `op` is a built-in reduction ("mean", "var", "std", "min", "max", "sum"),
        the name of an `xp` function (unweighted only), or a callable taking the
        data array (and the normalized ``weights=`` if weighted) and returning
        (n_voxels,) values. `use_weights=False` ignores the weights; with them,
        "min" and "max" skip frames of zero weight. Keyword arguments go to `op`
        (e.g. ``ddof`` for "var" and "std"). Memory-mapped data is processed in
        blocks of `MMAP_CHUNK_BYTES`.
        """
        if callable(op):
            if use_weights:
                result = op(self._data, weights=self.weights, **kwargs)
            else:
                result = op(self._data, **kwargs)
        elif not isinstance(op, str):
            raise TypeError(f"`op` must be a string or a callable (got {op!r})")
        elif hasattr(self, f"_reduce_{op}"):
            result = getattr(self, f"_reduce_{op}")(use_weights, **kwargs)
        elif use_weights:
            raise ValueError(
                f"No weighted implementation of '{op}'; use `use_weights=False` "
                "or pass a callable"
            )
        elif hasattr(self.xp, op):
            result = getattr(self.xp, op)(self._data, axis=0, **kwargs)
        else:
            raise ValueError(f"Unknown reduction '{op}'")

        shape = tuple(getattr(result, "shape", ()))
        if shape != (self._params.n_voxels,):
            raise ValueError(
                f"Reduction {op!r} returned shape {shape}, expected "
                f"({self._params.n_voxels},)"
            )
        return Grid(result, self._params)

    def mean(self, use_weights: bool = True, **kwargs) -> Grid:
        """Mean over the frames (see `reduce`)."""
        return self.reduce("mean", use_weights, **kwargs)

    def var(self, use_weights: bool = True, **kwargs) -> Grid:
        """Variance over the frames; weighted ``ddof=1`` uses reliability weights."""
        return self.reduce("var", use_weights, **kwargs)

    def std(self, use_weights: bool = True, **kwargs) -> Grid:
        """Standard deviation over the frames (see `var`)."""
        return self.reduce("std", use_weights, **kwargs)

    def _frame_weights(self, use_weights):
        if use_weights:
            return self.weights
        lw = self._log_weights
        return self.xp.full_like(lw, 1 / self.n_frames)

    def _reduce_mean(self, use_weights):
        w = self._frame_weights(use_weights)
        return self._fold(lambda sl, x: w[sl] @ x)

    def _reduce_var(self, use_weights, ddof=0):
        w = self._frame_weights(use_weights)
        mean = self._reduce_mean(use_weights)
        var = self._fold(lambda sl, x: w[sl] @ (x - mean) ** 2)
        if not use_weights:
            return var * self.n_frames / (self.n_frames - ddof)
        if ddof == 0:
            return var
        if ddof == 1:  # reliability weights
            return var / (1 - float(self.xp.sum(w**2)))
        raise ValueError("Weighted variance only supports ddof=0 or 1")

    def _reduce_std(self, use_weights, ddof=0):
        return self.xp.sqrt(self._reduce_var(use_weights, ddof))

    def _extremum(self, use_weights, reduce, combine, fill):
        # With weights, frames of zero weight are excluded
        xp = self.xp
        valid = self._log_weights > -xp.inf

        def fn(sl, x):
            if use_weights:
                x = xp.where(valid[sl, None], x, fill)
            return reduce(x, axis=0)

        return self._fold(fn, combine)

    def _reduce_min(self, use_weights):
        xp = self.xp
        return self._extremum(use_weights, xp.min, xp.minimum, xp.inf)

    def _reduce_max(self, use_weights):
        xp = self.xp
        return self._extremum(use_weights, xp.max, xp.maximum, -xp.inf)

    def _reduce_sum(self, use_weights):
        if use_weights:
            raise ValueError(
                "A weighted sum is not defined (log-weights are only defined up "
                "to a constant); use `use_weights=False` or 'mean'"
            )
        return self._fold(lambda sl, x: self.xp.sum(x, axis=0))

    # --- I/O ---

    def write(self, path):
        """Write as a directory with ``data.npy`` (memory-mappable) and ``meta.npz``."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "data.npy", to_numpy(self._data))
        np.savez(
            path / "meta.npz",
            log_weights=to_numpy(self._log_weights),
            **self._params.asdict(),
            **{_FRAME_INFO_PREFIX + k: v for k, v in self._frame_info.items()},
        )


def read_ensemble(path, mmap: bool = False) -> GridEnsemble:
    """Read an ensemble written by `GridEnsemble.write`, memory-mapped if `mmap`."""
    path = Path(path)
    data = np.load(path / "data.npy", mmap_mode="r" if mmap else None)
    with np.load(path / "meta.npz") as meta:
        params = GridParams.from_dict(meta)
        frame_info = {
            k.removeprefix(_FRAME_INFO_PREFIX): meta[k]
            for k in meta.files
            if k.startswith(_FRAME_INFO_PREFIX)
        }
        return GridEnsemble(
            data, params, log_weights=meta["log_weights"], frame_info=frame_info
        )
