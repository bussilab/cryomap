"""Density maps along a trajectory, as an MDAnalysis analysis.
"""

from __future__ import annotations

import numpy as np
from MDAnalysis import AtomGroup
from MDAnalysis.analysis.align import rotation_matrix
from MDAnalysis.analysis.base import AnalysisBase
from MDAnalysis.analysis.results import ResultsGroup
from scipy.spatial import cKDTree

from cryomap.backends import require_backend, to_numpy
from cryomap.density import ForwardModel
from cryomap.grids import Grid, GridEnsemble, GridParams
from cryomap.transformations import _compound_index


class ForwardDensity(AnalysisBase):
    """Density maps of the atoms of `ag` on `params` along the trajectory.

    The trajectory should be properly wrapped so that the desired atoms overlap with
    the volume specified by `params`, and aligned, either in memory, using
    `transformations` (see `cryomap.transformations` for a workflow), or with
    `align`:

    - with `align` and `reference` (AtomGroups matched atom by atom), the atoms of
      `ag` are moved by the best fit (rotation and translation) of `align` onto
      `reference`, as `MDAnalysis.transformations.fit_rot_trans`;
    - with `align_radius` and `out_radius` (Å) as well, the fit is local: each
      `compound` of `align` ("atoms", "residues", etc.) is fitted on the atoms of
      `align` within `align_radius` of it, and copies the atoms of `ag` within
      `out_radius` of it. An atom with N copies has them weighted by 1/N; atoms
      far from all compounds are left out. The neighborhoods are found in each
      frame, without periodic images: make the system whole first.

    In each frame, only the atoms that may reach a stored voxel are computed (see
    `ForwardModel.atoms_in_range`).
    If present in the topology, `occupancies` and `tempfactors` will be taken into
    account (defaulting to 1 and 0, resp.).
    After `run`, ``results.map`` is the average map and, with ``ensemble=True``,
    ``results.ensemble`` holds the map of every frame (numpy-backed), with the
    trajectory frame numbers and times in its ``frame_info`` ("frame", "time").
    Other keyword arguments go to ``ForwardModel.from_atomgroup`` (`cutoff`, `backend`,
    `device`, `dtype`, `chunk_size`, `convention`). Note that
    ``ForwardDensity(*args, backend=...)`` selects the array API (numpy, cupy, etc.)
    while ``run(backend=...)`` selects the MDAnalysis parallelization backend.
    """

    _analysis_algorithm_is_parallelizable = True

    @classmethod
    def get_supported_backends(cls):
        return ("serial", "multiprocessing", "dask")

    def _get_aggregator(self):
        return ResultsGroup(
            lookup={
                "frames": ResultsGroup.flatten_sequence,
                "sum": ResultsGroup.ndarray_sum,
                "count": sum,
            }
        )

    def __init__(
        self,
        ag: AtomGroup,
        params: GridParams,
        align: AtomGroup | None = None,
        reference: AtomGroup | None = None,
        align_radius: float | None = None,
        out_radius: float | None = None,
        compound: str = "residues",
        ensemble: bool = False,
        verbose: bool = False,
        **model_kwargs,
    ):
        super().__init__(ag.universe.trajectory, verbose=verbose)
        # Only check availability here: probing the device (e.g. initializing
        # CUDA) before forking workers would break multiprocessing.
        require_backend(model_kwargs.get("backend", "numpy"))
        self._atoms = ag
        self.params = params
        self.ensemble = ensemble
        self._model_kwargs = model_kwargs

        if (align is None) != (reference is None):
            raise ValueError("`align` and `reference` go together")
        if (align_radius is None) != (out_radius is None):
            raise ValueError("`align_radius` and `out_radius` go together")
        if align is None and align_radius is not None:
            raise ValueError("`align_radius` needs `align` and `reference`")
        if align is not None and len(align) != len(reference):
            raise ValueError(
                f"`align` has {len(align)} atoms but `reference` has {len(reference)}"
            )
        self._align = align
        self.align_radius = align_radius
        self.out_radius = out_radius
        if align is not None:
            self._reference = reference.positions.astype(np.float64)
            local = align_radius is not None
            self._compounds = _compound_index(align, compound if local else "group")

    def __getstate__(self):
        # Device arrays are not sent between processes
        state = self.__dict__.copy()
        state.pop("_model", None)
        state.pop("_sum", None)
        return state

    def _prepare(self):
        self._model = ForwardModel.from_atomgroup(
            self._atoms, self.params, **self._model_kwargs
        )
        self._sum = None
        self.results.clear()
        self.results.sum = np.zeros(self.params.n_voxels)
        self.results.count = 0
        if self.ensemble:
            self.results.frames = []

    def _single_frame(self):
        if self._align is None:
            coords = self._atoms.positions
            keep = self._model.atoms_in_range(coords)
            rho = self._model(coords[keep], atoms=keep).data
        else:
            coords, atoms, weights = self._aligned_copies()
            keep = self._model.atoms_in_range(coords)
            rho = self._model(coords[keep], atoms[keep], weights[keep]).data
        self._sum = rho if self._sum is None else self._sum + rho
        self.results.count += 1
        if self.ensemble:
            self.results.frames.append(to_numpy(rho))
        # Keep the running sum on device; transfer once at the end of this
        # (possibly partial, in parallel runs) block of frames.
        if self._frame_index == self.n_frames - 1:
            self.results.sum = to_numpy(self._sum)

    def _aligned_copies(self):
        # Positions, atom indices and weights of the copies of the atoms of `ag`
        mobile = self._align.positions.astype(np.float64)
        positions = self._atoms.positions.astype(np.float64)
        compounds = self._compounds

        # Fit of each compound, on the atoms of `align` near it (including its own,
        # so that all compounds appear in `fit`, in order)
        fit, near = _neighbors(mobile, compounds, mobile, self.align_radius)
        if np.any(np.bincount(fit) < 3):
            raise ValueError(
                "Some compounds have fewer than 3 atoms of `align` within "
                "`align_radius`"
            )
        rotations, centers, targets = [], [], []
        for group in np.split(near, np.flatnonzero(np.diff(fit)) + 1):
            x, y = mobile[group], self._reference[group]
            centers.append(x.mean(axis=0))
            targets.append(y.mean(axis=0))
            rotations.append(rotation_matrix(x - centers[-1], y - targets[-1])[0])
        rotations, centers, targets = map(np.array, (rotations, centers, targets))

        # Copies of the atoms of `ag` near each compound, moved by its fit
        copy, atoms = _neighbors(mobile, compounds, positions, self.out_radius)
        coords = positions[atoms] - centers[copy]
        coords = np.einsum("mij,mj->mi", rotations[copy], coords) + targets[copy]
        weights = 1.0 / np.bincount(atoms, minlength=len(positions))[atoms]
        return coords, atoms, weights

    def _conclude(self):
        mean = self.results.sum / max(self.results.count, 1)
        self.results.map = Grid(mean, self.params)
        if self.ensemble:
            frames = np.stack(self.results.pop("frames"))
            self.results.ensemble = GridEnsemble(
                frames,
                self.params,
                frame_info={"frame": self.frames, "time": self.times},
            )


def _neighbors(centers, compounds, points, radius):
    # Unique pairs (compound, point) with the point within `radius` of an atom of
    # the compound at `centers`, sorted by compound. Without `radius`, the single
    # compound 0 pairs with all points.
    n = len(points)
    if radius is None:
        return np.zeros(n, dtype=int), np.arange(n)
    pairs = cKDTree(centers).sparse_distance_matrix(
        cKDTree(points), radius, output_type="ndarray"
    )
    shape = (compounds.max() + 1, n)
    keys = np.unique(np.ravel_multi_index((compounds[pairs["i"]], pairs["j"]), shape))
    return np.unravel_index(keys, shape)
