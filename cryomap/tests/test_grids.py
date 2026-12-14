from __future__ import annotations

import warnings

import gemmi
import numpy as np
import pytest

import cryomap
from cryomap import Grid, GridEnsemble, correlation, read_ensemble
from cryomap.grids import ensemble as ensemble_module


@pytest.fixture
def grid(params):
    rng = np.random.default_rng(0)
    return Grid(rng.random(params.shape, dtype=np.float32), params)


@pytest.mark.parametrize("fmt", ["mrc", "dx", "npz"])
def test_io_roundtrip(tmp_path, grid, fmt):
    path = tmp_path / f"map.{fmt}"
    getattr(grid, f"write_{fmt}")(path)
    result = getattr(cryomap, f"read_{fmt}")(path)
    assert result.params.compatible(grid.params)
    # DX stores 6 decimals
    np.testing.assert_allclose(result.data, grid.data, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "start, origin, imod_flags, expected, ambiguous",
    [
        ((2, 4, 6), (0, 0, 0), None, (1.0, 2.4, 3.3), False),  # CCP4
        ((0, 0, 0), (1, 2, 3), None, (1, 2, 3), False),  # MRC2014
        ((2, 4, 6), (1.0, 2.4, 3.3), None, (1.0, 2.4, 3.3), False),  # consistent
        ((2, 4, 6), (1, 2, 3), None, (1, 2, 3), True),  # conflicting: as ChimeraX
        ((0, 0, 0), (1, 2, 3), 4, (1, 2, 3), False),  # IMOD, MRC2014 sign
        ((0, 0, 0), (1, 2, 3), 0, (-1, -2, -3), True),  # IMOD, old sign
    ],
)
def test_mrc_origin(tmp_path, grid, start, origin, imod_flags, expected, ambiguous):
    path = tmp_path / "map.mrc"
    grid.write_mrc(path)
    mrc = gemmi.read_ccp4_map(str(path))
    for i in range(3):
        mrc.set_header_i32(5 + i, start[i])  # NXSTART, NYSTART, NZSTART
        mrc.set_header_float(50 + i, origin[i])  # ORIGIN
    if imod_flags is not None:
        mrc.set_header_i32(39, 1146047817)  # imodStamp
        mrc.set_header_i32(40, imod_flags)
    mrc.write_ccp4_map(str(path))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        result = cryomap.read_mrc(path)
    assert any(issubclass(w.category, UserWarning) for w in caught) == ambiguous
    np.testing.assert_allclose(result.params.origin, expected, atol=1e-5)


def test_sparse_grids(tmp_path, grid):
    mask = grid.array > 0.5
    sparse = grid.to_sparse(mask=mask)
    dense = sparse.to_dense(fill_value=-1)
    np.testing.assert_array_equal(dense.array, np.where(mask, grid.array, -1))

    sparse.write_npz(tmp_path / "map.npz")
    result = cryomap.read_npz(tmp_path / "map.npz")
    assert result.params == sparse.params
    np.testing.assert_array_equal(result.data, sparse.data)

    # Trimming shrinks the box to the stored voxels (here clipped along z), and
    # never enlarges it
    local = np.zeros_like(mask)
    local[3:9, 5:12, 1:6] = mask[3:9, 5:12, 1:6]
    sparse = grid.to_sparse(mask=local)
    trimmed = sparse.trim(1.0)
    assert trimmed.data is sparse.data
    np.testing.assert_allclose(trimmed.voxel_coords(), sparse.voxel_coords())
    pad = np.ceil(1.0 / np.asarray(grid.params.delta)).astype(int)
    ijk = np.argwhere(local)
    lo = np.maximum(ijk.min(0) - pad, 0)
    hi = np.minimum(ijk.max(0) + pad + 1, grid.params.shape)
    box = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
    expected = np.where(local, grid.array, -1)[box]
    np.testing.assert_array_equal(trimmed.to_dense(fill_value=-1).array, expected)
    assert sparse.trim(np.inf).params == sparse.params
    assert grid.trim(1.0).params is grid.params


def test_resampling(grid):
    values = grid.interpolate(grid.voxel_coords())
    np.testing.assert_allclose(values, grid.data, atol=1e-5)

    moved = grid.translate([grid.params.delta[0], 0, 0])
    np.testing.assert_allclose(moved.array[1:], grid.array[:-1], atol=1e-5)
    np.testing.assert_array_equal(moved.array[0], 0)

    # A quarter turn about the center of a cubic grid permutes the voxels
    cube = Grid(grid.array[:8, :8, :8])
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    rotated = cube.rotate(R, point=(3.5, 3.5, 3.5))
    assert not np.allclose(rotated.data, cube.data)
    back = rotated.rotate(R.T, point=(3.5, 3.5, 3.5))
    np.testing.assert_allclose(back.data, cube.data, atol=1e-5)


def test_ensemble(tmp_path, params, monkeypatch):
    rng = np.random.default_rng(0)
    data = rng.random((6, params.size))
    weights = rng.random(6)
    weights[2] = 0.0
    time = np.arange(6) * 10.0
    ens = GridEnsemble(data, params, weights=weights, frame_info={"time": time})

    w = weights / weights.sum()
    mean = w @ data
    var = w @ (data - mean) ** 2
    np.testing.assert_allclose(ens.mean().data, mean)
    np.testing.assert_allclose(ens.var().data, var)
    np.testing.assert_allclose(ens.var(ddof=1).data, var / (1 - np.sum(w**2)))
    unweighted_std = ens.std(use_weights=False, ddof=1).data
    np.testing.assert_allclose(unweighted_std, data.std(axis=0, ddof=1))
    np.testing.assert_allclose(ens.reduce("max").data, np.delete(data, 2, 0).max(0))
    median = ens.reduce("median", use_weights=False).data
    np.testing.assert_allclose(median, np.median(data, axis=0))
    np.testing.assert_allclose(ens.reduce(lambda x, weights: weights @ x).data, mean)

    # Memory-mapped, processed by blocks of 4 frames
    ens.write(tmp_path / "ensemble")
    monkeypatch.setattr(ensemble_module, "MMAP_CHUNK_BYTES", 4 * params.size * 8)
    mmapped = read_ensemble(tmp_path / "ensemble", mmap=True)
    assert isinstance(mmapped.data, np.memmap)
    np.testing.assert_allclose(mmapped.var().data, var)
    np.testing.assert_allclose(mmapped.reduce("max").data, ens.reduce("max").data)

    # Resampling and filtering apply to each frame, also by blocks
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    region = np.zeros(params.shape, dtype=bool)
    region[3:9, 5:12, 2:6] = True
    for op in [
        lambda g: g.shift_origin([1.0, -2.0, 0.5]),
        lambda g: g.translate([0.3, 0.0, -0.2]),
        lambda g: g.rotate(R, point=(5.0, 5.0, 5.0), order=3),
        lambda g: g.gaussian_filter(sigma=0.8),
        lambda g: g.to_sparse(mask=region).trim(1.0),
    ]:
        result = op(mmapped)
        assert isinstance(result, GridEnsemble)
        assert result.params == op(ens[0]).params
        np.testing.assert_allclose(result.data, [op(f).data for f in ens], atol=1e-12)
        np.testing.assert_array_equal(result.log_weights, ens.log_weights)
        np.testing.assert_array_equal(result.frame_info["time"], time)

    # Frame metadata follows the frames through I/O, indexing and concatenation
    np.testing.assert_array_equal(mmapped.frame_info["time"], time)
    late = mmapped[time > 25]
    np.testing.assert_array_equal(late.frame_info["time"], [30, 40, 50])
    joined = GridEnsemble.concatenate([ens.with_frame_info(replica=np.zeros(6)), late])
    np.testing.assert_array_equal(joined.frame_info["time"], [*time, 30, 40, 50])
    assert list(joined.frame_info) == ["time"]

    # Broadcasting with a single map, and per-frame metrics
    np.testing.assert_allclose((ens - ens[0]).data, data - data[0])
    with pytest.raises(TypeError):
        ens + ens
    expected = [np.corrcoef(frame, data[0])[0, 1] for frame in data]
    np.testing.assert_allclose(correlation(mmapped, ens[0]), expected)
