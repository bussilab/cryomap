from __future__ import annotations

import gemmi
import MDAnalysis as mda
import numpy as np
import pytest
from MDAnalysis.coordinates.memory import MemoryReader
from MDAnalysis.transformations import fit_rot_trans
from scipy.spatial.transform import Rotation

from cryomap import ForwardDensity, ForwardModel, GridParams, dot
from cryomap.backends import BackendUnavailableError, get_backend, to_numpy
from cryomap.masks import within
from cryomap.scattering import (
    atom_gaussians,
    gaussian_params,
    get_elements,
    sf_coefficients,
)


def brute_force(coords, amplitude, inv_var, params, cutoff):
    d2 = np.sum((params.voxel_coords()[:, None] - coords) ** 2, axis=-1)  # (V, N)
    rho = np.sum(amplitude * np.exp(-0.5 * inv_var * d2[..., None]), axis=-1)
    return np.sum(np.where(d2 <= cutoff**2, rho, 0), axis=-1)


@pytest.mark.parametrize("convention", ["itc", "emmivox"])
@pytest.mark.parametrize("sparse", [False, True])
def test_forward_model_matches_brute_force(universe, params, convention, sparse):
    if sparse:
        params = params.sparse(np.arange(0, params.size, 7))
    atoms = universe.atoms
    model = ForwardModel.from_atomgroup(
        atoms, params, convention=convention, dtype="float64", chunk_size=7
    )
    grid = model(atoms.positions)
    gaussians = atom_gaussians(atoms, convention=convention)
    expected = brute_force(atoms.positions.astype(float), *gaussians, params, 4.0)
    np.testing.assert_allclose(grid.data, expected, rtol=1e-10, atol=1e-12)


def test_single_atom_matches_gemmi():
    atom = gemmi.Atom()
    atom.element = gemmi.Element("S")
    atom.pos = gemmi.Position(6, 6, 6)
    atom.b_iso = 20.0
    atom.occ = 1.0
    residue = gemmi.Residue()
    residue.add_atom(atom)
    chain = gemmi.Chain("A")
    chain.add_residue(residue)
    model = gemmi.Model("1")
    model.add_chain(chain)
    st = gemmi.Structure()
    st.add_model(model)
    st.cell = gemmi.UnitCell(12, 12, 12, 90, 90, 90)
    st.spacegroup_hm = "P 1"

    dc = gemmi.DensityCalculatorE()
    dc.d_min, dc.rate, dc.blur, dc.cutoff = 0.5, 1.5, 0.0, 1e-8
    dc.set_grid_cell_and_spacegroup(st)
    dc.put_model_density_on_grid(st[0])
    expected = np.asarray(dc.grid)

    params = GridParams(expected.shape, delta=12 / expected.shape[0])
    gaussians = gaussian_params(*sf_coefficients(["S"]), [20.0])
    grid = ForwardModel(*gaussians, params, cutoff=6.0, dtype="float64")([[6, 6, 6]])
    np.testing.assert_allclose(grid.array, expected, atol=1e-5 * expected.max())


def test_gaussian_filter_adds_tempfactors():
    # Blurring a map by B is the same as adding B to the atomic B-factors
    params = GridParams((40, 40, 40), delta=0.5)

    def oxygen(tempfactor):
        gaussians = gaussian_params(*sf_coefficients(["O"]), [tempfactor])
        model = ForwardModel(*gaussians, params, cutoff=12.0, dtype="float64")
        return model([[10.0, 10.0, 10.0]])

    sharp, blurred = oxygen(60.0), oxygen(100.0)
    sigma = np.sqrt(40.0 / (8 * np.pi**2))
    for result, expected, rtol in [
        (sharp.gaussian_filter(tempfactor=40.0), blurred, 1e-10),
        (sharp.gaussian_filter(sigma=sigma), blurred, 1e-10),
        # Sharpening amplifies the (aliased) high frequencies
        (blurred.gaussian_filter(tempfactor=-40.0), sharp, 1e-5),
    ]:
        atol = rtol * expected.data.max()
        np.testing.assert_allclose(result.data, expected.data, atol=atol)


@pytest.mark.parametrize(
    "backend, device",
    [
        ("torch", "cpu"),
        ("torch", "cuda"),
        ("cupy", "cuda"),
        ("jax", "cpu"),
        ("jax", "cuda"),
    ],
)
def test_backends_match_numpy_and_differentiate(universe, params, backend, device):
    try:
        be = get_backend(backend, device)
    except BackendUnavailableError as e:
        pytest.skip(str(e))
    atoms = universe.select_atoms("not element H")
    x0 = atoms.positions.astype(float)
    reference = ForwardModel.from_atomgroup(atoms, params, cutoff=8.0, dtype="float64")
    target = reference(x0)
    model = ForwardModel.from_atomgroup(
        atoms, params, cutoff=8.0, backend=backend, device=device
    )
    result = model(x0)
    assert result.backend == backend
    assert result.device == be.device
    atol = 1e-5 * float(target.data.max())
    np.testing.assert_allclose(result.to("numpy").data, target.data, atol=atol)

    # Gaussian parameters computed on the backend
    a, b = (be.asarray(c, "float32") for c in sf_coefficients(get_elements(atoms)))
    amplitude, _ = gaussian_params(a, b, be.asarray(atoms.tempfactors, "float32"))
    expected = atom_gaussians(atoms)[0] / atoms.occupancies[:, None]
    np.testing.assert_allclose(to_numpy(amplitude), expected, rtol=1e-5)

    # Directional derivative of a score, against finite differences
    if backend == "cupy":
        return  # no autograd
    v = np.random.default_rng(1).normal(size=x0.shape)
    target_on_backend = target.to(backend, device, dtype="float32")
    if backend == "torch":
        import torch

        x = torch.tensor(x0, dtype=torch.float32, device=be.device, requires_grad=True)
        dot(model(x), target_on_backend).backward()
        grad = to_numpy(x.grad)
    else:
        import jax

        def score(x):
            return dot(model(x), target_on_backend)

        grad = np.asarray(jax.grad(score)(jax.numpy.asarray(x0, dtype="float32")))
    eps = 1e-4
    plus, minus = reference(x0 + eps * v), reference(x0 - eps * v)
    fd = (float(dot(plus, target)) - float(dot(minus, target))) / (2 * eps)
    assert np.sum(grad * v) == pytest.approx(fd, rel=1e-3)


def test_forward_density_serial_and_parallel(universe, params):
    atoms = universe.atoms
    model = ForwardModel.from_atomgroup(atoms, params)
    frames = [model(atoms.positions).data for _ in universe.trajectory]
    times = [ts.time for ts in universe.trajectory]
    for run_kwargs in [{}, dict(backend="multiprocessing", n_workers=2)]:
        fd = ForwardDensity(universe.atoms, params, ensemble=True).run(**run_kwargs)
        np.testing.assert_allclose(fd.results.ensemble.data, frames)
        np.testing.assert_allclose(fd.results.map.data, np.mean(frames, 0), rtol=1e-6)
        info = fd.results.ensemble.frame_info
        np.testing.assert_array_equal(info["frame"], np.arange(len(frames)))
        np.testing.assert_allclose(info["time"], times)


def test_atoms_in_range(universe, params):
    atoms = universe.atoms
    model = ForwardModel.from_atomgroup(atoms, params)

    # Sparse grid near a corner of the box: atoms far from it are skipped
    mask = within(params, [(0.0, 0.0, 0.0)], 3.0)
    sparse = ForwardModel.from_atomgroup(atoms, params.sparse(mask=mask))
    assert len(sparse.atoms_in_range(atoms.positions)) < len(atoms)
    frames = [
        model(atoms.positions).to_sparse(mask=mask).data for _ in universe.trajectory
    ]
    fd = ForwardDensity(atoms, params.sparse(mask=mask), ensemble=True).run()
    np.testing.assert_allclose(fd.results.ensemble.data, frames, rtol=1e-6)

    # Dense grid with atoms beyond its faces
    coords = atoms.positions + (-8.0, 0.0, 6.0)
    selected = model.atoms_in_range(coords)
    assert len(selected) < len(atoms)
    selected_map = model(coords[selected], atoms=selected)
    np.testing.assert_allclose(selected_map.data, model(coords).data)


@pytest.mark.parametrize("radii", [(None, None), (6.0, 3.0)])
def test_forward_density_aligns_rigid_motion(universe, params, radii):
    # Rigidly moved frames all give the map of the reference, also with copies
    atoms = universe.atoms
    x0 = atoms.positions.astype(float)
    rotations = Rotation.random(4, random_state=2).as_matrix()
    shift = np.array([10.0, -3.0, 2.0])
    frames = [(x0 - 6.0) @ r.T + i * shift for i, r in enumerate(rotations)]
    reference = mda.Merge(atoms).atoms
    universe.load_new(np.array(frames, dtype=np.float32), format=MemoryReader)
    expected = ForwardModel.from_atomgroup(atoms, params)(x0).data

    align_radius, out_radius = radii
    kwargs = dict(align_radius=align_radius, out_radius=out_radius, compound="atoms")
    for run_kwargs in [{}, dict(backend="multiprocessing", n_workers=2)]:
        fd = ForwardDensity(
            atoms, params, align=atoms, reference=reference, ensemble=True, **kwargs
        ).run(**run_kwargs)
        atol = 1e-5 * expected.max()
        np.testing.assert_allclose(fd.results.ensemble.data, [expected] * 4, atol=atol)


@pytest.mark.parametrize("radii", [(None, None), (100.0, 100.0)])
def test_forward_density_global_fit(universe, params, radii):
    # Without radii, or with radii beyond the system, as fit_rot_trans
    heavy = universe.select_atoms("not element H")
    universe.trajectory[0]
    reference = mda.Merge(heavy).atoms
    reference.positions += (1.0, 0.5, -0.5)

    fitted = universe.copy()
    fitted.trajectory.add_transformations(
        fit_rot_trans(fitted.select_atoms("not element H"), reference)
    )
    expected = ForwardDensity(fitted.atoms, params, ensemble=True).run()

    align_radius, out_radius = radii
    fd = ForwardDensity(
        universe.atoms,
        params,
        align=heavy,
        reference=reference,
        align_radius=align_radius,
        out_radius=out_radius,
        ensemble=True,
    ).run()
    expected_data = expected.results.ensemble.data
    atol = 1e-5 * expected_data.max()
    np.testing.assert_allclose(fd.results.ensemble.data, expected_data, atol=atol)
