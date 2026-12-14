from __future__ import annotations

import itertools

import MDAnalysis as mda
import numpy as np
from MDAnalysis.lib.distances import minimize_vectors
from MDAnalysis.lib.mdamath import triclinic_vectors

from cryomap.transformations import unwrap_consecutive, wrap_around

DIMENSIONS = np.array([30.0, 32.0, 35.0, 70.0, 80.0, 85.0])


def make_universe(positions, atom_resindex=None):
    n_residues = 1 if atom_resindex is None else max(atom_resindex) + 1
    u = mda.Universe.empty(
        len(positions),
        n_residues=n_residues,
        atom_resindex=atom_resindex,
        trajectory=True,
    )
    u.dimensions = DIMENSIONS
    u.atoms.positions = positions
    return u


def nearest_images(points, ref):
    """Image of each point closest to an atom of `ref`, among 5³ images."""
    lattice = np.array(list(itertools.product(range(-2, 3), repeat=3)))
    images = points[:, None] + lattice @ triclinic_vectors(DIMENSIONS)  # (n, 125, 3)
    d = np.linalg.norm(images[:, :, None] - ref, axis=-1).min(axis=2)  # (n, 125)
    best = np.argmin(d, axis=1)
    return images[np.arange(len(points)), best], d.min(axis=1)


def test_unwrap_consecutive():
    # Random walk of 1.5 Å steps, longer than the box, wrapped into it
    rng = np.random.default_rng(0)
    steps = rng.normal(size=(500, 3))
    chain = np.cumsum(1.5 * steps / np.linalg.norm(steps, axis=1)[:, None], axis=0)
    u = make_universe(chain)
    u.atoms.wrap()
    expected = chain - chain[0] + u.atoms.positions[0]
    assert not np.allclose(u.atoms.positions, expected, atol=1e-3)

    unwrap_consecutive(u.atoms)(u.trajectory.ts)
    np.testing.assert_allclose(u.atoms.positions, expected, atol=1e-4)


def test_wrap_around():
    rng = np.random.default_rng(0)
    # Elongated solute, as long as the box, and solvent atoms anywhere
    solute = np.linspace((0, 0, 0), (28, 6, 4), 40) + rng.normal(0, 0.5, (40, 3))
    solvent = rng.uniform(-40, 70, (300, 3))
    expected, distance = nearest_images(solvent, solute)

    for cutoff in (None, 6.0):
        u = make_universe(np.concatenate([solute, solvent]))
        wrap_around(u.atoms[40:], u.atoms[:40], cutoff=cutoff)(u.trajectory.ts)
        result = u.atoms.positions[40:]
        np.testing.assert_allclose(u.atoms.positions[:40], solute, atol=1e-5)
        close = distance <= (np.inf if cutoff is None else cutoff)
        np.testing.assert_allclose(result[close], expected[close], atol=1e-3)
        # Beyond the cutoff, around the center of the solute
        vectors = result[~close] - solute.mean(axis=0)
        np.testing.assert_allclose(vectors, minimize_vectors(vectors, DIMENSIONS))

    # Whole waters (residues 1 to 100) placed by their centers
    centers = rng.uniform(-40, 70, (100, 3))
    waters = (centers[:, None] + rng.uniform(-0.6, 0.6, (100, 3, 3))).reshape(-1, 3)
    centers = waters.reshape(100, 3, 3).mean(axis=1)
    shifts = nearest_images(centers, solute)[0] - centers
    resindex = [0] * 40 + list(np.repeat(np.arange(1, 101), 3))
    u = make_universe(np.concatenate([solute, waters]), resindex)
    wrap_around(u.atoms[40:], u.atoms[:40], compound="residues")(u.trajectory.ts)
    np.testing.assert_allclose(
        u.atoms.positions[40:], waters + np.repeat(shifts, 3, axis=0), atol=1e-3
    )
