"""Correspondence with the legacy torch forward model (`cryomap.legacy`).

`atomgroup_to_map` uses the EMMIVox Gaussians, so it is compared with
`ForwardModel` in the "emmivox" convention. The system avoids its known issues:
atom types equal the elements, and all atoms are farther than the cutoff (plus
one voxel) from the faces of the grid.
"""

from __future__ import annotations

import MDAnalysis as mda
import numpy as np
import pytest

from cryomap import ForwardModel, GridParams
from cryomap.backends import to_numpy

pytest.importorskip("torch")
from cryomap.legacy.torch_forward import atomgroup_to_map  # noqa: E402

pytestmark = pytest.mark.validation

CUTOFF = 4.0  # Å
PARAMS = GridParams((40, 36, 38), origin=(-3.2, 1.7, 0.4), delta=(0.5, 0.6, 0.55))


@pytest.fixture(scope="module")
def ag():
    rng = np.random.default_rng(1)
    n_atoms = 30
    elements = rng.choice(["C", "C", "N", "O", "S", "H"], n_atoms)
    u = mda.Universe.empty(n_atoms, trajectory=True)
    u.add_TopologyAttr("elements", elements)
    u.add_TopologyAttr("types", elements)  # legacy reads the types
    u.add_TopologyAttr("tempfactors", rng.uniform(5, 40, n_atoms))
    u.add_TopologyAttr("occupancies", rng.uniform(0.5, 1, n_atoms))
    origin, delta = np.array(PARAMS.origin), np.array(PARAMS.delta)
    margin = CUTOFF + 2 * delta
    end = origin + (np.array(PARAMS.shape) - 1) * delta
    u.atoms.positions = rng.uniform(origin + margin, end - margin, (n_atoms, 3))
    return u.atoms


# Checks that the legacy map equals cryomap's, on all voxels or a subset of them.
@pytest.mark.parametrize("sparse", [False, True])
def test_legacy_forward_model(ag, sparse):
    indices = None
    params = PARAMS
    if sparse:
        rng = np.random.default_rng(2)
        indices = np.sort(rng.choice(PARAMS.size, PARAMS.size // 10, replace=False))
        params = PARAMS.sparse(indices)

    legacy = atomgroup_to_map(
        ag,
        PARAMS.shape,
        PARAMS.delta,
        PARAMS.origin,
        vox_indices=indices,
        cutoff=CUTOFF,
    )
    model = ForwardModel.from_atomgroup(ag, params, convention="emmivox", cutoff=CUTOFF)
    new = model(ag.positions)

    assert legacy.params.compatible(params)  # same voxels, float32 geometry
    expected = to_numpy(new.data)
    assert expected.max() > 0
    np.testing.assert_allclose(
        to_numpy(legacy.data), expected, rtol=1e-4, atol=1e-6 * expected.max()
    )
