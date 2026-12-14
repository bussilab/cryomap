from __future__ import annotations

import MDAnalysis as mda
import numpy as np
import pytest
from MDAnalysis.coordinates.memory import MemoryReader

from cryomap import GridParams


def pytest_addoption(parser):
    parser.addoption(
        "--validation",
        action="store_true",
        help="run the validation suite (downloads the EMMIVox scripts, needs the "
        "`validation` extra)",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--validation"):
        return
    skip = pytest.mark.skip(reason="validation test: run with --validation")
    for item in items:
        if "validation" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def params():
    # 12 Å anisotropic box
    return GridParams((24, 20, 22), delta=(0.5, 0.6, 0.55))


@pytest.fixture
def universe():
    # 30 atoms (some hydrogens, some close to the faces of the box), 3 frames
    rng = np.random.default_rng(0)
    n_atoms, n_frames = 30, 3
    u = mda.Universe.empty(n_atoms, trajectory=True)
    u.add_TopologyAttr("elements", rng.choice(["C", "C", "N", "O", "S", "H"], n_atoms))
    u.add_TopologyAttr("tempfactors", rng.uniform(5, 40, n_atoms))
    u.add_TopologyAttr("occupancies", rng.uniform(0.5, 1, n_atoms))
    coords = rng.uniform(0.5, 11.5, (n_frames, n_atoms, 3)).astype(np.float32)
    u.load_new(coords, format=MemoryReader)
    return u
