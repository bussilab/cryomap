"""Legacy torch-only implementation of the forward model, kept as a reference.

Known issues (fixed in `cryomap.density`):

- neighbor voxels are not bounds-checked: negative indices wrap around to the
  opposite face, indices past the end raise,
- element lookup uses `ag.types` (force-field types in most topologies),
- the scattering tables are read with the wrong convention (see
  `cryomap.scattering`).
"""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Number

import numpy as np
from MDAnalysis import AtomGroup

from cryomap.grids import Grid, GridParams
from cryomap.scattering import sf_coefficients

π = np.pi


def batched(*arrays, batch_size):
    n = len(arrays[0])
    for start in range(0, n, batch_size):
        yield tuple(a[start : start + batch_size] for a in arrays)


def get_fmod_param(ag: AtomGroup):
    tempfactors = ag.tempfactors if hasattr(ag, "tempfactors") else np.zeros(len(ag))
    A, B = sf_coefficients(ag.types)
    pref = A * (π / (B + tempfactors[:, None] / 4)) ** 1.5
    invs2 = 2 * π**2 / (B + tempfactors[:, None] / 4)
    return pref, invs2


def atomgroup_to_map(
    ag: AtomGroup,
    shape: tuple[int],
    delta: tuple[float] | float,
    origin: tuple[float] = (0, 0, 0),
    vox_indices: Sequence[int] | None = None,
    cutoff: float = 4.0,
    device: str = "cpu",
    chunk_size: int | None = None,
) -> Grid:
    import torch

    if isinstance(delta, Number):
        delta = (delta, delta, delta)

    if chunk_size is None:
        chunk_size = len(ag)

    delta = torch.tensor(delta, dtype=torch.float, device=device)  # (3,)
    origin = torch.tensor(origin, dtype=torch.float, device=device)  # (3,)
    grid = torch.zeros(shape, dtype=torch.float, device=device)  # (X, Y, Z)

    if vox_indices is not None:
        vox_indices = torch.tensor(vox_indices, dtype=torch.int64, device=device)

    a_xyz = torch.tensor(ag.positions, dtype=torch.float, device=device)  # (N, 3)
    if hasattr(ag, "occupancies"):
        a_occ = torch.tensor(ag.occupancies, dtype=torch.float, device=device)  # (N,)
    else:
        a_occ = torch.ones(len(ag), dtype=torch.float, device=device)  # (N,)
    a_pref, a_invs2 = get_fmod_param(ag)
    a_pref = torch.tensor(a_pref, dtype=torch.float, device=device)  # (N, 5)
    a_invs2 = torch.tensor(a_invs2, dtype=torch.float, device=device)  # (N, 5)

    # Cutoff -> box of offset indices
    oi, oj, ok = torch.ceil(cutoff / delta).to(torch.int)
    offsets = [torch.arange(-o, o + 1, device=device) for o in (oi, oj, ok)]
    offset_kernel = torch.cartesian_prod(*offsets)  # 3 * (Δ, 3)

    for _a_xyz, _a_occ, _a_pref, _a_invs2 in batched(
        a_xyz, a_occ, a_pref, a_invs2, batch_size=chunk_size
    ):
        a_ijk = torch.floor((_a_xyz - origin) / delta).to(torch.int)  # (N, 3)

        av_ijk = a_ijk[:, None] + offset_kernel[None, :]  # (N, Δ, 3)
        del a_ijk

        av_xyz = origin + av_ijk * delta  # (N, Δ, 3)

        av_d2 = torch.sum((av_xyz - _a_xyz[:, None]) ** 2, dim=-1)  # (N, Δ)
        del av_xyz

        av_dens = (
            (av_d2 <= cutoff**2)
            * torch.sum(
                _a_pref[:, None, :]
                * torch.exp(
                    -0.5 * _a_invs2[:, None, :] * av_d2[:, :, None]
                ),  # (N, Δ, 5)
                dim=-1,
            )
            * _a_occ[:, None]
        )  # (N, Δ)
        del av_d2

        av_i, av_j, av_k = av_ijk.moveaxis(-1, 0)
        grid.index_put_((av_i, av_j, av_k), av_dens, accumulate=True)

    # metadata = dict(info=f"Density map from {ag} at {ag.ts}") <- This takes ages

    # Adapted to the `cryomap.grids` classes (output only)
    params = GridParams(tuple(grid.shape), origin.cpu().numpy(), delta.cpu().numpy())
    if vox_indices is None:
        return Grid(grid.cpu().numpy(), params)
    else:
        data = grid.reshape(-1)[vox_indices].cpu().numpy()
        vox_indices = vox_indices.cpu().numpy()
        order = np.argsort(vox_indices)  # GridParams stores sorted indices
        return Grid(data[order], params.sparse(vox_indices[order]))
