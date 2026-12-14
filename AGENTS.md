# AGENTS.md

cryomap: forward models of cryo-EM maps from atomic structures and MD
trajectories (MDAnalysis), with numpy, torch, jax or cupy as array backends.

## Commands

```bash
uv sync --extra test                     # dev environment (.venv)
uv run pytest -n 2                       # regular tests
uvx ruff check && uvx ruff format --check
```

Validation suite (compares with the EMMIVox scripts, downloaded at a pinned
commit, and with `cryomap.legacy`): `uv sync --extra test --extra validation`,
then `uv run pytest --validation`. Details and environment variables are in
CONTRIBUTING.md. If torch fails with "no kernel image is available", the GPU is
too old for the installed torch build: run with `CUDA_VISIBLE_DEVICES=` or
install a torch build for an older CUDA version.

## Layout

- `grids/`: `GridParams` (geometry, optional sparse `voxel_indices`), `Grid`,
  `GridEnsemble`, I/O (`read_mrc`, …), `metrics`, `interpolate`.
- `density.py`: `gaussian_density`, `ForwardModel`, `voxel_neighbors`.
- `scattering.py`: scattering factors and per-atom Gaussians; the "itc" and
  "emmivox" conventions are explained in its docstring.
- `masks.py`: numpy boolean masks (`within`, `above`, `dilate`, `erode`,
  `molecular`).
- `analysis/forward.py`: `ForwardDensity` (MDAnalysis `AnalysisBase`);
  `transformations.py`: trajectory transformations used with it.
- `backends.py`: array-API backend helpers (`get_backend`, `to_numpy`, …).
- `legacy/`: old torch implementation, kept only as a reference for tests.

Units are Å and Å². Grids are indexed (i, j, k) along (x, y, z), with flat
indices in C order.

## Conventions

- **Reuse before writing.** Look for an existing helper (`masks.dilate`/`within`,
  `density.voxel_neighbors`, `backends`, …) before adding new numpy or scipy code.
- **Follow MDAnalysis idioms.** Options are plain keyword arguments, not
  config/strategy objects. Periodic boundaries are handled by trajectory
  transformations; analyses take positions as given. Prefer MDAnalysis library
  functions in a Python loop over custom vectorized versions unless profiling
  shows a bottleneck. Extend existing calls rather than adding opaque new methods.
- **Stay backend-agnostic.** Core code in `density.py`, `scattering.py` and
  `grids/` goes through the array API (`backend_of`, `get_backend`), not numpy
  directly, and stays differentiable with torch and jax.
- **Keep optimizers out of the core classes.** Gradient-based fits (B-factors,
  ensemble weights) are planned for a future `optimize.py`. `ForwardModel` and
  `GridEnsemble` have no optimizer-specific logic.
- **Docstrings are short.** One-line summary, plus a few lines for conventions,
  units or array shapes; arguments are named inline in backticks. No numpydoc
  Parameters/Returns sections. Private helpers use `#` comments.
- **Tests are few and high level.** Sanity checks against independent references
  (brute force, gemmi, finite differences, external scripts), not one unit test
  per function. Extend an existing test before adding a new one. Tests that need
  network or external code belong in `cryomap/tests/validation/`.
- **Style.** Ruff, line length 88, Python ≥ 3.11. Ruff requires
  `from __future__ import annotations` in every module.
