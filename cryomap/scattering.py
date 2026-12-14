"""Atomic scattering factors and per-atom Gaussians of the forward model.

The density of an atom is the Fourier transform of its scattering factor in the
scattering vector S, with |S| = 2s = 1/d::

    f(s) = Σ a exp(-b |S|²/4)  ->  ρ(r) = Σ a (4π/b)^1.5 exp(-4π² r²/b)

B-factors enter through the Debye-Waller factor exp(-B s²), i.e. b -> b + B.
Each component is written as ``amplitude * exp(-inv_var * r**2 / 2)``, with two
conventions (`gaussian_params`):

- ``"itc"`` (default): the tables read as functions of s, as defined by the
  International Tables and used by cctbx/phenix (cctbx/xray/sampling_base.h)
  and gemmi::

      inv_var = 8π² / (b + B),  amplitude = a (4π / (b + B))^1.5

- ``"emmivox"``: the forward model of EMMIVox (Hoff et al., PLoS Comput. Biol.
  20, e1012180, 2024, Eq. 2; https://github.com/COSBlab/EMMIVox), which reads
  the tables as functions of |S| instead of s::

      inv_var = 2π² / (b + B/4),  amplitude = a (π / (b + B/4))^1.5

  The B-factor blurring and the integrals are the same, but the atoms are 2x
  wider (variances 4x larger) and their peaks 8x lower. With the coefficients
  of `sf_coefficients`, this reproduces EMMIVox's
  ``scripts/cryo-EM_validate.py`` (written by Massimiliano Bonomi); the paper
  itself uses the Peng et al. (1996) fit up to s = 6 Å⁻¹ instead of the ITC fit
  up to s = 2 Å⁻¹.
"""

from __future__ import annotations

import math
from numbers import Number

import gemmi
import numpy as np
from MDAnalysis import AtomGroup
from MDAnalysis.exceptions import NoDataError
from MDAnalysis.guesser.default_guesser import DefaultGuesser
from numpy.typing import ArrayLike

from cryomap.backends import backend_of

π = math.pi  # a Python float, so that it combines with any array backend


def get_elements(ag: AtomGroup) -> np.ndarray:
    """Upper-case element symbols of `ag`, guessed from the names if missing."""
    try:
        elements = np.asarray(ag.elements)
    except NoDataError:
        elements = None
    if elements is None or np.any(elements == ""):
        elements = DefaultGuesser(None).guess_types(atom_types=ag.names)
    return np.char.upper(np.asarray(elements, dtype=str))


def element(symbol: str) -> gemmi.Element:
    """gemmi element of `symbol`; raises `KeyError` for unknown symbols."""
    el = gemmi.Element(symbol)
    if el.atomic_number == 0:  # gemmi maps unknown symbols to 'X'
        raise KeyError(f"Unknown element {symbol!r}")
    return el


def sf_coefficients(elements: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients `a`, `b` of electron scattering factors f(s) = Σ a exp(-b s²).

    s = sin(θ)/λ (Å⁻¹), neutral atoms (ITC Vol. C Table 4.3.2.2, Peng 1996).
    Both have shape (*elements.shape, 5).
    """
    elements = np.asarray(elements)
    unique, inverse = np.unique(elements, return_inverse=True)
    coefs = np.array([(element(e).c4322.a, element(e).c4322.b) for e in unique])
    coefs = coefs.reshape(-1, 2, 5)[inverse.reshape(elements.shape)]
    return coefs[..., 0, :], coefs[..., 1, :]


CONVENTIONS = ("itc", "emmivox")


def gaussian_params(a, b, tempfactors=0.0, occupancies=1.0, *, convention="itc"):
    """Per-atom Gaussians ``amplitude * exp(-inv_var * r**2 / 2)``, each (N, 5).

    `a`, `b` are the coefficients (N, 5) of `sf_coefficients`, on any array
    backend; `tempfactors` (B-factors, Å²) and `occupancies` (scaling the
    amplitudes) are scalars or (N,) arrays, converted to the backend of `a`.
    Differentiable with torch and jax.

    `convention` is "itc" (International Tables, as in cctbx/phenix and gemmi)
    or "emmivox" (EMMIVox's forward model, with 2x wider atoms); see the module
    docstring.
    """
    B = _per_atom(tempfactors, a)
    occ = _per_atom(occupancies, a)
    if convention == "itc":
        b_total = b + B
        return occ * a * (4 * π / b_total) ** 1.5, 8 * π**2 / b_total
    if convention == "emmivox":
        b_total = b + B / 4
        return occ * a * (π / b_total) ** 1.5, 2 * π**2 / b_total
    raise ValueError(f"Unknown convention {convention!r}; choose from {CONVENTIONS}")


def _per_atom(x, a):
    if isinstance(x, Number):
        return x
    return backend_of(a).asarray(x, a.dtype)[..., None]


def _attribute(ag: AtomGroup, name: str, default: float) -> np.ndarray:
    try:
        return np.asarray(getattr(ag, name), dtype=float)
    except NoDataError:
        return np.full(len(ag), default)


def atom_gaussians(
    ag: AtomGroup, *, convention: str = "itc"
) -> tuple[np.ndarray, np.ndarray]:
    """`gaussian_params` from the elements, tempfactors and occupancies of `ag`."""
    return gaussian_params(
        *sf_coefficients(get_elements(ag)),
        _attribute(ag, "tempfactors", 0.0),
        _attribute(ag, "occupancies", 1.0),
        convention=convention,
    )
