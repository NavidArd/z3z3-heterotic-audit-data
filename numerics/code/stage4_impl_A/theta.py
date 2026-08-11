"""A_2 lattice theta sums -- the worldsheet-instanton dressing of the Yukawas.

``[ref]`` Sec.F.1 (frozen), restated in ``[ref]`` Sec.3.1:

    Theta_c(T) = sum_{lambda in Lambda_{A2} + c} exp( 2 pi i Q(lambda) T ),
    Q(x, y)    = x^2 + x y + y^2.

Convention M (``[ref]`` Sec.1.1, Sec.4.1 branch rule): the exponential is ``exp(2 pi i * Q * T)``
with ``Q`` real and positive, so ``|Theta|`` is axion-independent (period 1) and volume-suppressed.
The dropped ``i`` of ``[ref]`` Sec.5.19 is unwriteable here: there is no real exponential of ``T``
anywhere in this module.

Truncation: the box ``(m, n) in [-R, R]^2`` in the INTEGER labels.  Per SP-3 Sec.10.1 ``[A14]`` the
coset representative is pinned to ``c = (1/3, 1/3)`` -- ``c`` and ``-c`` are the same class but
truncate different tails of a box in ``(m, n)``.

FROZEN 2026-08-03 -- [ref](``[ref]``).  REFRESHED 2026-08-03 to
``[ref]`` addendum **A-7 -- contract v2 (W4)**, per A-7.8 item 1, as a
dated addendum with superseded wording quoted in place (``[ref]`` Sec.8.6).
Record: ``[ref]``.
"""

from __future__ import annotations

import numpy as np

COSET_C = (1.0 / 3.0, 1.0 / 3.0)     # [A14] -- pinned representative
DEFAULT_R = 30                       # SP-3 test fixture F-A
_LATTICE_CACHE: dict = {}
_THETA_CACHE: dict = {}


def _Q_table(c, R):
    """Q(lambda) over the box, as a flat float array."""
    key = (c, R)
    if key not in _LATTICE_CACHE:
        g = np.arange(-R, R + 1, dtype=float)
        m, n = np.meshgrid(g, g, indexing="ij")
        x = m + c[0]
        y = n + c[1]
        _LATTICE_CACHE[key] = (x * x + x * y + y * y).ravel()
    return _LATTICE_CACHE[key]


def theta(T: complex, c=(0.0, 0.0), R: int = DEFAULT_R, order: int = 0) -> complex:
    """``Theta_c(T)`` and its T-derivatives.

    ``order = 0, 1, 2`` returns ``Theta``, ``dTheta/dT``, ``d^2Theta/dT^2``:

        d^k Theta_c / dT^k = sum_lambda (2 pi i Q)^k exp(2 pi i Q T).
    """
    key = (complex(T), c, R, order)
    hit = _THETA_CACHE.get(key)
    if hit is not None:
        return hit
    Q = _Q_table(c, R)
    val = np.exp(2j * np.pi * Q * T)
    if order:
        val = val * (2j * np.pi * Q) ** order
    out = complex(val.sum())
    _THETA_CACHE[key] = out
    return out


def theta0(T, R=DEFAULT_R, order=0):
    return theta(T, (0.0, 0.0), R, order)


def thetac(T, R=DEFAULT_R, order=0):
    return theta(T, COSET_C, R, order)


def q_of(T: complex) -> complex:
    """``q = exp(2 pi i T)``; ``eps = |q|^{1/3}`` (identity).  F18: never a float."""
    return np.exp(2j * np.pi * T)


def eps_of(T: complex) -> float:
    return abs(q_of(T)) ** (1.0 / 3.0)


def clear_cache():
    _THETA_CACHE.clear()
