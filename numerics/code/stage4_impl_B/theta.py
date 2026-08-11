"""
Stage 4 -- Implementation B.  A_2 lattice theta sums, Convention M.

    Theta_c(T) = sum_{lambda in Lambda_{A2} + c} exp( 2 pi i Q(lambda) T ),   Q(x,y) = x^2 + x y + y^2

with the two conventions pinned by [ref] BEFORE anything is counted:
  * Q normalized to minimal non-zero lattice value 1;
  * the coset representative is c = (1/3, 1/3), Q_min = 1/3  (fixture note [A14]: the truncation is a
    box in the integer labels (m,n), so c = (1/3,1/3) and c = (2/3,2/3) truncate different tails --
    (1/3,1/3) is the pinned choice).

Truncation: (m,n) in [-R, R]^2 with R = 30 (fixture); D10 re-runs at R = 40.

Everything here is holomorphic in T.  No conjugation, no.real, no abs -- gate 6 of
[ref] is run over this module's source.
"""

from __future__ import annotations

import functools

import numpy as np

TWO_PI_I = 2j * np.pi


@functools.lru_cache(maxsize=8)
def _lattice(R: int, c0: float, c1: float):
    """Return (Q, ) for lambda = (m + c0, n + c1), (m,n) in [-R,R]^2, as a flat float array."""
    m = np.arange(-R, R + 1, dtype=float)
    X, Yv = np.meshgrid(m + c0, m + c1, indexing="ij")
    Q = X * X + X * Yv + Yv * Yv
    return Q.ravel()


C_ZERO = (0.0, 0.0)
C_NONZERO = (1.0 / 3.0, 1.0 / 3.0)


def theta(T: complex, coset, R: int = 30, order: int = 0) -> complex:
    """Theta_coset(T), or its `order`-th derivative d^n/dT^n."""
    Q = _lattice(R, coset[0], coset[1])
    e = np.exp(TWO_PI_I * Q * T)
    if order == 0:
        return complex(e.sum())
    return complex(((TWO_PI_I * Q) ** order * e).sum())


def theta_all(T: complex, R: int = 30):
    """Return (Th0, Thc, dTh0, dThc, ddTh0, ddThc) at one T -- one exp() pass per coset."""
    out = []
    for coset in (C_ZERO, C_NONZERO):
        Q = _lattice(R, coset[0], coset[1])
        e = np.exp(TWO_PI_I * Q * T)
        w = TWO_PI_I * Q
        out.append((complex(e.sum()), complex((w * e).sum()), complex((w * w * e).sum())))
    (t0, d0, dd0), (tc, dc, ddc) = out
    return t0, tc, d0, dc, dd0, ddc


def q_of(T: complex) -> complex:
    """q = exp(2 pi i T) -- the declared holomorphic object; F18 forbids a float epsilon."""
    return np.exp(TWO_PI_I * T)


def dedekind_eta(T: complex, nterm: int = 200) -> complex:
    """eta(T) = q^{1/24} prod_{n>=1} (1 - q^n), q = exp(2 pi i T).  Holomorphic; used only in Re f_a."""
    q = np.exp(TWO_PI_I * T)
    pr = 1.0 + 0j
    qn = 1.0 + 0j
    for _ in range(1, nterm + 1):
        qn = qn * q
        pr = pr * (1.0 - qn)
    return np.exp(TWO_PI_I * T / 24.0) * pr


def dlog_eta2(T: complex, nterm: int = 200) -> complex:
    """d/dT ln eta(T)^2 = 2 * eta'/eta, by term-by-term differentiation of the product form."""
    q = np.exp(TWO_PI_I * T)
    s = TWO_PI_I / 24.0
    qn = 1.0 + 0j
    for n in range(1, nterm + 1):
        qn = qn * q
        s += (-TWO_PI_I * n * qn) / (1.0 - qn)
    return 2.0 * s
