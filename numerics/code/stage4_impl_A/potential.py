"""The assembled potential  V = V_F + V_D  over the 262 regime-O coordinates, with analytic gradient.

    V_F = e^K ( K^{I Jbar} D_I W conj(D_J W) - 3 |W|^2 ),   D_I W = d_I W + (d_I K) W

``[ref]`` Sec.9.4.  Reduced Planck units, ``M_s = 1`` unless ``U12`` closes.  The formula
presumes ``dbar W = 0`` (``[ref]`` ``F1``); gates 1 and 6 are run in ``gates.py``.

The 262 x 262 metric is inverted EXACTLY (SP-3 Sec.9.2 inversion rule, binding).

Analytic gradient.  With ``A_{i jbar} = K_{i jbar}``, ``F_I = D_I W``, ``p = A^{-1} F``:

    d_k V_F = K_k V_F + e^K [ d_k G - 3 (d_k W) conj(W) ],
    d_k G   = - conj(p)^T (d_k A) p  +  conj(W) F_k  +  conj(p)^T (d_k F),
    d_k F_I = W_{k I} + K_{k I} W + K_I W_k,

where the second term of ``d_k G`` used ``d_k conj(F_J) = K_{k Jbar} conj(W)`` and ``A p = F``.
The first term is supplied analytically by ``KahlerGeometry.dmetric_contract`` (third derivatives of
``K``, computed in closed form, contracted sparsely).  Verified against central differences.

FROZEN 2026-08-03 -- [ref](``[ref]``).  REFRESHED 2026-08-03 to
``[ref]`` addendum **A-7 -- contract v2 (W4)**, per A-7.8 item 1, as a
dated addendum with superseded wording quoted in place (``[ref]`` Sec.8.6).
Record: ``[ref]``.
"""

from __future__ import annotations

import numpy as np

from kahler import KahlerGeometry
from loaders import IDX_PHI0, IDX_S, IDX_T, N_COORDS, N_FIELDS
from superpotential import Superpotential
from vd import VD


class Potential:
    def __init__(self, kg: KahlerGeometry, W: Superpotential, vd: VD = None):
        self.kg = kg
        self.Wobj = W
        self.vd = vd

    # ------------------------------------------------------------------ V_F

    def pieces(self, S, T, Phi):
        kg, Wo = self.kg, self.Wobj
        K = kg.K(S, T, Phi)
        Kg = kg.K_grad(S, T, Phi)
        A = kg.metric(S, T, Phi)
        w = Wo.W(S, T, Phi)
        wg = Wo.grad(S, T, Phi)
        F = wg + Kg * w
        p = np.linalg.solve(A, F)
        G = float(np.real(np.vdot(F, p)))          # conj(F). A^{-1} F  == K^{I Jbar} F_I conj(F_J)
        eK = float(np.exp(K))
        VF = eK * (G - 3.0 * abs(w) ** 2)
        return dict(K=K, eK=eK, Kg=Kg, A=A, W=w, Wg=wg, F=F, p=p, G=G, V_F=VF)

    def V_F(self, S, T, Phi):
        return self.pieces(S, T, Phi)["V_F"]

    def V(self, S, T, Phi):
        v = self.V_F(S, T, Phi)
        if self.vd is not None:
            v = v + self.vd.V(S, T, Phi)
        return v

    # ------------------------------------------------------------------ gradient

    def grad_V_F(self, S, T, Phi, cache=None):
        c = self.pieces(S, T, Phi) if cache is None else cache
        kg, Wo = self.kg, self.Wobj
        A, F, p, Kg, w, wg = c["A"], c["F"], c["p"], c["Kg"], c["W"], c["Wg"]
        Hw = Wo.hess(S, T, Phi)
        Hk = kg.metric_holo(S, T, Phi)
        cp = np.conj(p)
        # - conj(p)^T (d_k A) p
        Ck = kg.dmetric_contract(S, T, Phi, p)
        # conj(p)^T d_k F
        t1 = Hw @ cp
        t2 = w * (Hk @ cp)
        t3 = np.dot(cp, Kg) * wg                       # (conj(p). K_I) * W_k
        dG = Ck + np.conj(w) * F + t1 + t2 + t3
        return Kg * c["V_F"] + c["eK"] * (dG - 3.0 * wg * np.conj(w))

    def grad(self, S, T, Phi):
        """dV/dz^k, length 262.  V is real, so dV/dzbar^k = conj(dV/dz^k)."""
        g = self.grad_V_F(S, T, Phi)
        if self.vd is not None:
            g = g + self.vd.grad(S, T, Phi)
        return g

    # ------------------------------------------------------------------ FD verification

    def grad_fd(self, S, T, Phi, h=1e-6, which=None, use_VD=True):
        """Central-difference gradient on selected coordinates, for verification only."""
        z0 = np.concatenate(([S], T, Phi)).astype(complex)

        def f(z):
            if use_VD and self.vd is not None:
                return self.V(z[0], z[1:4], z[4:])
            return self.V_F(z[0], z[1:4], z[4:])

        idx = range(N_COORDS) if which is None else which
        out = np.zeros(N_COORDS, dtype=complex)
        for k in idx:
            zp = z0.copy(); zp[k] += h
            zm = z0.copy(); zm[k] -= h
            dRe = (f(zp) - f(zm)) / (2 * h)
            zp = z0.copy(); zp[k] += 1j * h
            zm = z0.copy(); zm[k] -= 1j * h
            dIm = (f(zp) - f(zm)) / (2 * h)
            # V real: dV = 2 Re( dV/dz dz ) => dV/dRe z = 2 Re(d_k V), dV/dIm z = -2 Im(d_k V)
            out[k] = 0.5 * (dRe - 1j * dIm)
        return out
