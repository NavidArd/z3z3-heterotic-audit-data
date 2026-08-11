"""
Stage 5 -- Implementation B.  The FULL ANALYTIC HESSIAN of  V = V_F + V_D  over the regime-O
chiral patch, in Convention M.

SCOPE / DIMENSION STATEMENT (read this first).
    The regime-O patch is 262 CHIRAL (complex) coordinates -- SP-1 Sec.7.2, sp3 Sec.9.1:
        0 = S;  1,2,3 = T_1,T_2,T_3;  4..261 = F_1..F_258.
    As a REAL manifold that is 524 real dimensions.  This module emits the Hessian in the
    standard complex packaging

        A_{IJ}  = d^2 V / dz^I dz^J        (262 x 262, COMPLEX SYMMETRIC)
        B_{IJb} = d^2 V / dz^I dzbar^J     (262 x 262, HERMITIAN)

    and the assembled real 524 x 524 Hessian in the basis  (Re z^0..Re z^261, Im z^0..Im z^261).
    Both are exact analytic derivatives -- no finite differencing anywhere in the evaluation path.

THIS MODULE ADDS NOTHING TO THE FROZEN STAGE-4 TREE.
    `potential.py`, `theta.py`, `frozen_inputs.py`, `checks.py`, `run_implB.py` are the frozen
    contract-v2 evaluator (sp3 sha256(16) = 3f69014d59c5db8e) and are NOT modified, not even by a
    comment.  Everything new lives here and in `run_hessB.py`.  The third theta derivative and the
    second eta log-derivative that the Hessian needs are re-derived here from the SAME lattice sum
    and the SAME product form the frozen module uses, and are cross-checked against it.

----------------------------------------------------------------------------------------------
THE STRUCTURAL FACT THIS IMPLEMENTATION IS BUILT ON
----------------------------------------------------------------------------------------------
Every non-holomorphic object in the model -- K, the D-terms, Re f_a -- is a function of only

    v = (y_S, y_1, y_2, y_3),   y_S = 2 Im S,  y_a = 2 Im T_a          (4 real variables)
    rho_I = |Phi_I|^2                                                   (258 real variables)
    Re ln eta(T_j)                                                      (pluriharmonic)

and both K and every D-term are **LINEAR in rho**:

    K   = k(v)          + sum_I  1      * Z_I(v) rho_I
    D_r = kappa_r(v)    + sum_I  c^r_I  * Z_I(v) rho_I

Consequences used throughout (each one is a theorem about this K, not an approximation):

  (1) d/dz^A = -i d/dv_A and d/dzbar^A = +i d/dv_A for A in {S,T_1,T_2,T_3}.  So an arbitrary
      mixed derivative in the moduli block is a REAL v-derivative times a power of (-+ i).
  (2) Linearity in rho means AT MOST ONE holomorphic Phi-derivative and AT MOST ONE
      antiholomorphic Phi-derivative can act before the object dies.  Every K-derivative tensor
      is therefore sparse in the 258 matter directions -- 4th derivatives never need a
      258 x 258 x 258 x 258 array, and none is ever formed.
  (3) Re f_a is pluriharmonic (a real part of a holomorphic function), so d d-bar Re f_a = 0
      IDENTICALLY.  The threshold sector contributes to A but not to the mixed block.

The derivative rule implied by (1)+(2), used verbatim below for K and for each D_r
(p holomorphic indices, q antiholomorphic indices, H = h(v) + sum_I c_I Z_I(v) rho_I):

    #holo-Phi >= 2  or  #antiholo-Phi >= 2                 ->  0
    (0,0)                                                  ->  (-i)^p (+i)^q  d_v^{p+q} H
    (1,0) on Phi_L                                         ->  (-i)^{p-1}(+i)^q  c_L d_v^{p-1+q} Z_L * conj(Phi_L)
    (0,1) on Phi_L                                         ->  (-i)^p (+i)^{q-1} c_L d_v^{p+q-1} Z_L * Phi_L
    (1,1) on Phi_L, Phi_M                                  ->  delta_LM (-i)^{p-1}(+i)^{q-1} c_L d_v^{p+q-2} Z_L

CONVENTION DECLARATION [ref] clause (i) -- stated ONCE, here, and verified against a
known invariant before any count is reported).  Holomorphic index = unbarred = first slot.  A is
the pure-holomorphic block d_I d_J, B is the mixed block d_I d_Jbar with the BARRED index second.
K_{IJb} := d_I d_Jb K is the Kahler metric with row = holomorphic.  The invariant this convention
is checked against, before the Hessian is reported, is the frozen Stage-4 v2 record at P1:
K_{IJb} must come out positive definite with min eig 0.062175518946627574 and spectrum
{0.0621755189466 x 66, 0.0631654547459 x 1, 0.2493501933960 x 195} -- 66 + 1 + 195 = 262.
`HessianB.selfcheck_level2` re-derives K, K_I, K_{IJb} and K_{IJ} from this module's OWN jets and
compares them to the frozen evaluator's independently-coded versions; a convention slip shows up
there before it can reach a spectrum.

----------------------------------------------------------------------------------------------
COST MODEL
----------------------------------------------------------------------------------------------
All pairwise assembly is a fixed, small number of dense 262 x 262 x 262 matrix products (about
1.8e7 flops each) plus O(258 * 16) sparse work.  Nothing in the evaluation scales like 262^4 and
no object larger than 262 x 262 complex (0.55 MB) is ever allocated.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from frozen_inputs import IDX_PHI0, N_COORD, N_FIELDS
from potential import (EIGHT_PI2, ROW_NA_0, ROW_U1_0, _NA_FACTORS, Eval, Model, Point)
from theta import TWO_PI_I, _lattice

# ==============================================================================================
# 0.  holomorphic special functions to one order beyond the frozen module
# ==============================================================================================


def theta_all3(T: complex, R: int = 30):
    """(Th0, Thc, d0, dc, dd0, ddc, ddd0, dddc) at one T -- one exp() pass per coset.

    Identical lattice, identical Q, identical q = e^{2 pi i T} as `theta.theta_all`; this simply
    carries the third derivative the Hessian needs.  HOLOMORPHIC: no conjugation appears.
    """
    from theta import C_NONZERO, C_ZERO
    out = []
    for coset in (C_ZERO, C_NONZERO):
        Q = _lattice(R, coset[0], coset[1])
        e = np.exp(TWO_PI_I * Q * T)
        w = TWO_PI_I * Q
        w2 = w * w
        out.append((complex(e.sum()), complex((w * e).sum()),
                    complex((w2 * e).sum()), complex((w2 * w * e).sum())))
    (t0, d0, dd0, ddd0), (tc, dc, ddc, dddc) = out
    return t0, tc, d0, dc, dd0, ddc, ddd0, dddc


def dlog_eta_1(T: complex, nterm: int = 200) -> complex:
    """d/dT ln eta(T)  =  eta'/eta.  Exactly half the frozen `dlog_eta2`, same product form."""
    q = np.exp(TWO_PI_I * T)
    s = TWO_PI_I / 24.0
    qn = 1.0 + 0j
    for n in range(1, nterm + 1):
        qn = qn * q
        s += (-TWO_PI_I * n * qn) / (1.0 - qn)
    return s


def dlog_eta_2(T: complex, nterm: int = 200) -> complex:
    """d^2/dT^2 ln eta(T).

    From the same product form:  d/dT [ -2 pi i n q^n / (1 - q^n) ] = 4 pi^2 n^2 q^n / (1-q^n)^2.
    """
    q = np.exp(TWO_PI_I * T)
    s = 0.0 + 0j
    qn = 1.0 + 0j
    for n in range(1, nterm + 1):
        qn = qn * q
        s += (4.0 * np.pi ** 2) * (n ** 2) * qn / (1.0 - qn) ** 2
    return s


# ==============================================================================================
# 1.  the v-jet engine:  exact derivatives of K and of the D-terms in the 4 real moduli variables
# ==============================================================================================


def _log_jets(Y, Y1, Y2, Y3, Y4):
    """Derivatives of L = ln Y up to 4th order, given the derivatives of Y.  Exact Faa di Bruno."""
    iY = 1.0 / Y
    L1 = Y1 * iY
    L2 = Y2 * iY - np.einsum("i,j->ij", Y1, Y1) * iY ** 2
    L3 = (Y3 * iY
          - (np.einsum("ij,k->ijk", Y2, Y1) + np.einsum("ik,j->ijk", Y2, Y1)
             + np.einsum("jk,i->ijk", Y2, Y1)) * iY ** 2
          + 2.0 * np.einsum("i,j,k->ijk", Y1, Y1, Y1) * iY ** 3)
    L4 = (Y4 * iY
          - (np.einsum("ijk,l->ijkl", Y3, Y1) + np.einsum("ijl,k->ijkl", Y3, Y1)
             + np.einsum("ikl,j->ijkl", Y3, Y1) + np.einsum("jkl,i->ijkl", Y3, Y1)) * iY ** 2
          - (np.einsum("ij,kl->ijkl", Y2, Y2) + np.einsum("ik,jl->ijkl", Y2, Y2)
             + np.einsum("il,jk->ijkl", Y2, Y2)) * iY ** 2
          + 2.0 * (np.einsum("ij,k,l->ijkl", Y2, Y1, Y1) + np.einsum("ik,j,l->ijkl", Y2, Y1, Y1)
                   + np.einsum("il,j,k->ijkl", Y2, Y1, Y1)
                   + np.einsum("jk,i,l->ijkl", Y2, Y1, Y1)
                   + np.einsum("jl,i,k->ijkl", Y2, Y1, Y1)
                   + np.einsum("kl,i,j->ijkl", Y2, Y1, Y1)) * iY ** 3
          - 6.0 * np.einsum("i,j,k,l->ijkl", Y1, Y1, Y1, Y1) * iY ** 4)
    return L1, L2, L3, L4


def _z_jets(Z, n, y):
    """Exact v-derivatives of Z_I(v) = prod_a y_a^{n_I^(a)}.

    Returns (Zv1, Zv2, Zv3) with shapes (258,4), (258,4,4), (258,4,4,4), plus a callable for the
    rho-contracted 4th derivative.  v-index 0 is y_S, on which Z does not depend at all.
    """
    N = Z.shape[0]

    def block(order):
        out = np.zeros((N,) + (4,) * order)
        for idx in itertools.product(range(4), repeat=order):
            if 0 in idx:
                continue                      # Z is independent of y_S
            cnt = [0, 0, 0]
            for t in idx:
                cnt[t - 1] += 1
            val = Z.copy()
            for a in range(3):
                m = cnt[a]
                if m == 0:
                    continue
                ff = np.ones(N)
                for r in range(m):
                    ff = ff * (n[:, a] - r)
                val = val * ff / (y[a] ** m)
            out[(slice(None),) + idx] = val
        return out

    return block(1), block(2), block(3), block


@dataclass
class VJets:
    """Everything the Hessian needs about the non-holomorphic sector at one point."""
    y_S: float
    y: np.ndarray             # (3,)
    Y: float
    Z: np.ndarray             # (258,)
    rho: np.ndarray           # (258,)
    Yv1: np.ndarray           # (4,)
    Yv2: np.ndarray
    Kv1: np.ndarray           # (4,)     v-derivatives of the FULL K (k + sum Z rho)
    Kv2: np.ndarray           # (4,4)
    Kv3: np.ndarray           # (4,4,4)
    Kv4: np.ndarray           # (4,4,4,4)
    Zv1: np.ndarray           # (258,4)
    Zv2: np.ndarray           # (258,4,4)
    Zv3: np.ndarray           # (258,4,4,4)
    invY1: np.ndarray         # (4,)     v-derivatives of 1/Y  (the kappa_FI sector)
    invY2: np.ndarray         # (4,4)


def kahler_jets(model: Model, pt: Point) -> VJets:
    """Exact v-jets of K to 4th order.  No finite differences, no truncation."""
    d = model.p.delta_GS
    y_S = 2.0 * pt.S.imag
    y = 2.0 * pt.T.imag
    ln_y = np.log(y)
    Y = y_S + (1.0 / EIGHT_PI2) * float(np.dot(d, ln_y))
    Z = np.exp(model.n @ ln_y)
    rho = np.abs(pt.Phi) ** 2

    # ---- Y is SEPARABLE: Y = y_S + sum_a g_a(y_a).  All derivatives of order >= 2 are diagonal.
    Y1 = np.zeros(4)
    Y1[0] = 1.0
    Y2 = np.zeros((4, 4))
    Y3 = np.zeros((4, 4, 4))
    Y4 = np.zeros((4, 4, 4, 4))
    for a in range(3):
        i = 1 + a
        Y1[i] = d[a] / (EIGHT_PI2 * y[a])
        Y2[i, i] = -d[a] / (EIGHT_PI2 * y[a] ** 2)
        Y3[i, i, i] = 2.0 * d[a] / (EIGHT_PI2 * y[a] ** 3)
        Y4[i, i, i, i] = -6.0 * d[a] / (EIGHT_PI2 * y[a] ** 4)

    L1, L2, L3, L4 = _log_jets(Y, Y1, Y2, Y3, Y4)

    # ---- k(v) = -ln Y - sum_a ln y_a
    kv1, kv2, kv3, kv4 = -L1, -L2, -L3, -L4
    for a in range(3):
        i = 1 + a
        kv1[i] += -1.0 / y[a]
        kv2[i, i] += 1.0 / y[a] ** 2
        kv3[i, i, i] += -2.0 / y[a] ** 3
        kv4[i, i, i, i] += 6.0 / y[a] ** 4

    Zv1, Zv2, Zv3, zblock = _z_jets(Z, model.n, y)
    Zv4 = zblock(4)

    Kv1 = kv1 + np.einsum("Li,L->i", Zv1, rho)
    Kv2 = kv2 + np.einsum("Lij,L->ij", Zv2, rho)
    Kv3 = kv3 + np.einsum("Lijk,L->ijk", Zv3, rho)
    Kv4 = kv4 + np.einsum("Lijkl,L->ijkl", Zv4, rho)

    invY1 = -Y1 / Y ** 2
    invY2 = -Y2 / Y ** 2 + 2.0 * np.einsum("i,j->ij", Y1, Y1) / Y ** 3

    return VJets(y_S=y_S, y=y, Y=Y, Z=Z, rho=rho, Yv1=Y1, Yv2=Y2,
                 Kv1=Kv1, Kv2=Kv2, Kv3=Kv3, Kv4=Kv4, Zv1=Zv1, Zv2=Zv2, Zv3=Zv3,
                 invY1=invY1, invY2=invY2)


# ==============================================================================================
# 2.  realification
# ==============================================================================================

def realify(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Assemble the real 524 x 524 second-derivative matrix in the basis (Re z, Im z).

    With  A_{IJ} = d_I d_J V  and  B_{IJb} = d_I d_Jb V  and V real:
        d_xI d_xJ V = 2 Re A + 2 Re B
        d_yI d_yJ V = -2 Re A + 2 Re B
        d_xI d_yJ V = -2 Im A + 2 Im B          (and d_y d_x = transpose of that)
    The SAME routine realifies the Kahler metric via realify(0, K_{IJb}) -- which is exactly the
    sigma-model metric  ds^2 = 2 K_{IJb} dz^I dzbar^J  in these real coordinates.  Using one
    routine for both is deliberate: it makes a relative-sign slip between the Hessian and the
    metric impossible.
    """
    ReA, ImA, ReB, ImB = A.real, A.imag, B.real, B.imag
    Hxx = 2.0 * ReA + 2.0 * ReB
    Hyy = -2.0 * ReA + 2.0 * ReB
    Hxy = -2.0 * ImA + 2.0 * ImB
    n = A.shape[0]
    out = np.empty((2 * n, 2 * n))
    out[:n, :n] = Hxx
    out[n:, n:] = Hyy
    out[:n, n:] = Hxy
    out[n:, :n] = Hxy.T
    return out


# ==============================================================================================
# 3.  the Hessian
# ==============================================================================================


@dataclass
class HessEval:
    A: np.ndarray             # (262,262) d_I d_J V          complex symmetric
    B: np.ndarray             # (262,262) d_I d_Jb V         Hermitian
    A_F: np.ndarray
    B_F: np.ndarray
    A_D: np.ndarray
    B_D: np.ndarray
    H_real: np.ndarray        # (524,524) raw real Hessian
    g_real: np.ndarray        # (524,524) sigma-model metric, realify(0, K_{IJb})
    sym_residual: float       # ||A - A^T|| / ||A||
    herm_residual: float      # ||B - B^dag|| / ||B||
    domain: dict


class HessianB:
    """Analytic Hessian of V = V_F + V_D, built on Implementation B's frozen v2 evaluator."""

    def __init__(self, model: Model, theta_R: int | None = None):
        self.m = model
        self.R = model.p.theta_R if theta_R is None else theta_R
        # the 16 D-term rows: 8 U(1) + (3+2+2+1) non-abelian Cartan directions.
        rows_c, rows_g, rows_kappa = [], [], []
        for mm in range(8):
            rows_c.append(model.q[:, mm])
            rows_g.append(ROW_U1_0 + mm)
            rows_kappa.append(mm == 0)                 # a = X is the first U(1)
        for A, fac in enumerate(_NA_FACTORS):
            for al in range(model.na_ncartan[A]):
                rows_c.append(model.na_cartan[A, :, al])
                rows_g.append(ROW_NA_0 + A)
                rows_kappa.append(False)
        self.row_c = np.array(rows_c)                  # (16,258)
        self.row_g = np.array(rows_g)                  # (16,)  index into the 12 binding rows
        self.row_kappa = np.array(rows_kappa)          # (16,)  carries kappa_FI
        self.n_rows = len(rows_g)

    # ------------------------------------------------------------------ level-2 self check
    def selfcheck_level2(self, ev: Eval, J: VJets) -> dict:
        """Re-derive K, K_I, K_{IJb}, K_{IJ} from THIS module's jets and compare to the frozen
        evaluator's independently-coded versions.  Convention gate [ref] (i))."""
        Kg, M, Hk = self._level2(ev.point, J)

        def rel(a, b):
            den = max(np.max(np.abs(b)), 1e-300)
            return float(np.max(np.abs(a - b)) / den)
        return dict(K_grad=rel(Kg, ev.K_grad), K_metric=rel(M, ev.K_metric),
                    K_hess=rel(Hk, ev.K_hess))

    def _level2(self, pt: Point, J: VJets):
        """K_I, K_{IJb}, K_{IJ} from the jets (used for the self-check and internally)."""
        Z, Phi = J.Z, pt.Phi
        Kg = np.zeros(N_COORD, dtype=complex)
        Kg[:4] = -1j * J.Kv1
        Kg[IDX_PHI0:] = Z * np.conj(Phi)

        M = np.zeros((N_COORD, N_COORD), dtype=complex)
        M[:4, :4] = J.Kv2
        M[:4, IDX_PHI0:] = -1j * (J.Zv1 * Phi[:, None]).T
        M[IDX_PHI0:, :4] = 1j * (J.Zv1 * np.conj(Phi)[:, None])
        M[IDX_PHI0:, IDX_PHI0:] = np.diag(Z.astype(complex))

        Hk = np.zeros((N_COORD, N_COORD), dtype=complex)
        Hk[:4, :4] = -J.Kv2
        Hk[:4, IDX_PHI0:] = -1j * (J.Zv1 * np.conj(Phi)[:, None]).T
        Hk[IDX_PHI0:, :4] = -1j * (J.Zv1 * np.conj(Phi)[:, None])
        return Kg, M, Hk

    # ------------------------------------------------------------------ W-sector 3rd derivatives
    def _plane_jets(self, T):
        """Per plane a and factor kind (Theta_0 / Theta_c / const), the value and d/dT up to 3."""
        f = np.zeros((4, 3, 3), dtype=complex)     # [order, plane, kind]
        for a in range(3):
            t0, tc, d0, dc, dd0, ddc, ddd0, dddc = theta_all3(T[a], R=self.R)
            f[0, a] = (t0, tc, 1.0 + 0j)
            f[1, a] = (d0, dc, 0.0 + 0j)
            f[2, a] = (dd0, ddc, 0.0 + 0j)
            f[3, a] = (ddd0, dddc, 0.0 + 0j)
        return f

    def _Yprod(self, f, kind, counts):
        """prod_p  d^{counts[p]}/dT_p^{counts[p]} (plane factor p)  for every live term."""
        out = np.ones(kind.shape[0], dtype=complex)
        for p in range(3):
            out = out * f[counts[p], p, kind[:, p]]
        return out

    def _W_third_contracted(self, pt: Point, cu: np.ndarray, f):
        """Wc3[A,B] = sum_I conj(u_I) W_{I A B}, the full 262x262 contraction of the THIRD
        holomorphic derivative of W.  The rank-3 tensor is never formed.

        HOLOMORPHIC BLOCK -- W's derivatives are defined here and carry no conjugation; `cu` is a
        contraction vector supplied from outside, exactly as `checks.py` gate 6 permits.
        """
        m = self.m
        kind, legs, Nt = m.kind, m.leg_idx, m.p.N_t
        nt = kind.shape[0]
        Phi = pt.Phi
        cuv, cuf = cu[:4], cu[IDX_PHI0:]

        cnt = lambda *ax: tuple(sum(1 for x in ax if x == p) for p in range(3))  # noqa: E731
        Yv = self._Yprod(f, kind, (0, 0, 0))
        dY = np.stack([self._Yprod(f, kind, cnt(a)) for a in range(3)], axis=1)
        ddY = np.zeros((nt, 3, 3), dtype=complex)
        dddY = np.zeros((nt, 3, 3, 3), dtype=complex)
        for a in range(3):
            for b in range(3):
                ddY[:, a, b] = self._Yprod(f, kind, cnt(a, b))
                for c in range(3):
                    dddY[:, a, b, c] = self._Yprod(f, kind, cnt(a, b, c))

        L = [legs[:, k] for k in range(3)]
        p0, p1, p2 = Phi[L[0]], Phi[L[1]], Phi[L[2]]
        P = p0 * p1 * p2
        pair = np.stack([p1 * p2, p0 * p2, p0 * p1], axis=1)        # d P / d Phi_{l_k}
        s0 = sum(cuf[L[k]] * pair[:, k] for k in range(3))          # sum_I conj(u_I) dP/dPhi_I

        out = np.zeros((N_COORD, N_COORD), dtype=complex)

        # ---- (T_a, T_b):  I = Phi  and  I = T_c
        out[1:4, 1:4] += np.einsum("t,tab->ab", Nt * s0, ddY)
        out[1:4, 1:4] += np.einsum("t,tcab,c->ab", Nt * P, dddY, cuv[1:4])

        # ---- (T_a, Phi_m) block.  Built once as (3,258) and written to BOTH off-diagonal blocks.
        TP = np.zeros((3, N_FIELDS), dtype=complex)
        slot_pairs = [(0, 1, 2), (0, 2, 1), (1, 2, 0)]
        for a in range(3):
            # (i) I = T_c :  N * ddY[c,a] * dP/dPhi_m
            co = Nt * np.einsum("tc,c->t", ddY[:, :, a], cuv[1:4])
            for k in range(3):
                np.add.at(TP[a], L[k], co * pair[:, k])
            # (ii) I = Phi_n : N * dY[a] * sum_n conj(u_n) d^2 P / dPhi_n dPhi_m
            co = Nt * dY[:, a]
            for (i, j, k) in slot_pairs:
                np.add.at(TP[a], L[j], co * cuf[L[i]] * Phi[L[k]])
                np.add.at(TP[a], L[i], co * cuf[L[j]] * Phi[L[k]])
        out[1:4, IDX_PHI0:] += TP
        out[IDX_PHI0:, 1:4] += TP.T

        # ---- (Phi_m, Phi_n) block
        PP = np.zeros((N_FIELDS, N_FIELDS), dtype=complex)
        #    (i) I = T_c : N * dY[c] * d^2 P / dPhi_m dPhi_n
        co = Nt * np.einsum("tc,c->t", dY, cuv[1:4])
        for (i, j, k) in slot_pairs:
            np.add.at(PP, (L[i], L[j]), co * Phi[L[k]])
            np.add.at(PP, (L[j], L[i]), co * Phi[L[k]])
        #    (ii) I = Phi_p : N * Y * sum_p conj(u_p) d^3 P / dPhi_p dPhi_m dPhi_n
        co = Nt * Yv
        for perm in itertools.permutations(range(3)):
            np.add.at(PP, (L[perm[1]], L[perm[2]]), co * cuf[L[perm[0]]])
        out[IDX_PHI0:, IDX_PHI0:] += PP
        return out

    # ------------------------------------------------------------------ K-sector 3rd / 4th
    def _K_third_objects(self, pt: Point, J: VJets, u: np.ndarray):
        """Wcols[:,A] = R^A u,  Acols[:,A] = (R^A)^T conj(u),  Kc3[A,B] = sum_I conj(u_I) K_{IAB}

        with R^A_{IJ} = d_A d_I d_Jb K.  All three follow from the (p,q) rule in the header.
        """
        Phi, Phib = pt.Phi, np.conj(pt.Phi)
        Zv1, Zv2, Kv3 = J.Zv1, J.Zv2, J.Kv3
        uv, uf = u[:4], u[IDX_PHI0:]
        cuv, cuf = np.conj(uv), np.conj(uf)

        # ---------- Wcols = R^A u
        Wc = np.zeros((N_COORD, N_COORD), dtype=complex)
        Wc[:4, :4] = (-1j * np.einsum("ijk,k->ij", Kv3, uv)
                      - np.einsum("Lij,L->ij", Zv2, Phi * uf))
        blk = (np.einsum("Lik,k->Li", Zv2, uv) * Phib[:, None]
               - 1j * Zv1 * uf[:, None])                                   # (258,4)
        Wc[IDX_PHI0:, :4] = blk
        Wc[:4, IDX_PHI0:] = blk.T                                          # R^A symmetric in A,I

        # ---------- Acols = (R^A)^T conj(u)
        Ac = np.zeros((N_COORD, N_COORD), dtype=complex)
        Ac[:4, :4] = (-1j * np.einsum("ijk,k->ij", Kv3, cuv)
                      + np.einsum("Lij,L->ij", Zv2, Phib * cuf))
        # A = i (column), I = Phi_L (row)
        Ac[IDX_PHI0:, :4] = (-np.einsum("Lik,k->Li", Zv2, cuv) * Phi[:, None]
                             - 1j * Zv1 * cuf[:, None])
        # A = Phi_N (column), I = j (row)
        Ac[:4, IDX_PHI0:] = (np.einsum("Lkj,k->Lj", Zv2, cuv) * Phib[:, None]).T
        # A = Phi_N (column), I = Phi_L (row): diagonal
        np.fill_diagonal(Ac[IDX_PHI0:, IDX_PHI0:], -1j * (Zv1 @ cuv))

        # ---------- Kc3
        Kc3 = np.zeros((N_COORD, N_COORD), dtype=complex)
        Kc3[:4, :4] = (1j * np.einsum("ijk,k->ij", Kv3, cuv)
                       - np.einsum("Lij,L->ij", Zv2, Phib * cuf))
        tb = -(np.einsum("Lik,k->Li", Zv2, cuv) * Phib[:, None])           # (258,4)
        Kc3[:4, IDX_PHI0:] = tb.T
        Kc3[IDX_PHI0:, :4] = tb
        return Wc, Ac, Kc3

    def _K_fourth_contractions(self, pt: Point, J: VJets, u: np.ndarray):
        """Rcon[A,B] = u^dag (d_A d_B M) u   and   Xcon[A,B] = u^dag (d_A d_Bb M) u,
        M = K_{IJb}.  These are the exact 4th derivatives of K the Hessian needs; the rank-4
        tensor is never formed (the rho-linearity of K makes it sparse in the matter block).
        """
        Phi, Phib = pt.Phi, np.conj(pt.Phi)
        Zv2, Zv3, Kv4 = J.Zv2, J.Zv3, J.Kv4
        uv, uf = u[:4], u[IDX_PHI0:]
        cuv, cuf = np.conj(uv), np.conj(uf)

        alpha = uf * Phi                     # (258,)
        beta = cuf * Phib
        gamma = (cuf * uf).real.astype(complex)

        KK4 = np.einsum("ijkl,k,l->ij", Kv4, cuv, uv)                    # (4,4)
        Zc3_cu = np.einsum("Lijk,k->Lij", Zv3, cuv)                      # (258,4,4)
        Zc3_u = np.einsum("Lijk,k->Lij", Zv3, uv)
        Zc3_cuu = np.einsum("Likl,k,l->Li", Zv3, cuv, uv)                # (258,4)
        Zc2_cu = np.einsum("Lik,k->Li", Zv2, cuv)                        # (258,4)
        Zc2_u = np.einsum("Lik,k->Li", Zv2, uv)
        Zc2_cuu = np.einsum("Lkl,k,l->L", Zv2, cuv, uv)                  # (258,)

        core = (1j * np.einsum("L,Lij->ij", alpha, Zc3_cu)
                - 1j * np.einsum("L,Lij->ij", beta, Zc3_u)
                - np.einsum("L,Lij->ij", gamma, Zv2))

        Rcon = np.zeros((N_COORD, N_COORD), dtype=complex)
        Rcon[:4, :4] = -KK4 + core
        blk = (-1j * Zc3_cuu * Phib[:, None] - Zc2_cu * uf[:, None])     # (258,4)
        Rcon[IDX_PHI0:, :4] = blk
        Rcon[:4, IDX_PHI0:] = blk.T                                      # symmetric in A,B

        Xcon = np.zeros((N_COORD, N_COORD), dtype=complex)
        Xcon[:4, :4] = KK4 - core
        # A = i (row), B = Phi_P (column, BARRED)
        Xcon[:4, IDX_PHI0:] = (-1j * Zc3_cuu * Phi[:, None] + Zc2_u * cuf[:, None]).T
        # A = Phi_N (row), B = j (column, BARRED)
        Xcon[IDX_PHI0:, :4] = (1j * Zc3_cuu * Phib[:, None] + Zc2_cu * uf[:, None])
        np.fill_diagonal(Xcon[IDX_PHI0:, IDX_PHI0:], Zc2_cuu)
        return Rcon, Xcon

    # ------------------------------------------------------------------ V_F
    def _hess_VF(self, ev: Eval, J: VJets):
        m = self.m
        pt, M, Q, F, W = ev.point, ev.K_metric, ev.Kinv, ev.DW, ev.W
        Kg, Hk, gW, HW = ev.K_grad, ev.K_hess, ev.W_grad, ev.W_hess
        u = Q @ F
        cu = np.conj(u)
        Wb = np.conj(W)
        eK = np.exp(ev.K)
        G, aW2 = ev.G, abs(W) ** 2
        N = G - 3.0 * aW2

        Wc, Ac, Kc3 = self._K_third_objects(pt, J, u)
        Rcon, Xcon = self._K_fourth_contractions(pt, J, u)
        f = self._plane_jets(pt.T)
        Wc3 = self._W_third_contracted(pt, cu, f)

        # d_A F  as a matrix DF[I,A] = W_{IA} + K_{IA} W + K_I W_A
        DF = HW + Hk * W + np.outer(Kg, gW)

        # ---- first derivatives (needed for the K_A N_B cross terms)
        G_A = Wb * F - (cu @ Wc) + (cu @ DF)
        N_A = G_A - 3.0 * gW * Wb

        # ---- u^dag d_A d_B F
        hku = cu @ Hk
        kgu = complex(np.dot(cu, Kg))
        ddFcon = (Wc3 + W * Kc3 + np.outer(hku, gW) + np.outer(gW, hku) + kgu * HW)

        # ---- pure-holomorphic block of G
        E6 = Ac.T @ (Q @ Wc)
        E7 = Ac.T @ (Q @ DF)
        G_AB = (-Wb * Wc + Wb * (DF + DF.T) - Rcon + E6 + E6.T - E7 - E7.T + ddFcon)

        # ---- mixed block of G
        QDF = Q @ DF
        QWc = Q @ Wc
        Bc = np.conj(Ac)                      # b^A = conj(a^A)
        E1 = DF.conj().T @ QWc
        E2 = DF.conj().T @ QDF
        E3 = Wc.conj().T @ QDF
        E4 = Bc.conj().T @ (Q @ Bc)
        E5 = Wc.conj().T @ QWc
        G_ABb = (np.outer(F, np.conj(gW)) + aW2 * M + np.outer(gW, np.conj(F))
                 - E1.T + E2.T - E3.T - Xcon + E4 + E5.T)

        N_AB = G_AB - 3.0 * HW * Wb
        N_ABb = G_ABb - 3.0 * np.outer(gW, np.conj(gW))

        A = eK * (np.outer(Kg, Kg) * N + Hk * N
                  + np.outer(Kg, N_A) + np.outer(N_A, Kg) + N_AB)
        B = eK * (np.outer(Kg, np.conj(Kg)) * N + M * N
                  + np.outer(Kg, np.conj(N_A)) + np.outer(N_A, np.conj(Kg)) + N_ABb)
        return A, B

    # ------------------------------------------------------------------ V_D
    def _reF_jets(self, pt: Point):
        """Re f_r, its holomorphic gradient and holomorphic Hessian, for the 12 binding rows.

        Re f_a = k_a Im S + (1/4 pi^2) sum_j c_a^{(j)} ln|eta(T_j)| is PLURIHARMONIC, so the mixed
        second derivative vanishes identically and is not carried.
        """
        m = self.m
        p = m.p
        k = np.concatenate([m.levels_u1, np.full(4, p.k_nonabelian)])       # (12,) binding order
        rho = m.re_f_vector(pt)                                            # (12,)
        g1 = np.zeros((12, N_COORD), dtype=complex)
        g2m = np.zeros((12, 3), dtype=complex)                             # only (T_j,T_j) survives
        g1[:, 0] = k * (-0.5j)                                             # d/dS of k_a Im S
        need = np.any(p.c_thresh != 0.0)
        if need:
            e1 = np.array([dlog_eta_1(pt.T[j]) for j in range(3)])
            e2 = np.array([dlog_eta_2(pt.T[j]) for j in range(3)])
            for j in range(3):
                g1[:, 1 + j] = p.c_thresh[:, j] * e1[j] / EIGHT_PI2
                g2m[:, j] = p.c_thresh[:, j] * e2[j] / EIGHT_PI2
        return rho, g1, g2m

    def _hess_VD(self, ev: Eval, J: VJets):
        m = self.m
        pt = ev.point
        Phi, Phib, Z = pt.Phi, np.conj(pt.Phi), J.Z
        rho_f, gf1, gf2 = self._reF_jets(pt)
        g2 = 1.0 / rho_f                                                   # (12,)

        # ---- g_a^2 derivatives (Re f pluriharmonic => dd-bar Re f = 0)
        dg2 = -gf1 / rho_f[:, None] ** 2                                   # (12,262)
        ddg2 = 2.0 * np.einsum("aI,aJ->aIJ", gf1, gf1) / rho_f[:, None, None] ** 3
        for j in range(3):
            ddg2[:, 1 + j, 1 + j] += -gf2[:, j] / rho_f ** 2
        ddg2b = 2.0 * np.einsum("aI,aJ->aIJ", gf1, np.conj(gf1)) / rho_f[:, None, None] ** 3

        A = np.zeros((N_COORD, N_COORD), dtype=complex)
        B = np.zeros((N_COORD, N_COORD), dtype=complex)

        kap = m.p.kappa_scale * m.delta_GS_X
        for r in range(self.n_rows):
            c = self.row_c[r]
            gi = self.row_g[r]
            # ---- D_r and its derivatives
            Dv1 = np.einsum("Li,L->i", J.Zv1, c * J.rho)
            Dv2 = np.einsum("Lij,L->ij", J.Zv2, c * J.rho)
            D = float(np.dot(c, Z * J.rho))
            if self.row_kappa[r]:
                D += kap / J.Y
                Dv1 = Dv1 + kap * J.invY1
                Dv2 = Dv2 + kap * J.invY2

            dD = np.zeros(N_COORD, dtype=complex)
            dD[:4] = -1j * Dv1
            dD[IDX_PHI0:] = c * Z * Phib

            ddD = np.zeros((N_COORD, N_COORD), dtype=complex)
            ddD[:4, :4] = -Dv2
            blk = -1j * (J.Zv1 * (c * Phib)[:, None])                      # (258,4)
            ddD[IDX_PHI0:, :4] = blk
            ddD[:4, IDX_PHI0:] = blk.T

            ddDb = np.zeros((N_COORD, N_COORD), dtype=complex)
            ddDb[:4, :4] = Dv2
            ddDb[:4, IDX_PHI0:] = (-1j * (J.Zv1 * (c * Phi)[:, None])).T
            ddDb[IDX_PHI0:, :4] = 1j * (J.Zv1 * (c * Phib)[:, None])
            np.fill_diagonal(ddDb[IDX_PHI0:, IDX_PHI0:], c * Z)

            gA, dgA, ddgA, ddgAb = g2[gi], dg2[gi], ddg2[gi], ddg2b[gi]
            A += 0.5 * (ddgA * D ** 2
                        + 2.0 * D * (np.outer(dgA, dD) + np.outer(dD, dgA))
                        + 2.0 * gA * (np.outer(dD, dD) + D * ddD))
            B += 0.5 * (ddgAb * D ** 2
                        + 2.0 * D * np.outer(dgA, np.conj(dD))
                        + 2.0 * D * np.outer(dD, np.conj(dgA))
                        + 2.0 * gA * (np.outer(dD, np.conj(dD)) + D * ddDb))
        return A, B

    # ------------------------------------------------------------------ public entry point
    def hessian(self, ev: Eval, check_domain: bool = True,
                allow_outside: bool = False) -> HessEval:
        """The full analytic Hessian at an evaluated point.

        DOMAIN-GATE AWARE (charter Sec.1.6).  The Hessian of V is only meaningful where V itself
        is: the gates D1 (Y > 0), D2 (Im T > 0), D3 (Re f_a > 0), D4 (max |Phi|^2 < 1, the
        truncation of K) and D7 (K_{IJb} positive definite) are evaluated here and reported on
        every result.  With `allow_outside=False` a violation RAISES rather than returning a
        number, because outside the gates the K-metric normalization is not defined and the
        eigenvalues would be meaningless (Sec.5.20 clause (v): the domain-check battery runs at
        every quoted configuration).
        """
        pt = ev.point
        dom = self.domain_status(ev)
        if check_domain and not dom["all_pass"] and not allow_outside:
            raise ValueError(f"domain gate failure, refusing to report a Hessian: {dom['failed']}")

        J = kahler_jets(self.m, pt)
        A_F, B_F = self._hess_VF(ev, J)
        A_D, B_D = self._hess_VD(ev, J)
        A, B = A_F + A_D, B_F + B_D

        # ---- symmetry / hermiticity are STRUCTURAL, not fitted: report them, never impose them
        den_a = max(float(np.max(np.abs(A))), 1e-300)
        den_b = max(float(np.max(np.abs(B))), 1e-300)
        sym = float(np.max(np.abs(A - A.T))) / den_a
        herm = float(np.max(np.abs(B - B.conj().T))) / den_b

        H_real = realify(A, B)
        g_real = realify(np.zeros_like(ev.K_metric), ev.K_metric)
        return HessEval(A=A, B=B, A_F=A_F, B_F=B_F, A_D=A_D, B_D=B_D,
                        H_real=H_real, g_real=g_real,
                        sym_residual=sym, herm_residual=herm, domain=dom)

    # ------------------------------------------------------------------ domain gates
    def domain_status(self, ev: Eval) -> dict:
        pt = ev.point
        mx = float(np.max(np.abs(pt.Phi) ** 2)) if N_FIELDS else 0.0
        ref = self.m.re_f_vector(pt)
        mineig = float(np.linalg.eigvalsh(ev.K_metric).min())
        g = {
            "D1_Y_positive": bool(ev.Y > 0),
            "D2_ImT_positive": bool(np.all(pt.T.imag > 0)),
            "D3_Re_f_positive": bool(np.all(ref > 0)),
            "D4_truncation": bool(mx < 1.0),
            "D7_K_positive_definite": bool(mineig > 0),
        }
        failed = [k for k, v in g.items() if not v]
        return dict(gates=g, all_pass=not failed, failed=failed,
                    Y=float(ev.Y), max_abs_Phi_sq=mx, min_eig_K=mineig,
                    min_Re_f=float(np.min(ref)))

    # ------------------------------------------------------------------ spectra
    @staticmethod
    def canonical_spectrum(he: HessEval):
        """Eigenvalues of the K-metric-normalized Hessian: the generalized problem
        H_real x = lambda g_real x, with g_real = realify(0, K_{IJb}) the sigma-model metric.

        NORMALIZATION, stated rather than hidden.  For L = K_{IJb} d z^I d zbar^J - V, the real
        fields with canonical kinetic terms at K = 1 are sqrt(2) Re z and sqrt(2) Im z; the
        generalized eigenvalues of (H_real, g_real) are exactly the eigenvalues of the mass-squared
        matrix in that normalization.  They are m^2 ONLY at a stationary point of V; away from one
        they are the normalized curvature and nothing more.  No absolute scale is asserted here --
        U12 (the dilaton normalization) is still open and every eigenvalue carries it.
        """
        from scipy.linalg import eigh
        return eigh(he.H_real, he.g_real, eigvals_only=True)

    @staticmethod
    def raw_spectrum(he: HessEval):
        return np.linalg.eigvalsh(he.H_real)

    @staticmethod
    def degeneracy(vals, tol=1e-12):
        """Cluster a spectrum at absolute tolerance `tol` and return [(value, multiplicity)]."""
        v = np.sort(np.asarray(vals))
        out = []
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and abs(v[j + 1] - v[i]) <= tol:
                j += 1
            out.append((float(v[i]), j - i + 1))
            i = j + 1
        return out
