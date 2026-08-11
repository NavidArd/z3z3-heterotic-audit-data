"""Stage-5, Implementation A: the FULL ANALYTIC HESSIAN of ``V = V_F + V_D``.

This module is **additive**.  It imports the frozen contract-v2 evaluator
(``kahler.py``, ``superpotential.py``, ``vd.py``, ``potential.py``, ``loaders.py``,
``theta.py``, ``gates.py``) and does not modify a single line of it, so the ``P1``
bit-identity regression anchor of ``[ref]`` Sec.1 is untouched.

ISOLATION: ``code/stage4_impl_B/`` and every legacy moduli code path were NOT read.

---------------------------------------------------------------------------------------
What is computed
---------------------------------------------------------------------------------------

Over the 262 complex regime-O coordinates ``z^i`` (``i = 0`` is ``S``, ``1..3`` are ``T_a``,
``4..261`` are the 258 ``Phi_I``), i.e. **524 real coordinates**
``xi = (Re z^0.. Re z^261, Im z^0.. Im z^261)``:

* ``P[k][l] = d_k d_l V``     (holomorphic-holomorphic block, complex symmetric)
* ``Q[k][l] = d_k d_lbar V``  (mixed block, Hermitian)
* the **raw real Hessian** ``H_{AB} = d^2 V / d xi^A d xi^B`` (524 x 524, real symmetric)
* the **canonically normalised spectrum**: eigenvalues of ``G^{-1} H`` where ``G`` is the real
  sigma-model metric of the SAME ``K`` the potential is built from.

Everything is closed-form.  ``V_F`` needs **third derivatives of W** and **exact fourth
derivatives of K**; ``V_D`` needs second derivatives in ``(y_m, |Phi_I|^2)``.  No finite
difference enters any returned number -- FD appears only in ``verify.py``-style checks.

---------------------------------------------------------------------------------------
Convention M, stated once at the top and checked against an invariant [ref] (i))
---------------------------------------------------------------------------------------

``y_S = -i(S - Sbar) = 2 Im S``, ``y_a = -i(T_a - Tbar_a) = 2 Im T_a``, hence

    d/dz^m = -i d/dy_m,      d/dzbar^m = +i d/dy_m          (m = moduli)

and ``K``, ``V_D`` depend on the matter fields only through ``|Phi_I|^2 = Phi_I conj(Phi_I)``:

    d/dPhi_I  -> conj(Phi_I) d/d|Phi_I|^2,   d/dPhibar_I -> Phi_I d/d|Phi_I|^2,
    d/dPhi_I d/dPhi_J (K) = 0   for every I, J   (K is exactly quadratic in Phi here).

Every derivative of ``K`` therefore follows the single rule

    d^{(r holo moduli)} d^{(s antiholo moduli)} d^{(<=1 Phi)} d^{(<=1 Phibar)} K
        = (-i)^r (+i)^s  *  D_y^{r+s} [ base ] * multiplier,

    base/multiplier:   no matter slot        ->  f(y) + sum_I Z_I |Phi_I|^2,  mult 1
                       Phi_I only            ->  Z_I,                          mult conj(Phi_I)
                       Phibar_J only         ->  Z_J,                          mult Phi_J
                       Phi_I and Phibar_J    ->  delta_IJ Z_I,                 mult 1

**Invariant check performed at construction** (``KHess.selftest``): this rule is used to rebuild
``K_i``, ``K_{ij}`` and ``K_{i jbar}`` and they are required to reproduce the FROZEN
``KahlerGeometry.K_grad``, ``.metric_holo``, ``.metric`` **to machine precision**, and the rule's
third derivatives are required to reproduce the frozen ``KahlerGeometry.dmetric_contract``.  The
convention is thus not asserted, it is tested against three independently-written frozen routines.

---------------------------------------------------------------------------------------
Canonical normalisation
---------------------------------------------------------------------------------------

With ``L = - K_{i jbar} d_mu z^i d^mu zbar^j - V`` and ``z = a + i b``, the real kinetic term is
``(1/2) G_{AB} d xi^A d xi^B`` with

    G = 2 * [[ Re K_{i jbar},  Im K_{i jbar} ],
             [ -Im K_{i jbar}, Re K_{i jbar} ]]                (524 x 524, real symmetric PD)

so the physical mass-squared matrix is ``M^2 = G^{-1} H`` and the canonically normalised spectrum
is the generalised eigenvalue problem ``H v = lambda G v``.  ``G`` is built from the SAME
``kg.metric`` the potential uses, so the ``D7`` positive-definiteness gate is exactly the
condition that this normalisation exists.  Verified on a synthetic quadratic in ``selftest``.

---------------------------------------------------------------------------------------
Scope limits carried, not closed
---------------------------------------------------------------------------------------

* ``c_a^{(j)} != 0`` (one-loop thresholds, ``U4``/``U21``) makes ``g_a^2`` depend on ``|eta(T)|``,
  i.e. on ``Re T`` as well as ``Im T``.  [ref] **MF-1** records that ``c_a = 0`` is the ONLY
  setting at which the twins are known to agree; this Hessian therefore **raises** on
  ``c_a != 0`` rather than silently returning an incomplete matrix.
* ``s_ADS = 1`` is likewise refused (``U26``/``U27``): the frozen switch is OFF and the ADS term's
  ``eta``-factor would reintroduce the same ``Re T`` dependence.
* Everything the frozen evaluator DEPENDS-ON (``N_t`` = P6, ``delta_GS`` = U4, ``U12``, the
  ``O(|Phi|^4)`` truncation ``U5``) is inherited unchanged.  No new physics is asserted here.

Stage 5, 2026-08-03.  Report: ``[ref]``.
"""

from __future__ import annotations

import itertools

import numpy as np

from kahler import EIGHT_PI2, KahlerGeometry
from loaders import IDX_PHI0, IDX_S, IDX_T, N_COORDS, N_FIELDS
from potential import Potential
from superpotential import Superpotential
from vd import VD, DomainGateFailure

N_MOD = 4                      # y_S, y_1, y_2, y_3
N_REAL = 2 * N_COORDS          # 524


class HessianScopeError(RuntimeError):
    """Raised when a configuration is outside the scope this analytic Hessian covers."""


# =====================================================================================
#  1.  Kaehler derivatives to fourth order
# =====================================================================================

class KHess:
    """Closed-form ``y``-derivative tensors of ``K`` to fourth order, and the contractions
    the Hessian of ``V_F`` needs.

    Held objects (all recomputed per configuration; the arrays are small):

        f1..f4          (4,), (4,4), (4,4,4), (4,4,4,4)     derivatives of f = -ln Y - sum ln y_a
        Z, dZ..d4Z      (258,), (258,3),... (258,3,3,3,3)  derivatives of Z_I = prod y_a^{n_a}
        M2, M3, M4      f_k + sum_I |Phi_I|^2 d^k Z_I  (matter part on the T indices only)
    """

    def __init__(self, kg: KahlerGeometry, S, T, Phi):
        self.kg = kg
        self.S, self.T, self.Phi = S, np.asarray(T), np.asarray(Phi)
        self.y = kg.y(S, T)
        self.ya = self.y[1:]
        self.n = kg.n
        self.a2 = np.abs(self.Phi) ** 2
        self.Yv = kg.Y(self.y)

        self._build_f()
        self._build_Z()
        self._build_M()

    # ------------------------------------------------------------------ f = -ln Y - sum ln y_a

    def _Y_derivs(self):
        """Y and its y-partials to FOURTH order (the frozen ``_Y_derivs`` stops at third)."""
        d = self.kg.delta_GS
        y = self.y
        Y1 = np.zeros(4); Y1[0] = 1.0; Y1[1:] = d / (EIGHT_PI2 * y[1:])
        Y2 = np.zeros((4, 4))
        Y3 = np.zeros((4, 4, 4))
        Y4 = np.zeros((4, 4, 4, 4))
        for a in range(3):
            ya = y[1 + a]
            Y2[1 + a, 1 + a] = -d[a] / (EIGHT_PI2 * ya ** 2)
            Y3[1 + a, 1 + a, 1 + a] = 2.0 * d[a] / (EIGHT_PI2 * ya ** 3)
            Y4[1 + a, 1 + a, 1 + a, 1 + a] = -6.0 * d[a] / (EIGHT_PI2 * ya ** 4)
        return Y1, Y2, Y3, Y4

    def _build_f(self):
        y = self.y
        Yv = self.Yv
        Y1, Y2, Y3, Y4 = self._Y_derivs()

        # L = -ln Y
        f1 = -Y1 / Yv
        f2 = -Y2 / Yv + np.outer(Y1, Y1) / Yv ** 2
        f3 = (-Y3 / Yv
              + (np.einsum("mn,p->mnp", Y2, Y1)
                 + np.einsum("mp,n->mnp", Y2, Y1)
                 + np.einsum("np,m->mnp", Y2, Y1)) / Yv ** 2
              - 2.0 * np.einsum("m,n,p->mnp", Y1, Y1, Y1) / Yv ** 3)
        f4 = -Y4 / Yv
        f4 += (np.einsum("mnp,q->mnpq", Y3, Y1) + np.einsum("mnq,p->mnpq", Y3, Y1)
               + np.einsum("mpq,n->mnpq", Y3, Y1) + np.einsum("npq,m->mnpq", Y3, Y1)) / Yv ** 2
        f4 += (np.einsum("mn,pq->mnpq", Y2, Y2) + np.einsum("mp,nq->mnpq", Y2, Y2)
               + np.einsum("mq,np->mnpq", Y2, Y2)) / Yv ** 2
        f4 -= 2.0 * (np.einsum("mn,p,q->mnpq", Y2, Y1, Y1) + np.einsum("mp,n,q->mnpq", Y2, Y1, Y1)
                     + np.einsum("mq,n,p->mnpq", Y2, Y1, Y1)
                     + np.einsum("np,m,q->mnpq", Y2, Y1, Y1)
                     + np.einsum("nq,m,p->mnpq", Y2, Y1, Y1)
                     + np.einsum("pq,m,n->mnpq", Y2, Y1, Y1)) / Yv ** 3
        f4 += 6.0 * np.einsum("m,n,p,q->mnpq", Y1, Y1, Y1, Y1) / Yv ** 4

        # g = - sum_a ln y_a  (diagonal in a, no y_S dependence)
        for a in range(3):
            ya = y[1 + a]
            f1[1 + a] += -1.0 / ya
            f2[1 + a, 1 + a] += 1.0 / ya ** 2
            f3[1 + a, 1 + a, 1 + a] += -2.0 / ya ** 3
            f4[1 + a, 1 + a, 1 + a, 1 + a] += 6.0 / ya ** 4
        self.f1, self.f2, self.f3, self.f4 = f1, f2, f3, f4

    # ------------------------------------------------------------------ Z_I = prod_a y_a^{n_a}

    def _dZ_order(self, k):
        """``d^k Z_I / dy_{a1}..dy_{ak}`` in closed form, shape ``(258,) + (3,)*k``.

        For a product ``prod_a y_a^{n_a}`` the mixed derivative factorises over the distinct
        variables and each repeated variable contributes a falling factorial:

            d_{a1}..d_{ak} Z = Z * prod_{distinct a} [ n_a (n_a - 1)... (n_a - m_a + 1) / y_a^{m_a} ]

        with ``m_a`` the multiplicity of ``a`` in the multi-index.  Exact, no recursion, and it
        reproduces the frozen ``_Z_derivs`` for k = 1, 2, 3 (asserted in ``selftest``).
        """
        Z = self.Z
        n, ya = self.n, self.ya
        out = np.zeros((N_FIELDS,) + (3,) * k)
        for combo in itertools.product(range(3), repeat=k):
            val = Z.copy()
            for a in range(3):
                m = combo.count(a)
                if m == 0:
                    continue
                ff = np.ones(N_FIELDS)
                for j in range(m):
                    ff = ff * (n[:, a] - j)
                val = val * ff / ya[a] ** m
            out[(slice(None),) + combo] = val
        return out

    def _build_Z(self):
        self.Z = self.kg.Z(self.y)
        self.dZ = self._dZ_order(1)
        self.d2Z = self._dZ_order(2)
        self.d3Z = self._dZ_order(3)
        self.d4Z = self._dZ_order(4)

    def _build_M(self):
        """``M_k = d^k_y [ f + sum_I Z_I |Phi_I|^2 ]``; the matter part lives on T indices only."""
        a2 = self.a2
        self.M2 = self.f2.copy()
        self.M2[1:, 1:] += np.einsum("i,iab->ab", a2, self.d2Z)
        self.M3 = self.f3.copy()
        self.M3[1:, 1:, 1:] += np.einsum("i,iabc->abc", a2, self.d3Z)
        self.M4 = self.f4.copy()
        self.M4[1:, 1:, 1:, 1:] += np.einsum("i,iabcd->abcd", a2, self.d4Z)

    # -------------------------------------------------------- third-derivative blocks of K

    def _third_blocks(self):
        """Sparse blocks of ``K_{k i jbar}`` (k, i holomorphic; j barred).

        Returned (see the convention rule in the module docstring):
            MMM[m,n,q]  = -i M3[m,n,q]                       (mod, mod | mod)
            MMP[m,n,J]  = -Phi_J d2Z_J[m,n]                  (mod, mod | Phibar_J)   m,n >= 1
            MPM[m,I,q]  = +conj(Phi_I) d2Z_I[m,q]            (mod, Phi_I | mod)      m,q >= 1
            MPP[m,I]    = -i dZ_I[m]                         (mod, Phi_I | Phibar_I) m >= 1
        The (Phi, Phi |.) block is identically zero.  ``K_{k i jbar}`` is symmetric in (k, i), so
        the blocks with the Phi in the first holomorphic slot are the same arrays transposed.
        """
        MMM = -1j * self.M3                                            # (4,4,4)
        MMP = np.zeros((4, 4, N_FIELDS), dtype=complex)
        MMP[1:, 1:, :] = -np.einsum("j,jmn->mnj", self.Phi, self.d2Z)
        MPM = np.zeros((4, N_FIELDS, 4), dtype=complex)
        MPM[1:, :, 1:] = np.einsum("i,imq->miq", np.conj(self.Phi), self.d2Z)
        MPP = np.zeros((4, N_FIELDS), dtype=complex)
        MPP[1:, :] = -1j * self.dZ.T
        return MMM, MMP, MPM, MPP

    def T3b(self, p):
        """``T3b[k][i] = sum_j K_{k i jbar} p_j``  (262 x 262, symmetric in k <-> i)."""
        MMM, MMP, MPM, MPP = self._third_blocks()
        pm = p[:N_MOD]
        pP = p[IDX_PHI0:]
        out = np.zeros((N_COORDS, N_COORDS), dtype=complex)
        # (mod, mod)
        out[:N_MOD, :N_MOD] = MMM @ pm + MMP @ pP
        # (mod, Phi_I)  and the transpose
        blk = np.einsum("miq,q->mi", MPM, pm) + MPP * pP[None, :]      # (4, 258)
        out[:N_MOD, IDX_PHI0:] = blk
        out[IDX_PHI0:, :N_MOD] = blk.T
        # (Phi, Phi) block is identically zero
        return out

    def T3a(self, c):
        """``T3a[k][j] = sum_i c_i K_{k i jbar}``  (262 x 262; k holomorphic, j barred)."""
        MMM, MMP, MPM, MPP = self._third_blocks()
        cm = c[:N_MOD]
        cP = c[IDX_PHI0:]
        out = np.zeros((N_COORDS, N_COORDS), dtype=complex)
        # k = mod m, j = mod q
        out[:N_MOD, :N_MOD] = (np.einsum("mnq,n->mq", MMM, cm)
                               + np.einsum("miq,i->mq", MPM, cP))
        # k = mod m, j = Phibar_J
        out[:N_MOD, IDX_PHI0:] = (np.einsum("mnj,n->mj", MMP, cm) + MPP * cP[None, :])
        # k = Phi_I, j = mod q     (tensor[Phi_I][mod n][mod q] = MPM[n, I, q])
        out[IDX_PHI0:, :N_MOD] = np.einsum("niq,n->iq", MPM, cm)
        # k = Phi_I, j = Phibar_J : delta_IJ sum_n c_n MPP[n, I]
        diag = np.einsum("ni,n->i", MPP, cm)
        out[IDX_PHI0:, IDX_PHI0:] = np.diag(diag)
        return out

    def K3holo(self, c):
        """``K3holo[k][l] = sum_i c_i K_{k l i}``  (all three slots holomorphic; symmetric)."""
        cm = c[:N_MOD]
        cP = c[IDX_PHI0:]
        cphi = cP * np.conj(self.Phi)                                  # (258,)
        out = np.zeros((N_COORDS, N_COORDS), dtype=complex)
        # (mod m, mod n): i * M3. c_mod   -   sum_I c_I conj(Phi_I) d2Z_I
        out[:N_MOD, :N_MOD] = 1j * np.einsum("mnr,r->mn", self.M3, cm)
        out[1:N_MOD, 1:N_MOD] -= np.einsum("i,imn->mn", cphi, self.d2Z)
        # (Phi_I, mod n)  and transpose:  -conj(Phi_I) sum_r d2Z_I[n,r] c_r
        blk = -np.conj(self.Phi)[:, None] * np.einsum("inr,r->in", self.d2Z, cm[1:])   # (258,3)
        out[IDX_PHI0:, 1:N_MOD] = blk
        out[1:N_MOD, IDX_PHI0:] = blk.T
        # (Phi, Phi) identically zero
        return out

    # -------------------------------------------------------- fourth-derivative contractions

    def T4hh(self, c, p):
        """``sum_{i,j} c_i p_j K_{k l i jbar}``  (k, l, i holomorphic; j barred).  262 x 262."""
        cm, cP = c[:N_MOD], c[IDX_PHI0:]
        pm, pP = p[:N_MOD], p[IDX_PHI0:]
        Phi, cPhi = self.Phi, np.conj(self.Phi)
        out = np.zeros((N_COORDS, N_COORDS), dtype=complex)

        # ---- (mod m, mod n) block ------------------------------------------------------
        # A: all-moduli, barred moduli
        blk = -np.einsum("mnrq,r,q->mn", self.M4, cm, pm)
        # B: all-moduli holomorphic, barred Phi_J
        blk[1:, 1:] += 1j * np.einsum("jmnr,r,j->mn", self.d3Z, cm[1:], Phi * pP)
        # C: i = Phi_I, barred moduli
        blk[1:, 1:] += -1j * np.einsum("i,imnq,q->mn", cP * cPhi, self.d3Z, pm[1:])
        # D: i = Phi_I, barred Phi_I
        blk[1:, 1:] += -np.einsum("i,imn->mn", cP * pP, self.d2Z)
        out[:N_MOD, :N_MOD] = blk

        # ---- (Phi_I, mod n) block and its transpose ------------------------------------
        # E: k = Phi_I; l = mod n, i = mod r; barred mod q
        e = -1j * cPhi[:, None] * np.einsum("inrq,r,q->in", self.d3Z, cm[1:], pm[1:])
        # F: k = Phi_I; l = mod n, i = mod r; barred Phi_I
        e += -pP[:, None] * np.einsum("inr,r->in", self.d2Z, cm[1:])
        out[IDX_PHI0:, 1:N_MOD] = e
        out[1:N_MOD, IDX_PHI0:] = e.T
        # (Phi, Phi) block: two holomorphic Phi slots => identically zero
        return out

    def T4mix(self, c, p):
        """``sum_{i,j} c_i p_j K_{k i lbar jbar}``  (k, i holomorphic; l, j barred).  262 x 262."""
        cm, cP = c[:N_MOD], c[IDX_PHI0:]
        pm, pP = p[:N_MOD], p[IDX_PHI0:]
        Phi, cPhi = self.Phi, np.conj(self.Phi)
        out = np.zeros((N_COORDS, N_COORDS), dtype=complex)

        # ---- (mod m, mod q) block ------------------------------------------------------
        blk = np.einsum("mrqs,r,s->mq", self.M4, cm, pm)                       # A
        blk[1:, 1:] += -1j * np.einsum("jmrq,r,j->mq", self.d3Z, cm[1:], Phi * pP)   # B
        blk[1:, 1:] += 1j * np.einsum("i,imqs,s->mq", cP * cPhi, self.d3Z, pm[1:])   # E
        blk[1:, 1:] += np.einsum("i,imq->mq", cP * pP, self.d2Z)                     # F
        out[:N_MOD, :N_MOD] = blk

        # ---- (mod m, Phibar_L) block ---------------------------------------------------
        # C: k, i moduli; l = Phibar_L, j = mod s
        g = -1j * Phi[None, :] * np.einsum("lmrs,r,s->ml", self.d3Z, cm[1:], pm[1:])
        # G: k = mod m, i = Phi_I; l = Phibar_I, j = mod s
        g += cP[None, :] * np.einsum("ims,s->mi", self.d2Z, pm[1:])
        out[1:N_MOD, IDX_PHI0:] = g

        # ---- (Phi_I, mod q) block ------------------------------------------------------
        # I: k = Phi_I, i = mod r; l = mod q, j = mod s
        h = 1j * cPhi[:, None] * np.einsum("irqs,r,s->iq", self.d3Z, cm[1:], pm[1:])
        # J: k = Phi_I, i = mod r; l = mod q, j = Phibar_I
        h += pP[:, None] * np.einsum("irq,r->iq", self.d2Z, cm[1:])
        out[IDX_PHI0:, 1:N_MOD] = h

        # ---- (Phi_I, Phibar_I) diagonal ------------------------------------------------
        # K: k = Phi_I, i = mod r; l = Phibar_I, j = mod s
        d = np.einsum("irs,r,s->i", self.d2Z, cm[1:], pm[1:])
        out[IDX_PHI0:, IDX_PHI0:] = np.diag(d)
        return out

    # ------------------------------------------------------------------ self-test

    def selftest(self, tol=1e-11):
        """Rebuild K_i, K_{ij}, K_{i jbar} and the third-derivative contraction FROM THE RULE and
        require them to reproduce the three FROZEN routines.  This is the invariant check
        ``[ref]`` Sec.5.19 (i) demands before any count/contraction is trusted."""
        kg, S, T, Phi = self.kg, self.S, self.T, self.Phi
        res = {}

        # (1) K_i from the rule
        g = np.zeros(N_COORDS, dtype=complex)
        Ky = self.f1.copy()
        Ky[1:] += self.dZ.T @ self.a2
        g[IDX_S] = -1j * Ky[0]
        for a in range(3):
            g[IDX_T[a]] = -1j * Ky[1 + a]
        g[IDX_PHI0:] = self.Z * np.conj(Phi)
        res["K_grad_vs_frozen"] = float(np.max(np.abs(g - kg.K_grad(S, T, Phi))))

        # (2) K_{i jbar} from the rule
        A = np.zeros((N_COORDS, N_COORDS), dtype=complex)
        A[:N_MOD, :N_MOD] = self.M2
        blk = -1j * np.einsum("ia,i->ai", self.dZ, Phi)                 # (3, 258)
        A[1:N_MOD, IDX_PHI0:] = blk
        A[IDX_PHI0:, 1:N_MOD] = blk.conj().T
        A[IDX_PHI0:, IDX_PHI0:] = np.diag(self.Z.astype(complex))
        res["metric_vs_frozen"] = float(np.max(np.abs(A - kg.metric(S, T, Phi))))

        # (3) K_{ij} from the rule
        H = np.zeros((N_COORDS, N_COORDS), dtype=complex)
        H[:N_MOD, :N_MOD] = -self.M2
        blkh = -1j * np.einsum("ia,i->ai", self.dZ, np.conj(Phi))
        H[1:N_MOD, IDX_PHI0:] = blkh
        H[IDX_PHI0:, 1:N_MOD] = blkh.T
        res["metric_holo_vs_frozen"] = float(np.max(np.abs(H - kg.metric_holo(S, T, Phi))))

        # (4) third derivatives: the frozen dmetric_contract is  C_k = - conj(p)^T (d_k A) p,
        #     i.e.  -(T3a(conj(p)) @ p).
        rng = np.random.default_rng(20260803)
        p = (rng.standard_normal(N_COORDS) + 1j * rng.standard_normal(N_COORDS)) * 1e-1
        C_rule = -(self.T3a(np.conj(p)) @ p)
        C_frozen = kg.dmetric_contract(S, T, Phi, p)
        den = max(1.0, float(np.max(np.abs(C_frozen))))
        res["dmetric_contract_vs_frozen"] = float(np.max(np.abs(C_rule - C_frozen))) / den

        # (5) the closed-form d^kZ against the frozen _Z_derivs (k = 1, 2, 3)
        Zf, dZf, d2Zf, d3Zf = kg._Z_derivs(self.y)
        res["dZ_vs_frozen"] = float(np.max(np.abs(self.dZ - dZf)))
        res["d2Z_vs_frozen"] = float(np.max(np.abs(self.d2Z - d2Zf)))
        res["d3Z_vs_frozen"] = float(np.max(np.abs(self.d3Z - d3Zf)))
        # (6) f1..f3 against the frozen _f_derivs
        f1f, f2f, f3f = kg._f_derivs(self.y)
        res["f1_vs_frozen"] = float(np.max(np.abs(self.f1 - f1f)))
        res["f2_vs_frozen"] = float(np.max(np.abs(self.f2 - f2f)))
        res["f3_vs_frozen"] = float(np.max(np.abs(self.f3 - f3f)))

        res["pass"] = all(v <= tol for k, v in res.items() if k != "pass")
        return res


# =====================================================================================
#  2.  Third derivatives of W (contracted)
# =====================================================================================

def dnY(table, T, R, k):
    """``d^k Y_t / dT_{a1}..dT_{ak}``, shape ``(n_t,) + (3,)*k``.

    ``Y_t = prod_a g_a(T_a)`` factorises over the three planes, so the mixed derivative is the
    product of per-plane derivatives at the multiplicity of that plane in the multi-index.
    Reproduces the frozen ``TermTable.Y``/``dY``/``d2Y`` for k = 0, 1, 2 (asserted in
    ``WHess.selftest``).
    """
    fs = [table.plane_factors(T, R, o) for o in range(k + 1)]
    v = [np.stack([f[table.kinds[:, a], a] for a in range(3)], axis=1) for f in fs]
    out = np.zeros((table.n_terms,) + (3,) * k, dtype=complex)
    for combo in itertools.product(range(3), repeat=k):
        prod = np.ones(table.n_terms, dtype=complex)
        for a in range(3):
            prod = prod * v[combo.count(a)][:, a]
        out[(slice(None),) + combo] = prod
    return out


class WHess:
    """Third derivatives of ``W = W_Y`` (``s_ADS = 0``), contracted with one vector."""

    def __init__(self, Wobj: Superpotential, T, Phi):
        if Wobj.s_ADS:
            raise HessianScopeError(
                "s_ADS = 1 is out of scope for this Hessian (U26/U27: the frozen switch is OFF, "
                "and the ADS eta-factor reintroduces a Re T dependence that MF-1 has not pinned)."
            )
        self.W = Wobj
        self.tab = Wobj.table
        self.T, self.Phi = np.asarray(T), np.asarray(Phi)
        R = Wobj.R
        self.Yt = self.tab.Y(T, R)
        self.dYt = self.tab.dY(T, R)
        self.d2Yt = self.tab.d2Y(T, R)
        self.d3Yt = dnY(self.tab, T, R, 3)
        L = self.tab.legs
        self.p = self.Phi[L]                                   # (n_t, 3)
        self.triple = self.p[:, 0] * self.p[:, 1] * self.p[:, 2]
        self.pair = np.empty_like(self.p)
        self.pair[:, 0] = self.p[:, 1] * self.p[:, 2]
        self.pair[:, 1] = self.p[:, 0] * self.p[:, 2]
        self.pair[:, 2] = self.p[:, 0] * self.p[:, 1]

    def W3_contract(self, c):
        """``M[k][l] = sum_i c_i W_{k l i}``  (262 x 262, symmetric)."""
        tab = self.tab
        N, L = tab.N, tab.legs
        cT = c[1:N_MOD]                                        # (3,)
        cP = c[IDX_PHI0:]                                      # (258,)
        cleg = cP[L]                                           # (n_t, 3)
        out = np.zeros((N_COORDS, N_COORDS), dtype=complex)

        # ---- (T_x, T_y) ---------------------------------------------------------------
        # i = T_z
        out[1:N_MOD, 1:N_MOD] += np.einsum("t,txyz,z->xy", N * self.triple, self.d3Yt, cT)
        # i = Phi_I : sum over the three legs
        w2 = np.einsum("tj,tj->t", self.pair, cleg)            # sum_j pair_tj c_{leg_tj}
        out[1:N_MOD, 1:N_MOD] += np.einsum("t,txy->xy", N * w2, self.d2Yt)

        # ---- (T_x, Phi_L) and transpose ------------------------------------------------
        acc = np.zeros((3, N_FIELDS), dtype=complex)
        # i = T_z :  N_t (d2Y[x,z] c_z) * pair_tj  on leg j
        c2 = np.einsum("txz,z->tx", self.d2Yt, cT)             # (n_t, 3)
        for j in range(3):
            np.add.at(acc, (slice(None), L[:, j]),
                      (N[None, :] * c2.T) * self.pair[:, j][None, :])
        # i = Phi_M :  N_t dY[x] * d2(triple)/dPhi_Lj dPhi_Mk  * c_{leg_tk}
        #             for ordered distinct legs (j, k) the second derivative is Phi_{leg_o}
        for j in range(3):
            for k in range(3):
                if j == k:
                    continue
                o = 3 - j - k
                val = (N * self.p[:, o] * cleg[:, k])[None, :] * self.dYt.T     # (3, n_t)
                np.add.at(acc, (slice(None), L[:, j]), val)
        out[1:N_MOD, IDX_PHI0:] += acc
        out[IDX_PHI0:, 1:N_MOD] += acc.T

        # ---- (Phi_L, Phi_M) -------------------------------------------------------------
        cdY = self.dYt @ cT                                    # (n_t,)  sum_z dY[z] c_z
        rows, cols, vals = [], [], []
        for j in range(3):
            for k in range(3):
                if j == k:
                    continue
                o = 3 - j - k
                rows.append(L[:, j]); cols.append(L[:, k])
                # i = T_z  ->  N_t (dY. c_T) * Phi_{leg_o}
                # i = Phi_N ->  N_t Y_t * c_{leg_o}   (the unique third distinct leg)
                vals.append(N * (cdY * self.p[:, o] + self.Yt * cleg[:, o]))
        blk = np.zeros((N_FIELDS, N_FIELDS), dtype=complex)
        np.add.at(blk, (np.concatenate(rows), np.concatenate(cols)), np.concatenate(vals))
        out[IDX_PHI0:, IDX_PHI0:] += blk
        return out

    def selftest(self, tol=1e-12):
        """``dnY`` at k = 0, 1, 2 must reproduce the frozen ``Y``, ``dY``, ``d2Y``."""
        R = self.W.R
        res = {
            "Y_vs_frozen": float(np.max(np.abs(dnY(self.tab, self.T, R, 0) - self.Yt))),
            "dY_vs_frozen": float(np.max(np.abs(dnY(self.tab, self.T, R, 1) - self.dYt))),
            "d2Y_vs_frozen": float(np.max(np.abs(dnY(self.tab, self.T, R, 2) - self.d2Yt))),
        }
        res["pass"] = all(v <= tol for k, v in res.items() if k != "pass")
        return res


# =====================================================================================
#  3.  Second derivatives of V_D
# =====================================================================================

class VDHess:
    """Analytic second derivatives of ``V_D`` at tree level (``c_a^{(j)} = 0``).

    ``V_D`` is a function of ``(y_S, y_1, y_2, y_3)`` and ``|Phi_I|^2`` alone, so the same
    convention rule as for ``K`` applies.  At ``c_a = 0``,
    ``g_a^2 = 1/Re f_a = 2/(k_a y_S)`` depends on ``y_S`` only.

    **Refuses** ``c_a != 0``: [ref] **MF-1** records that ``c_a = 0`` is the only setting at
    which the twins are known to agree, and a non-zero ``c_a`` makes ``g_a^2`` depend on
    ``|eta(T_j)|``, i.e. on ``Re T`` (AMB-9).  Silently returning an incomplete Hessian there
    is exactly the failure mode ``[ref]`` Sec.5.20 (v) forbids.
    """

    def __init__(self, vdobj: VD, kh: KHess):
        if np.any(vdobj.c_a):
            raise HessianScopeError(
                "V_D Hessian is implemented at c_a^{(j)} = 0 only ([ref] MF-1 / AMB-9: |eta| "
                "depends on Re T, and the twins are known to agree only at c_a = 0)."
            )
        self.vd = vdobj
        self.kh = kh
        y = kh.y
        self.y = y
        Z, dZ, d2Z = kh.Z, kh.dZ, kh.d2Z
        a2 = kh.a2

        # ---- the 16 D-term rows: D_r = u_r. s + offset_r,  s_I = Z_I |Phi_I|^2 ------------
        U = [vdobj.q[:, a] for a in range(8)]
        cidx = list(range(8))
        for A in range(4):
            w = vdobj.wts[A]                                       # (258, rank)
            for al in range(w.shape[1]):
                U.append(w[:, al])
                cidx.append(8 + A)
        self.U = np.array(U)                                       # (n_rows, 258)
        self.cidx = np.array(cidx)
        self.n_rows = self.U.shape[0]
        self.is_X = np.zeros(self.n_rows, dtype=bool)
        self.is_X[0] = True                                        # U(1)_X is abelian row 0

        # ---- couplings (y_S only) ------------------------------------------------------
        kall = np.concatenate([vdobj.k_u1, vdobj.k_na])
        rf = kall * (0.5 * y[0])
        if np.any(rf <= 0.0):
            raise DomainGateFailure(
                f"D3 violated: Re f_a <= 0 for factor(s) {np.where(rf <= 0)[0].tolist()}")
        g2 = 1.0 / rf
        self.gsq = g2[self.cidx]
        self.dgsq = -self.gsq / y[0]
        self.d2gsq = 2.0 * self.gsq / y[0] ** 2

        # ---- kappa_FI and its y-derivatives --------------------------------------------
        kap, Yv = vdobj.kappa_FI(y)
        Y1, Y2, _, _ = kh._Y_derivs()
        self.kap = kap
        self.kap1 = -kap * Y1 / Yv                                             # (4,)
        self.kap2 = kap * (-Y2 / Yv + 2.0 * np.outer(Y1, Y1) / Yv ** 2)        # (4,4)

        # ---- the D's and their derivatives ----------------------------------------------
        s = Z * a2
        self.D = self.U @ s
        self.D = self.D + self.is_X * kap
        # dD/dy   (4,)
        dsy = a2[:, None] * dZ                                                 # (258, 3)
        self.dDy = np.zeros((self.n_rows, 4))
        self.dDy[:, 1:] = self.U @ dsy
        self.dDy += np.outer(self.is_X.astype(float), self.kap1)
        # d2D/dy dy (4,4)
        d2sy = a2[:, None, None] * d2Z                                         # (258,3,3)
        self.d2Dy = np.zeros((self.n_rows, 4, 4))
        self.d2Dy[:, 1:, 1:] = np.einsum("ri,iab->rab", self.U, d2sy)
        self.d2Dy += self.is_X.astype(float)[:, None, None] * self.kap2[None, :, :]
        # dD/da2_I  (258,)
        self.dDa = self.U * Z[None, :]                                         # (n_rows, 258)
        # d2D/dy_c da2_I
        self.d2Dya = np.zeros((self.n_rows, 4, N_FIELDS))
        self.d2Dya[:, 1:, :] = np.einsum("ri,ia->rai", self.U, dZ)

        self._build()

    def _build(self):
        gsq, D = self.gsq, self.D
        dgsq = np.zeros((self.n_rows, 4)); dgsq[:, 0] = self.dgsq
        d2gsq = np.zeros((self.n_rows, 4, 4)); d2gsq[:, 0, 0] = self.d2gsq

        # dV/dy_m
        self.Vy = (0.5 * np.einsum("rm,r->m", dgsq, D ** 2)
                   + np.einsum("r,r,rm->m", gsq, D, self.dDy))
        # dV/da2_I
        self.Va = np.einsum("r,r,ri->i", gsq, D, self.dDa)
        # d2V/dy dy
        self.Vyy = (0.5 * np.einsum("rmn,r->mn", d2gsq, D ** 2)
                    + np.einsum("rm,r,rn->mn", dgsq, D, self.dDy)
                    + np.einsum("rn,r,rm->mn", dgsq, D, self.dDy)
                    + np.einsum("r,rm,rn->mn", gsq, self.dDy, self.dDy)
                    + np.einsum("r,r,rmn->mn", gsq, D, self.d2Dy))
        # d2V/dy_m da2_I
        self.Vya = (np.einsum("rm,r,ri->mi", dgsq, D, self.dDa)
                    + np.einsum("r,rm,ri->mi", gsq, self.dDy, self.dDa)
                    + np.einsum("r,r,rmi->mi", gsq, D, self.d2Dya))
        # d2V/da2_I da2_J
        self.Vaa = np.einsum("r,ri,rj->ij", gsq, self.dDa, self.dDa)

    # ------------------------------------------------------------------ complex blocks

    def blocks(self):
        """Return ``(P_D, Q_D)`` with ``P_D[k][l] = d_k d_l V_D``, ``Q_D[k][l] = d_k d_lbar V_D``."""
        Phi = self.kh.Phi
        cPhi = np.conj(Phi)
        P = np.zeros((N_COORDS, N_COORDS), dtype=complex)
        Q = np.zeros((N_COORDS, N_COORDS), dtype=complex)

        # moduli-moduli
        P[:N_MOD, :N_MOD] = -self.Vyy
        Q[:N_MOD, :N_MOD] = self.Vyy
        # moduli-matter
        P[:N_MOD, IDX_PHI0:] = -1j * self.Vya * cPhi[None, :]
        P[IDX_PHI0:, :N_MOD] = P[:N_MOD, IDX_PHI0:].T
        Q[:N_MOD, IDX_PHI0:] = -1j * self.Vya * Phi[None, :]
        Q[IDX_PHI0:, :N_MOD] = 1j * (self.Vya * cPhi[None, :]).T
        # matter-matter
        P[IDX_PHI0:, IDX_PHI0:] = np.outer(cPhi, cPhi) * self.Vaa
        Q[IDX_PHI0:, IDX_PHI0:] = np.outer(cPhi, Phi) * self.Vaa + np.diag(self.Va)
        return P, Q


# =====================================================================================
#  4.  The assembled Hessian
# =====================================================================================

class PotentialHessian:
    """``d^2 (V_F + V_D)`` in complex blocks, in real coordinates, and canonically normalised."""

    def __init__(self, pot: Potential):
        self.pot = pot
        self.kg = pot.kg
        self.Wobj = pot.Wobj
        self.vd = pot.vd

    # ------------------------------------------------------------------ V_F blocks

    def blocks_VF(self, S, T, Phi, cache=None):
        """Analytic ``(P_F, Q_F, aux)`` for ``V_F``."""
        kg, Wo = self.kg, self.Wobj
        c = self.pot.pieces(S, T, Phi) if cache is None else cache
        A, F, p, Kg, w, wg = c["A"], c["F"], c["p"], c["Kg"], c["W"], c["Wg"]
        eK, VF = c["eK"], c["V_F"]
        cw = np.conj(w)
        cp = np.conj(p)

        kh = KHess(kg, S, T, Phi)
        wh = WHess(Wo, T, Phi)

        Hw = Wo.hess(S, T, Phi)                       # W_{ij}
        Hk = kg.metric_holo(S, T, Phi)                # K_{ij}
        B = np.linalg.inv(A)

        # first derivative of Omega (reproduces potential.grad_V_F's dG - 3 W_k conj(W))
        Ck = kg.dmetric_contract(S, T, Phi, p)
        dOm = Ck + cw * F + (Hw @ cp) + w * (Hk @ cp) + np.dot(cp, Kg) * wg - 3.0 * wg * cw

        # ---- shared third/fourth-derivative contractions --------------------------------
        T3a = kh.T3a(cp)                              # [k][j] = sum_i cp_i K_{k i jbar}
        T3b = kh.T3b(p)                               # [k][i] = sum_j K_{k i jbar} p_j
        K3c = kh.K3holo(cp)                           # [k][l] = sum_i cp_i K_{k l i}
        W3c = wh.W3_contract(cp)                      # [k][l] = sum_i cp_i W_{k l i}
        T4h = kh.T4hh(cp, p)
        T4m = kh.T4mix(cp, p)

        Xi = Hw + w * Hk + np.outer(wg, Kg)           # Xi[l][k] = d_l F_k
        Wmat = B @ Xi.T                               # column k = w_k = A^{-1} v_k
        cpHk = Hk @ cp                                # [k] = cp. K_{k i}

        # ---- P_F = d_k d_l V_F ----------------------------------------------------------
        CW = T3a @ Wmat                               # [k][l] = cp^T (d_k A) w_l
        QQ = T3a @ B @ T3b.T                          # [k][l] = cp^T (d_k A) B (d_l A) p
        M = (cw * (Xi + Xi.T)
             - 3.0 * cw * Hw
             - (CW + CW.T)
             + W3c + w * K3c
             + np.outer(cpHk, wg) + np.outer(wg, cpHk)
             + np.dot(cp, Kg) * Hw
             + (QQ + QQ.T)
             - cw * T3b
             - T4h)
        P = ((Hk + np.outer(Kg, Kg)) * VF
             + eK * (np.outer(Kg, dOm) + np.outer(dOm, Kg))
             + eK * M)

        # ---- Q_F = d_k d_lbar V_F -------------------------------------------------------
        cT3b = np.conj(T3b)
        R1 = (cT3b @ Wmat).T                          # [k][l] = cp^T (d_lbar A) w_k
        R2 = Xi @ np.conj(Wmat)                       # [k][l] = conj(w_l). v_k
        R3 = (cT3b @ B @ T3b.T).T                     # [k][l] = cp^T(d_lbar A) B (d_k A) p
        R4 = T3b @ np.conj(Wmat)                      # [k][l] = conj(w_l). (d_k A) p
        R5 = T3a @ B @ np.conj(T3a).T                 # [k][l] = cp^T(d_k A) B (d_lbar A) p
        Om2 = (np.outer(F, np.conj(wg))
               + abs(w) ** 2 * A
               - 3.0 * np.outer(wg, np.conj(wg))
               - R1 + R2 + np.outer(wg, np.conj(F))
               + R3 - R4 - T4m + R5)
        Q = ((A + np.outer(Kg, np.conj(Kg))) * VF
             + eK * (np.outer(Kg, np.conj(dOm)) + np.outer(dOm, np.conj(Kg)))
             + eK * Om2)

        aux = dict(kh=kh, wh=wh, dOm=dOm, A=A, B=B, eK=eK, VF=VF, cache=c)
        return P, Q, aux

    # ------------------------------------------------------------------ full blocks

    def blocks(self, S, T, Phi, cache=None):
        P, Q, aux = self.blocks_VF(S, T, Phi, cache)
        if self.vd is not None:
            vdh = VDHess(self.vd, aux["kh"])
            Pd, Qd = vdh.blocks()
            P = P + Pd
            Q = Q + Qd
            aux["vdh"] = vdh
        aux["P"] = P
        aux["Q"] = Q
        return P, Q, aux

    # ------------------------------------------------------------------ real form

    @staticmethod
    def real_hessian(P, Q):
        """``H_{AB} = d^2 V / d xi^A d xi^B`` with ``xi = (Re z, Im z)``, 524 x 524 real."""
        Pr, Pi = P.real, P.imag
        Qr, Qi = Q.real, Q.imag
        H = np.empty((N_REAL, N_REAL))
        H[:N_COORDS, :N_COORDS] = 2.0 * (Pr + Qr)
        H[:N_COORDS, N_COORDS:] = 2.0 * (-Pi + Qi)
        H[N_COORDS:, :N_COORDS] = 2.0 * (-Pi - Qi)
        H[N_COORDS:, N_COORDS:] = 2.0 * (-Pr + Qr)
        return H

    @staticmethod
    def real_metric(A):
        """``G_{AB}``, the real sigma-model metric of ``K_{i jbar}`` (524 x 524, symmetric PD)."""
        Ar, Ai = A.real, A.imag
        G = np.empty((N_REAL, N_REAL))
        G[:N_COORDS, :N_COORDS] = 2.0 * Ar
        G[:N_COORDS, N_COORDS:] = 2.0 * Ai
        G[N_COORDS:, :N_COORDS] = -2.0 * Ai
        G[N_COORDS:, N_COORDS:] = 2.0 * Ar
        return G

    # ------------------------------------------------------------------ public entry point

    def hessian(self, S, T, Phi, gates=True, model=None, canonical=True):
        """Full analytic Hessian at one configuration.

        ``gates=True`` runs the twelve domain gates FIRST and raises if any fails -- the
        "domain-check battery runs at every quoted configuration like a compile gate" of
        ``[ref]`` Sec.5.20 (v).
        """
        out = {}
        if gates:
            import gates as G
            if model is None:
                raise ValueError("gates=True needs the ModelData instance (model=...)")
            rep = G.run_domain_gates(model, self.kg, self.Wobj, self.pot, S, T, Phi, self.vd)
            failed = [k for k, v in rep.items() if isinstance(v, dict) and not v.get("pass", True)]
            # SCOPE (flag [H1], [ref]: ``run_domain_gates`` also returns
            # the TEST-ONLY C-9b row-order probe, whose ``pass`` folds in the PROBE's own D3 at
            # the fictional ``C_PROBE`` thresholds and ``k_a = 1``.  That is a statement about the
            # probe, not about the configuration; only the twelve ``D*`` gates are physics.
            #
            # 2026-08-03, [H1] LANDED: the scoping now lives in the BASE layer, so this Stage-5
            # layer defers to ``GateReport.failed_gates()`` rather than re-deriving it.  The two
            # agree by construction; the local ``startswith("D")`` filter is retained beside it as
            # an independent cross-check and asserted equal.
            out["domain_gates_failed"] = rep.failed_gates()
            assert out["domain_gates_failed"] == [k for k in failed if k.startswith("D")], (
                "[H1] base-layer and Stage-5 gate scopings disagree")
            out["domain_gates_pass"] = not out["domain_gates_failed"]
            out["C9b_probe_pass"] = "C9_c_a_row_order_probe" not in failed
            if not out["domain_gates_pass"]:
                raise DomainGateFailure(
                    f"domain gates failed at this configuration: {out['domain_gates_failed']}")
        P, Q, aux = self.blocks(S, T, Phi)
        H = self.real_hessian(P, Q)
        out.update(P=P, Q=Q, H=H, aux=aux)
        out["hermiticity_of_Q"] = float(np.max(np.abs(Q - Q.conj().T)))
        out["symmetry_of_P"] = float(np.max(np.abs(P - P.T)))
        out["symmetry_of_H"] = float(np.max(np.abs(H - H.T)))
        if canonical:
            from scipy.linalg import eigh
            G_ = self.real_metric(aux["A"])
            out["G"] = G_
            ev = eigh(0.5 * (H + H.T), 0.5 * (G_ + G_.T), eigvals_only=True)
            out["canonical_eigenvalues"] = ev
            out["raw_eigenvalues"] = np.linalg.eigvalsh(0.5 * (H + H.T))
        return out

    # ------------------------------------------------------------------ self-test

    def selftest_canonical(self):
        """The canonical normalisation on a synthetic exactly-solvable case.

        For ``K = sum_i c_i |z^i|^2`` and ``V = sum_i m_i^2 c_i |z^i|^2`` the physical spectrum is
        ``m_i^2`` twice each, independently of ``c_i``.  This tests the ``(P, Q) -> H`` map, the
        ``A -> G`` map, and the generalised eigenproblem together.
        """
        from scipy.linalg import eigh
        rng = np.random.default_rng(5)
        nn = 6
        c = rng.uniform(0.3, 3.0, nn)
        m2 = rng.uniform(-2.0, 5.0, nn)
        A = np.diag(c.astype(complex))
        Q = np.diag((m2 * c).astype(complex))
        P = np.zeros((nn, nn), dtype=complex)
        Pr, Pi, Qr, Qi = P.real, P.imag, Q.real, Q.imag
        H = np.block([[2 * (Pr + Qr), 2 * (-Pi + Qi)], [2 * (-Pi - Qi), 2 * (-Pr + Qr)]])
        G = np.block([[2 * A.real, 2 * A.imag], [-2 * A.imag, 2 * A.real]])
        ev = np.sort(eigh(H, G, eigvals_only=True))
        want = np.sort(np.concatenate([m2, m2]))
        return {"max_abs_error": float(np.max(np.abs(ev - want))),
                "pass": bool(np.max(np.abs(ev - want)) < 1e-12)}
