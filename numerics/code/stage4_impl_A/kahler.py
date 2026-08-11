"""The Kaehler potential K over the 262 regime-O coordinates, and its derivatives to third order.

Frozen source: ``[ref]`` Sec.9.2 == ``data/sp3_vf_terms.json::assembly_contract.K``
(JSON authoritative), which is ``[ref]`` Sec.2.1 restricted to the SP-1 Sec.7.2 regime-O
patch.  There is NO separate ``K_tw``: the 81 blow-up directions ARE among the 258 ``Phi_I``
(SP-1 Sec.4), so adding one would double-count ([C4]).

    K   = - ln Y - sum_a ln y_a + sum_I Z_I |Phi_I|^2 + O(|Phi|^4)
    y_S = -i(S - Sbar) = 2 Im S,   y_a = -i(T_a - Tbar_a) = 2 Im T_a
    Y   = y_S + (1/8 pi^2) sum_a delta_GS^a ln y_a
    Z_I = prod_a (y_a)^{n_I^(a)}                            [branch (beta), n <= 0]

Everything is implemented through the observation that ``K`` depends on the chiral coordinates only
via ``(y_S, y_1, y_2, y_3)`` and ``|Phi_I|^2``.  With

    d/dS   = -i d/dy_S,   d/dSbar   = +i d/dy_S
    d/dT_a = -i d/dy_a,   d/dTbar_a = +i d/dy_a

every holomorphic, antiholomorphic and mixed derivative follows from partial y-derivatives, which
are elementary.  This reproduces the contract's block list exactly (verified in ``selftest``).

INVERSION RULE (binding, SP-3 Sec.9.2): ``K^{I Jbar}`` is the EXACT numerical inverse of the full
262 x 262 Hermitian matrix.  No expansion in ``|Phi|^2``, no block-diagonalisation.  ``[A14]`` records
that this is a REPRODUCIBILITY convention, not a physical-accuracy claim.

``delta_GS^a`` is U4/U13 and is carried as a parameter -- never a number (gate D6).

FROZEN 2026-08-03 -- [ref](``[ref]``).  REFRESHED 2026-08-03 to
``[ref]`` addendum **A-7 -- contract v2 (W4)**, per A-7.8 item 1, as a
dated addendum with superseded wording quoted in place (``[ref]`` Sec.8.6).
Record: ``[ref]``.
"""

from __future__ import annotations

import numpy as np

from loaders import IDX_PHI0, IDX_S, IDX_T, N_COORDS, N_FIELDS

EIGHT_PI2 = 8.0 * np.pi ** 2


class KahlerGeometry:
    """K, its gradient, metric, and the third derivatives the analytic potential gradient needs.

    Moduli index convention inside this class: ``m = 0`` is ``y_S``, ``m = 1, 2, 3`` is ``y_a``.
    This coincides with the binding coordinate ordering of SP-3 Sec.9.1.
    """

    def __init__(self, n_weights: np.ndarray, delta_GS=(0.0, 0.0, 0.0)):
        self.n = np.asarray(n_weights, dtype=float)      # (258, 3), n_I^(a)
        if self.n.shape != (N_FIELDS, 3):
            raise ValueError("weight table must be (258, 3)")
        self.delta_GS = np.asarray(delta_GS, dtype=float)
        if self.delta_GS.shape != (3,):
            raise ValueError("delta_GS must be a 3-vector (U4 parameter)")

    # ------------------------------------------------------------------ scalars

    def y(self, S, T):
        """(y_S, y_1, y_2, y_3) = (2 Im S, 2 Im T_a)."""
        return np.array([2.0 * S.imag] + [2.0 * t.imag for t in T], dtype=float)

    def Y(self, y):
        return y[0] + (1.0 / EIGHT_PI2) * float(np.dot(self.delta_GS, np.log(y[1:])))

    def Z(self, y):
        """Z_I = prod_a y_a^{n_I^(a)}  -- the matter Kaehler metric (diagonal, exactly)."""
        return np.exp(self.n @ np.log(y[1:]))

    # -------------------------------------------------- y-derivatives of Y and f

    def _Y_derivs(self, y):
        """Y and its partials w.r.t. (y_S, y_1..y_3) up to third order, as dense small arrays."""
        d = self.delta_GS
        Y1 = np.zeros(4)
        Y1[0] = 1.0
        Y1[1:] = d / (EIGHT_PI2 * y[1:])
        Y2 = np.zeros((4, 4))
        for a in range(3):
            Y2[1 + a, 1 + a] = -d[a] / (EIGHT_PI2 * y[1 + a] ** 2)
        Y3 = np.zeros((4, 4, 4))
        for a in range(3):
            Y3[1 + a, 1 + a, 1 + a] = 2.0 * d[a] / (EIGHT_PI2 * y[1 + a] ** 3)
        return Y1, Y2, Y3

    def _f_derivs(self, y):
        """f = -ln Y - sum_a ln y_a : partials up to third order in the four y's."""
        Yv = self.Y(y)
        Y1, Y2, Y3 = self._Y_derivs(y)
        f1 = -Y1 / Yv
        f1[1:] -= 1.0 / y[1:]
        f2 = -Y2 / Yv + np.outer(Y1, Y1) / Yv ** 2
        for a in range(3):
            f2[1 + a, 1 + a] += 1.0 / y[1 + a] ** 2
        f3 = -Y3 / Yv
        f3 += (np.einsum("mn,p->mnp", Y2, Y1)
               + np.einsum("mp,n->mnp", Y2, Y1)
               + np.einsum("np,m->mnp", Y2, Y1)) / Yv ** 2
        f3 -= 2.0 * np.einsum("m,n,p->mnp", Y1, Y1, Y1) / Yv ** 3
        for a in range(3):
            f3[1 + a, 1 + a, 1 + a] -= 2.0 / y[1 + a] ** 3
        return f1, f2, f3

    def _Z_derivs(self, y):
        """Z_I and its partials w.r.t. y_a (a = 1..3), up to third order.

        Returns Z (258,), dZ (258, 3), d2Z (258, 3, 3), d3Z (258, 3, 3, 3).
        """
        Z = self.Z(y)
        ya = y[1:]
        n = self.n
        r = n / ya                                    # (258, 3), r_a = n_a / y_a
        dZ = Z[:, None] * r
        d2Z = Z[:, None, None] * (r[:, :, None] * r[:, None, :])
        for a in range(3):
            d2Z[:, a, a] -= Z * n[:, a] / ya[a] ** 2
        # third derivative of prod y^n
        d3Z = Z[:, None, None, None] * (r[:, :, None, None] * r[:, None, :, None]
                                        * r[:, None, None, :])
        for a in range(3):
            d3Z[:, a, a, :] -= Z[:, None] * (n[:, a] / ya[a] ** 2)[:, None] * r
            d3Z[:, a, :, a] -= Z[:, None] * (n[:, a] / ya[a] ** 2)[:, None] * r
            d3Z[:, :, a, a] -= Z[:, None] * (n[:, a] / ya[a] ** 2)[:, None] * r
        for a in range(3):
            d3Z[:, a, a, a] += 2.0 * Z * n[:, a] / ya[a] ** 3
        return Z, dZ, d2Z, d3Z

    # ------------------------------------------------------------------ K and K_I

    def K(self, S, T, Phi):
        y = self.y(S, T)
        Z = self.Z(y)
        return (-np.log(self.Y(y)) - float(np.sum(np.log(y[1:])))
                + float(np.sum(Z * np.abs(Phi) ** 2)))

    def K_grad(self, S, T, Phi):
        """Holomorphic gradient K_i = dK/dz^i, length 262 complex."""
        y = self.y(S, T)
        f1, _, _ = self._f_derivs(y)
        Z, dZ, _, _ = self._Z_derivs(y)
        a2 = np.abs(Phi) ** 2
        g = np.zeros(N_COORDS, dtype=complex)
        # dK/dy_m including the matter piece
        Ky = f1.copy()
        Ky[1:] += dZ.T @ a2
        g[IDX_S] = -1j * Ky[0]
        for a in range(3):
            g[IDX_T[a]] = -1j * Ky[1 + a]
        g[IDX_PHI0:] = Z * np.conj(Phi)
        return g

    # ------------------------------------------------------------------ metric

    def metric(self, S, T, Phi):
        """K_{i jbar}, the full 262 x 262 Hermitian matrix (exact, unexpanded)."""
        y = self.y(S, T)
        _, f2, _ = self._f_derivs(y)
        Z, dZ, d2Z, _ = self._Z_derivs(y)
        a2 = np.abs(Phi) ** 2
        A = np.zeros((N_COORDS, N_COORDS), dtype=complex)
        # moduli-moduli:  d_i d_jbar = + d^2/dy_i dy_j
        M = f2.copy()
        M[1:, 1:] += np.einsum("i,iab->ab", a2, d2Z)
        A[:4, :4] = M
        # T_a - Phibar_I  and its conjugate transpose
        ya = y[1:]
        blk = (-1j) * (Z * self.n.T / ya[:, None]) * Phi[None, :]     # (3, 258)
        A[1:4, IDX_PHI0:] = blk
        A[IDX_PHI0:, 1:4] = blk.conj().T
        # K_{S Phibar_I} = 0 exactly
        # matter block: diagonal, exactly (kahler_sector_matter Sec.5.2)
        A[IDX_PHI0:, IDX_PHI0:] = np.diag(Z.astype(complex))
        return A

    def metric_holo(self, S, T, Phi):
        """K_{i j} (holomorphic-holomorphic second derivative), needed for D_I W derivatives."""
        y = self.y(S, T)
        _, f2, _ = self._f_derivs(y)
        Z, dZ, d2Z, _ = self._Z_derivs(y)
        a2 = np.abs(Phi) ** 2
        H = np.zeros((N_COORDS, N_COORDS), dtype=complex)
        M = f2.copy()
        M[1:, 1:] += np.einsum("i,iab->ab", a2, d2Z)
        H[:4, :4] = -M                                  # (-i)(-i) d^2/dy dy
        ya = y[1:]
        blk = (-1j) * (Z * self.n.T / ya[:, None]) * np.conj(Phi)[None, :]
        H[1:4, IDX_PHI0:] = blk
        H[IDX_PHI0:, 1:4] = blk.T
        # K_{Phi_I Phi_J} = 0, K_{S Phi_I} = 0
        return H

    # ------------------------------------- third derivatives, contracted (for dV/dz)

    def dmetric_contract(self, S, T, Phi, p):
        """Return the length-262 vector  C_k = - conj(p)^T (d_k A) p,  A = K_{i jbar}.

        This is the only way the third derivatives of K enter dV_F/dz^k, via
        ``d_k K^{I Jbar} = - K^{I Lbar} (d_k K_{M Lbar}) K^{M Jbar}``.
        Computed analytically and sparsely: ``d_k A`` has support only where K actually varies.
        """
        y = self.y(S, T)
        _, _, f3 = self._f_derivs(y)
        Z, dZ, d2Z, d3Z = self._Z_derivs(y)
        a2 = np.abs(Phi) ** 2
        ya = y[1:]
        n = self.n
        pm = p[:4]                       # moduli components of p
        pT = p[1:4]
        pP = p[IDX_PHI0:]                # matter components
        cpm = np.conj(pm)
        cpT = np.conj(pT)
        cpP = np.conj(pP)

        out = np.zeros(N_COORDS, dtype=complex)

        # ---- dA/dy_m for m = 0..3 (moduli directions), then d_k = -i dA/dy_k ----
        # (i) moduli-moduli block: f3 + sum_I |Phi_I|^2 d3Z   (Z has no y_S dependence)
        M3 = np.array(f3, dtype=float, copy=True)        # (4,4,4)
        M3[1:, 1:, 1:] += np.einsum("i,iabc->abc", a2, d3Z)
        term_mm = np.einsum("m,mnp,n->p", cpm, M3, pm)   # index p = derivative direction

        # (ii) T_a - Phibar_I block:  A[a][I] = -i Z_I n_I^a Phi_I / y_a
        #      d/dy_c  = -i Phi_I n_I^a [ n_I^c Z_I /(y_c y_a) - delta_ac Z_I / y_a^2 ]
        term_TP = np.zeros(4, dtype=complex)
        term_PT = np.zeros(4, dtype=complex)
        for c in range(3):
            dblk = np.zeros((3, N_FIELDS), dtype=complex)
            for a in range(3):
                dblk[a] = (-1j) * Phi * n[:, a] * (
                    n[:, c] * Z / (ya[c] * ya[a])
                    - (Z / ya[a] ** 2 if a == c else 0.0)
                )
            term_TP[1 + c] = cpT @ (dblk @ pP)
            term_PT[1 + c] = cpP @ (dblk.conj().T @ pT)

        # (iii) matter block:  A[I][I] = Z_I;  d/dy_c = Z_I n_I^c / y_c
        term_PP = np.zeros(4, dtype=complex)
        for c in range(3):
            term_PP[1 + c] = np.sum(np.conj(pP) * (Z * n[:, c] / ya[c]) * pP)

        dA_y = term_mm + term_TP + term_PT + term_PP     # length 4, indexed by y-direction
        out[IDX_S] = -(-1j) * dA_y[0]
        for a in range(3):
            out[IDX_T[a]] = -(-1j) * dA_y[1 + a]

        # ---- d/dPhi_L ----
        # (i) T-T block picks up conj(Phi_L) d2Z_L; (ii) A[a][L] picks up -i Z_L n_L^a / y_a
        quad = np.einsum("a,iab,b->i", cpT, d2Z, pT)      # (258,)
        out[IDX_PHI0:] = -(np.conj(Phi) * quad
                           + (cpT @ ((-1j) * (Z * n.T / ya[:, None]))) * pP)
        return out

    # ------------------------------------------------------------------ self-test

    def selftest(self, S, T, Phi, h=1e-6):
        """Check the analytic K-derivatives against finite differences and the contract blocks."""
        res = {}
        y = self.y(S, T)
        Yv = self.Y(y)
        Z = self.Z(y)
        A = self.metric(S, T, Phi)
        g = self.K_grad(S, T, Phi)

        # contract's closed forms
        res["K_S_vs_contract"] = abs(g[IDX_S] - 1j / Yv)
        exp_T = []
        for a in range(3):
            v = (1j / y[1 + a] + 1j * self.delta_GS[a] / (EIGHT_PI2 * Yv * y[1 + a])
                 - 1j * np.sum(Z * self.n[:, a] * np.abs(Phi) ** 2) / y[1 + a])
            exp_T.append(abs(g[IDX_T[a]] - v))
        res["K_Ta_vs_contract"] = max(exp_T)
        res["K_Phi_vs_contract"] = float(np.max(np.abs(g[IDX_PHI0:] - Z * np.conj(Phi))))
        res["K_SSbar_vs_contract"] = abs(A[0, 0] - 1.0 / Yv ** 2)
        res["K_STbar_vs_contract"] = max(
            abs(A[0, 1 + b] - self.delta_GS[b] / (EIGHT_PI2 * y[1 + b] * Yv ** 2))
            for b in range(3)
        )
        res["K_SPhibar_is_zero"] = float(np.max(np.abs(A[0, IDX_PHI0:])))
        res["matter_block_diagonal"] = float(
            np.max(np.abs(A[IDX_PHI0:, IDX_PHI0:] - np.diag(np.diag(A[IDX_PHI0:, IDX_PHI0:]))))
        )
        res["hermitian"] = float(np.max(np.abs(A - A.conj().T)))

        # FD check of the gradient
        def Kof(z):
            return self.K(z[0], z[1:4], z[4:])
        z0 = np.concatenate(([S], T, Phi)).astype(complex)
        worst = 0.0
        for k in list(range(4)) + [IDX_PHI0, IDX_PHI0 + 7, IDX_PHI0 + 100, N_COORDS - 1]:
            for d in (1.0, 1j):
                zp = z0.copy(); zp[k] += h * d
                zm = z0.copy(); zm[k] -= h * d
                fd = (Kof(zp) - Kof(zm)) / (2 * h)
                an = 2.0 * (g[k] * d).real          # dK along real direction d
                worst = max(worst, abs(fd - an))
        res["grad_vs_FD"] = worst

        # FD check of the metric
        worst = 0.0
        for k in list(range(4)) + [IDX_PHI0, IDX_PHI0 + 33]:
            zp = z0.copy(); zp[k] += h
            zm = z0.copy(); zm[k] -= h
            gp = self.K_grad(zp[0], zp[1:4], zp[4:])
            gm = self.K_grad(zm[0], zm[1:4], zm[4:])
            # dK_j/d(Re z_k) = K_{k jbar}^* + K_{k j};  compare conj-derivative directly
            for d, sgn in ((1.0, 1.0), (1j, 1.0)):
                zp = z0.copy(); zp[k] += h * d
                zm = z0.copy(); zm[k] -= h * d
                gp = self.K_grad(zp[0], zp[1:4], zp[4:])
                gm = self.K_grad(zm[0], zm[1:4], zm[4:])
                fd = (gp - gm) / (2 * h)
                Hh = self.metric_holo(z0[0], z0[1:4], z0[4:])
                an = Hh[k] * d + A[:, k] * np.conj(d)
                worst = max(worst, float(np.max(np.abs(fd - an))))
        res["metric_vs_FD"] = worst
        return res
