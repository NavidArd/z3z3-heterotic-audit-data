"""The D-term potential V_D, per ``[ref]`` Sec.3.2 (FROZEN, Gate SP PASS).

                 8                            4
    V_D  =  1/2 sum g_a^2 D_a^2   +   1/2 sum g_A^2 sum_alpha (D_A^alpha)^2
                a=1                        A=1

    D_a       = sum_I q_I^a Z_I(T, Tbar) |Phi_I|^2 + delta_{a,X} kappa_FI(S, T)      a = 1..8
    D_A^alpha = sum_I Z_I Phibar_I T^alpha_{(A)} Phi_I                               A = 4 factors
    g_a^2     = 1 / Re f_a                                                            (Sec.3.1, THE TIE)
    Re f_a    = k_a Im S + (1/16 pi^2) sum_j c_a^{(j)} ln |eta(T_j)|^4
    kappa_FI  = delta_GS^X / Y,   delta_GS^X = Tr Q_X/(96 pi^2) = 5/pi^2

Levels (SP-2 Sec.1.3 / Sec.3.1 as amended by Gate SP blocking **B1**: ``k = 2 (t. t)``):
``k_m = (80, 12, 268, 20904, 728, 1680, 40, 60)`` for the eight U(1)s -- **k_X = 80** -- and
``k_A = 1`` for the four non-abelian factors.  ``c_a^{(j)}`` is **U4** and defaults to 0 (tree level);
it may never be a number from disk (gate D6).

``kappa_FI``'s mass-scale arrangement is the **U12 residue** and is carried explicitly, both ways
(``sp2`` Sec.5.3): it decides whether the D-flat solutions sit inside the truncation ``Z_I`` is built
from.  Nothing here picks an arrangement.

**Domain gate D3** (``Re f_a > 0`` for every factor) is raised, not silently returned.

REFRESHED 2026-08-03 to contract v2 (SP-3 addendum **A-7**):

* **C-9a / MF-1.** The 12-row ordering is now an explicit label vector, ``VD.ROW_LABELS``, asserted
  against the contract's ``threshold_row_ordering.binding_order`` at construction -- i.e. at load
  time, before any evaluation.  The order is unchanged (it is the one A always used and the one the
  contract pinned); what is new is that it is now **stated and testable**.
* **C-9b.** ``probe_C9b`` injects the test-only asymmetric ``C_PROBE`` and reports ``Lambda_j``
  separately from ``Re f_a``, so an ``eta``-convention disagreement is diagnosed as such rather than
  misread as an ordering failure.  ``eta(T) = q^{1/24} prod_{n>=1}(1 - q^n)``, ``q = exp(2 pi i T)``
  -- the same ``q`` the ``Theta`` functions use (new pin, A-7.2).
* **eta on the FULL complex ``T``.** Superseded behaviour, quoted in place: ``Re_f`` previously
  evaluated ``|eta|`` from ``y_a = 2 Im T_a`` alone, i.e. on the imaginary axis.  ``|eta|`` is *not*
  ``Re T``-independent (only 1-periodic in it), so at a point with ``Re T != 0`` -- P3 -- that is
  wrong in the 7th digit.  It was invisible because the physics fixture has ``c_a^{(j)} = 0``, where
  the whole term drops.  ``Re_f`` now takes the full ``T``.
* **MF-2.** ``(M_s/M_P)^2 = 2.89e-4`` is no longer a module literal: it is a constructor parameter
  whose default is read from the frozen contract.

FROZEN 2026-08-03 -- [ref](``[ref]``).  REFRESHED 2026-08-03 to
``[ref]`` addendum **A-7 -- contract v2 (W4)**, per A-7.8 item 1, as a
dated addendum with superseded wording quoted in place (``[ref]`` Sec.8.6).
Record: ``[ref]``.
"""

from __future__ import annotations

import numpy as np

from loaders import IDX_PHI0, IDX_S, IDX_T, N_COORDS, N_FIELDS, THRESHOLD_ROW_ORDER

EIGHT_PI2 = 8.0 * np.pi ** 2
SIXTEEN_PI2 = 16.0 * np.pi ** 2

#: SUPERSEDED module literal, quoted in place ([ref] MF-2).  Until 2026-08-03 this read
#:     MS_OVER_MP = 1.7e-2
#: as a hard-coded constant in A's source, against a free caller parameter in B.  It is now a
#: constructor parameter; this name survives only as the documented fallback and is asserted
#: against the contract's defined value.
MS_OVER_MP_FALLBACK = 1.7e-2


class DomainGateFailure(RuntimeError):
    pass


# ------------------------------------------------------------------ non-abelian Cartan weights

def _su_n_fundamental_weights(N):
    """Cartan weights of the N states of the SU(N) fundamental, normalisation Tr(T^a T^b) = d^ab/2.

    Generators H_k = diag(1,..., 1, -k, 0,...)/sqrt(2 k (k+1)), k = 1.. N-1.
    Returns an (N, N-1) array.
    """
    W = np.zeros((N, N - 1))
    for k in range(1, N):
        norm = 1.0 / np.sqrt(2.0 * k * (k + 1))
        for s in range(N):
            if s < k:
                W[s, k - 1] = norm
            elif s == k:
                W[s, k - 1] = -k * norm
    return W


def _highest_weight(signed_rep_entry, factor_N):
    """Cartan weight vector of the highest-weight state of the rep denoted by ``signed_rep_entry``.

    orbifolder's convention: ``1`` singlet, ``N`` fundamental, ``-N`` antifundamental,
    ``6`` the SU(4) rank-2 antisymmetric (self-conjugate; [ref].
    """
    d = abs(signed_rep_entry)
    if d == 1:
        return np.zeros(factor_N - 1)
    Wf = _su_n_fundamental_weights(factor_N)
    if d == factor_N:
        w = Wf[0]
        return -w if signed_rep_entry < 0 else w
    if factor_N == 4 and d == 6:
        return Wf[0] + Wf[1]
    raise ValueError(f"unsupported rep {signed_rep_entry} of SU({factor_N})")


class VD:
    """The assembled D-term potential over the 258 matter multiplets."""

    #: (SU(4)_hid, SU(3)_hid, SU(3)_c, SU(2)_L)
    NONABELIAN_N = (4, 3, 3, 2)

    #: **C-9a, BINDING.** Rows 0..11 of ``c_a^{(j)}``, ``k_a``, ``g_a^2`` and every reported
    #: ``Re f_a``.  Asserted against the contract in ``__init__``.
    ROW_LABELS = THRESHOLD_ROW_ORDER

    def __init__(self, model, delta_GS=(0.0, 0.0, 0.0), c_a=None,
                 k_u1=None, k_nonabelian=None, u12="M_P", ms_over_mp=None):
        self.model = model
        self.n = model.n                                   # (258, 3)
        self.q = model.q                                   # (258, 8)
        self.delta_GS = np.asarray(delta_GS, dtype=float)
        self.k_u1 = np.asarray(model.levels_u1 if k_u1 is None else k_u1, dtype=float)
        self.k_na = np.asarray(model.levels_nonabelian if k_nonabelian is None
                               else k_nonabelian, dtype=float)
        # c_a^{(j)}: U4, tree-level default 0 for all 12 factors
        self.c_a = np.zeros((12, 3)) if c_a is None else np.asarray(c_a, dtype=float)
        if self.c_a.shape != (12, 3):
            raise ValueError("c_a must be (12, 3) in the C-9a binding row order")
        self.delta_GS_X = model.delta_GS_X
        if u12 not in ("M_P", "M_s"):
            raise ValueError("u12 arrangement must be 'M_P' or 'M_s'")
        self.u12 = u12

        # ---- C-9a: assert the row ordering AT LOAD TIME, before any evaluation --------------
        binding = tuple(model.sp3["assembly_contract"]["threshold_row_ordering"]["binding_order"])
        if tuple(self.ROW_LABELS) != binding:
            raise ValueError(
                f"C-9a: VD.ROW_LABELS {tuple(self.ROW_LABELS)} != contract binding order {binding}"
            )
        if len(self.k_u1) != 8 or len(self.k_na) != 4:
            raise ValueError("C-9a: the level vector must be 8 U(1) rows then 4 non-abelian rows")
        self.C9a = {"labels": list(self.ROW_LABELS), "n_rows": 12,
                    "asserted_against_contract": True, "asserted_at": "VD construction (load time)",
                    "level_vector_layout": "concat(k_u1[8], k_na[4]) -- same order", "pass": True}

        # ---- MF-2: the U12 M_s literal is a PARAMETER, defaulted from the contract ----------
        d12 = (model.sp3["assembly_contract"]["domain_gates"]
               ["gate_reports_at_the_quoted_configurations"][0]["D12_U12_arrangement"]
               ["arrangements"]["kappa_FI ~ M_s^2"]["MF_2_defined_value_of_the_literal"])
        self.ms_over_mp_sq = float(d12["(M_s/M_P)^2"]) if ms_over_mp is None else float(ms_over_mp) ** 2
        self.ms_over_mp = float(np.sqrt(self.ms_over_mp_sq))
        self.MF2 = {"(M_s/M_P)^2": self.ms_over_mp_sq, "M_s/M_P": self.ms_over_mp,
                    "source": "contract v2 defined value ([ref] MF-2); carried as a parameter",
                    "agrees_with_superseded_module_literal":
                        abs(self.ms_over_mp - MS_OVER_MP_FALLBACK) < 1e-12}
        # highest-weight Cartan vectors per multiplet, per non-abelian factor
        self.wts = []
        for A, N in enumerate(self.NONABELIAN_N):
            self.wts.append(np.array([_highest_weight(r[A], N) for r in model.rep]))

    # ------------------------------------------------------------------ pieces

    def kappa_FI(self, y):
        Y = y[0] + (1.0 / EIGHT_PI2) * float(np.dot(self.delta_GS, np.log(y[1:])))
        k = self.delta_GS_X / Y
        if self.u12 == "M_s":
            k = k * self.ms_over_mp_sq
        return k, Y

    @staticmethod
    def Lambda(T):
        """``Lambda_j = Re ln eta^2(T_j) = 2 ln|eta(T_j)|`` on the FULL complex ``T_j``.

        Reported separately from ``Re f_a`` (contract v2, A-7.2) so that an ``eta``-convention
        disagreement is diagnosed as an ``eta`` disagreement, not as a row-ordering failure.
        """
        return np.array([2.0 * np.log(abs(_dedekind_eta(complex(T[j])))) for j in range(3)])

    def Re_f(self, y, T=None):
        """``Re f_a`` for all 12 factors, in the C-9a BINDING row order.

            Re f_a = k_a Im S + (1/8 pi^2) sum_j c_a^{(j)} Lambda_j,   Lambda_j = 2 ln|eta(T_j)|.

        (Identical to the ``(1/16 pi^2) sum_j c_a^{(j)} ln|eta(T_j)|^4`` of ``sp2`` Sec.3.1.)
        ``T`` is required whenever ``c_a != 0``: ``|eta|`` is 1-periodic in ``Re T`` but NOT
        independent of it -- see the module docstring.
        """
        ImS = 0.5 * y[0]
        k = np.concatenate([self.k_u1, self.k_na])
        rf = k * ImS
        if np.any(self.c_a):
            if T is None:
                raise ValueError(
                    "Re_f needs the full complex T once c_a != 0: |eta| depends on Re T. "
                    "Evaluating eta on the imaginary axis is the SUPERSEDED behaviour."
                )
            rf = rf + (self.c_a @ self.Lambda(T)) / EIGHT_PI2
        return rf

    # ---------------------------------------------------------------- C-9b, the ordering probe

    #: TEST-ONLY asymmetric threshold array, ``C_PROBE[a][j] = 3a + j + 1`` (SP-3 A-7.2).  NOT a
    #: value of ``U4`` and NEVER physics: it exists solely so that the row ORDER is testable while
    #: the physics fixture stays at ``c_a^{(j)} = 0``.
    C_PROBE = np.array([[3 * a + j + 1 for j in range(3)] for a in range(12)], dtype=float)

    def probe_C9b(self, S, T):
        """Run the ordering probe: ``k_a = 1`` on all 12 rows, ``c_a^{(j)} := C_PROBE``.

        Returns ``Lambda_j`` and the twelve ``Re f_a`` in the binding row order, plus the
        discriminating property (all 12 row sums distinct) that makes the probe a test of the
        ORDER rather than of the arithmetic.
        """
        probe = VD(self.model, delta_GS=self.delta_GS, c_a=self.C_PROBE,
                   k_u1=np.ones(8), k_nonabelian=np.ones(4), u12=self.u12)
        y = np.array([2.0 * S.imag] + [2.0 * t.imag for t in T])
        lam = self.Lambda(T)
        rf = probe.Re_f(y, T)
        sums = self.C_PROBE.sum(axis=1)
        return {
            "row_order": list(self.ROW_LABELS),
            "k_a": 1.0,
            "C_PROBE_row_sums": [float(s) for s in sums],
            "row_sums_all_distinct": len(set(sums.tolist())) == 12,
            "Lambda_j": [float(x) for x in lam],
            "Re_f_a_probe": [float(x) for x in rf],
            "uniform_step": float(rf[1] - rf[0]),
            "D3_still_satisfied_under_the_probe": bool(np.all(rf > 0)),
            "eta_convention": "eta(T) = q^{1/24} prod_{n>=1}(1 - q^n), q = exp(2 pi i T)",
            "scope": "TEST-ONLY.  The physics fixture stays at c_a^{(j)} = 0.",
        }

    def g2(self, y, T=None):
        rf = self.Re_f(y, T)
        if np.any(rf <= 0.0):
            raise DomainGateFailure(
                f"D3 violated: Re f_a <= 0 for factor(s) {np.where(rf <= 0)[0].tolist()}"
            )
        return 1.0 / rf

    def Z(self, y):
        return np.exp(self.n @ np.log(y[1:]))

    def D_terms(self, y, Phi):
        """(D_abelian[8], D_nonabelian list of arrays)."""
        Z = self.Z(y)
        a2 = np.abs(Phi) ** 2
        src = Z * a2
        Dab = self.q.T @ src
        kap, _ = self.kappa_FI(y)
        Dab = Dab.copy()
        Dab[0] += kap                                     # U(1)_X is index 0
        Dna = [w.T @ src for w in self.wts]
        return Dab, Dna

    def V(self, S, T, Phi):
        y = np.array([2.0 * S.imag] + [2.0 * t.imag for t in T])
        g2 = self.g2(y, T)
        Dab, Dna = self.D_terms(y, Phi)
        v = 0.5 * float(np.sum(g2[:8] * Dab ** 2))
        for A in range(4):
            v += 0.5 * float(g2[8 + A] * np.sum(Dna[A] ** 2))
        return v

    # ------------------------------------------------------------------ gradient

    def grad(self, S, T, Phi):
        """Holomorphic gradient dV_D/dz^k, length 262 (V_D real: d_kbar V = conj(d_k V))."""
        y = np.array([2.0 * S.imag] + [2.0 * t.imag for t in T])
        Z = self.Z(y)
        a2 = np.abs(Phi) ** 2
        g2 = self.g2(y, T)
        Dab, Dna = self.D_terms(y, Phi)
        kap, Y = self.kappa_FI(y)
        n = self.n
        ya = y[1:]

        # ---- d/d|Phi_L|^2
        dV_da2 = (self.q @ (g2[:8] * Dab)) * Z
        for A in range(4):
            dV_da2 = dV_da2 + g2[8 + A] * (self.wts[A] @ Dna[A]) * Z

        # ---- d/dy_c  (c = 1..3) and d/dy_S
        dV_dy = np.zeros(4)
        src = Z * a2
        for c in range(3):
            dsrc = src * n[:, c] / ya[c]
            dDab = self.q.T @ dsrc
            dDab = dDab.copy()
            dDab[0] += -kap * (self.delta_GS[c] / EIGHT_PI2) / (Y * ya[c])
            val = float(np.sum(g2[:8] * Dab * dDab))
            for A in range(4):
                val += g2[8 + A] * float(np.dot(Dna[A], self.wts[A].T @ dsrc))
            # d g^2 / d y_c is zero at tree level (c_a = 0); the U4 term is carried below
            if np.any(self.c_a):
                dRef = self._dRe_f_dy(y, T)[:, 1 + c]
                dg2 = -(g2 ** 2) * dRef
                val += 0.5 * float(np.sum(dg2[:8] * Dab ** 2))
                for A in range(4):
                    val += 0.5 * dg2[8 + A] * float(np.sum(Dna[A] ** 2))
            dV_dy[1 + c] = val
        # y_S: kappa and Re f
        dkap_dyS = -kap / Y
        val = g2[0] * Dab[0] * dkap_dyS
        kall = np.concatenate([self.k_u1, self.k_na])
        dg2_dyS = -(g2 ** 2) * (0.5 * kall)
        val += 0.5 * float(np.sum(dg2_dyS[:8] * Dab ** 2))
        for A in range(4):
            val += 0.5 * dg2_dyS[8 + A] * float(np.sum(Dna[A] ** 2))
        dV_dy[0] = val

        out = np.zeros(N_COORDS, dtype=complex)
        out[IDX_S] = -1j * dV_dy[0]
        for a in range(3):
            out[IDX_T[a]] = -1j * dV_dy[1 + a]
        out[IDX_PHI0:] = dV_da2 * np.conj(Phi)
        return out

    def _dRe_f_dy(self, y, T=None):
        """d Re f_a / d(y_S, y_1..y_3), the 12 x 4 array in the binding row order."""
        d = np.zeros((12, 4))
        kall = np.concatenate([self.k_u1, self.k_na])
        d[:, 0] = 0.5 * kall
        if not np.any(self.c_a):
            return d
        if T is None:
            raise ValueError("_dRe_f_dy needs the full complex T once c_a != 0 (see Re_f)")
        Tc = np.asarray(T, dtype=complex)
        h = 1e-6
        for j in range(3):
            # y_j = 2 Im T_j, so d/dy_j = (1/2) d/d(Im T_j) at fixed Re T_j
            Tp = Tc.copy(); Tp[j] += 1j * h
            Tm = Tc.copy(); Tm[j] -= 1j * h
            dLam = (2.0 * np.log(abs(_dedekind_eta(Tp[j])))
                    - 2.0 * np.log(abs(_dedekind_eta(Tm[j])))) / (2 * h) * 0.5
            d[:, 1 + j] = self.c_a[:, j] * dLam / EIGHT_PI2
        return d


def _dedekind_eta(T, nmax=200):
    """``eta(T) = q^{1/24} prod_{n>=1}(1 - q^n)``, ``q = exp(2 pi i T)`` -- the SAME ``q`` the
    ``Theta`` functions use.  Pinned by contract v2 (SP-3 A-7.2); the frozen contract never needed
    an ``eta`` convention because ``c_a`` was 0 everywhere.  Valid on the full upper half plane,
    not merely the imaginary axis.
    """
    T = complex(T)
    q = np.exp(2j * np.pi * T)
    prod = 1.0 + 0.0j
    for m in range(1, nmax + 1):
        prod = prod * (1.0 - q ** m)
    return np.exp(1j * np.pi * T / 12.0) * prod
