"""
Stage 4 -- Implementation B.  The assembled potential V = V_F + V_D over the 262 regime-O
chiral coordinates, in Convention M.

Contract implemented verbatim from the FROZEN sources:
  * [ref]  (field space, K block by block, W, V_F)  and
    data/sp3_vf_terms.json::assembly_contract  (authoritative where the prose differs)
  * [ref]  (V_D, g_a^2 = 1/Re f_a, kappa_FI = delta_GS^X / Y)
  * [ref] (Convention M), Sec.4.1 (branch rule), Sec.4.2 (theta / eps-map)

Binding coordinate order (Sec.9.1):   0 = S;  1,2,3 = T_1,T_2,T_3;  4..261 = F_1..F_258.

Architecture (Implementation B's own choice):
  * `Params`   -- the open parameters that must never be numbers in the physics
                  (delta_GS^a, c_a^(j), k_a, M_s, s_ADS, the U24/U25 symbolic slots,
                  the theta cutoff R).  Defaults are TEST FIXTURE F-A.
  * `Point`    -- one configuration: complex S, T[3], Phi[258].
  * `Model`    -- frozen spectrum + precomputed term index structures; stateless evaluator.
                  Every quantity is returned inside a single `Eval` record so that gates,
                  cross-checks and the gradient all consume exactly one evaluation.

Holomorphy: every routine that DEFINES a term of W lives in `theta.py` and in
`Model._W_and_derivs`; neither contains a conjugation symbol (gate 6).  Conjugation appears only
in Kahler-sector objects (K, Z_I, V_D), which is the category statement [ref]
and [ref] permit.

--------------------------------------------------------------------------------------------
CONTRACT v2 REFRESH 2026-08-03 -- `C-9a`, THE PINNED THRESHOLD ROW ORDER ([ref] MF-1)
--------------------------------------------------------------------------------------------
SUPERSEDED ORDERING, quoted in place [ref] and STRUCK: this implementation indexed
the 12-row threshold array `c_a^{(j)}` as

    rows 0..3  = [SU(4)_hid, SU(3)_hid, SU(3)_c, SU(2)_L],  rows 4..11 = U(1)_1.. U(1)_8

which is the OPPOSITE of implementation A's.  At the fixture `c_a^{(j)} = 0` the disagreement is
EXACTLY ZERO, which is why it survived both blind builds, both self-check suites, the three sealed
points and the 203-point battery; [ref] found it by reading both trees.  Contract v2
(`assembly_contract.threshold_row_ordering`) pins

    [U(1)_1... U(1)_8, SU(4)_hid, SU(3)_hid, SU(3)_c, SU(2)_L],  rows 0..11

and requires it ASSERTED AT LOAD TIME -- done in `Model.__init__` against the contract's own
`binding_order` list.  The SAME order governs `k_a`, `g_a^2 = 1/Re f_a` and every reported
`Re f_a` vector.  NOTHING FROZEN MOVES: every existing number in the stack is at `c_a^{(j)} = 0`,
where the ordering is void -- which is exactly why the probe `C-9b` exists (see `checks.py`).

The probe needs `eta`, so contract v2 pins a NEW convention (flagged as new there and here):
`eta(T) = q^{1/24} prod_{n>=1}(1 - q^n)`, `q = e^{2 pi i T}` -- the same `q` the `Theta` functions
already use -- and `Lambda_j = Re ln eta^2(T_j) = 2 ln|eta(T_j)|`, reported SEPARATELY from
`Re f_a` so an `eta` disagreement is diagnosed as an `eta` disagreement.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from frozen_inputs import IDX_PHI0, N_COORD, N_FIELDS, Spectrum
from theta import C_NONZERO, C_ZERO, dlog_eta2, dedekind_eta, theta_all

EIGHT_PI2 = 8.0 * np.pi ** 2

# ---- C-9a.  THE BINDING 12-ROW ORDER of c_a^{(j)}, k_a, g_a^2 and every reported Re f_a.
#      Asserted against assembly_contract.threshold_row_ordering.binding_order in Model.__init__.
THRESHOLD_ROW_LABELS = ("U(1)_1", "U(1)_2", "U(1)_3", "U(1)_4",
                        "U(1)_5", "U(1)_6", "U(1)_7", "U(1)_8",
                        "SU(4)_hid", "SU(3)_hid", "SU(3)_c", "SU(2)_L")
ROW_U1_0 = 0        # U(1)_m  ->  row ROW_U1_0 + m,  m = 0..7
ROW_NA_0 = 8        # non-abelian factor A -> row ROW_NA_0 + A, A = 0..3 in _NA_FACTORS order


# --------------------------------------------------------------------------------------
# parameters and points
# --------------------------------------------------------------------------------------

@dataclass
class Params:
    """Open parameters.  U4/U13 (delta_GS^a, c_a^(j)), U12 (mass scale), P6 (N_IJK), U24/U25.

    `c_thresh` is (12, 3) IN THE BINDING ROW ORDER `THRESHOLD_ROW_LABELS` (C-9a).
    """
    delta_GS: np.ndarray = field(default_factory=lambda: np.zeros(3))      # delta_GS^a, U4/U13
    c_thresh: np.ndarray = field(default_factory=lambda: np.zeros((12, 3)))  # c_a^{(j)}, U4
    k_nonabelian: float = 1.0                                             # k_a for the 4 NA factors
    M_s: float = 1.0
    s_ADS: int = 0                                                        # existence switch, default OFF
    N_t: complex = 1.0 + 0.0j                                             # P6 slot; fixture value
    theta_R: int = 30
    # U24/U25 symbolic slots, fixture values (NOT rulings -- sp3 Sec.10.1 WARNING)
    THETA_B0: complex = 1.0 + 0.0j
    PHI_W: complex = 1.0 + 0.0j
    kappa_scale: float = 1.0     # U12: 1.0 = kappa_FI ~ M_P^2; (M_s/M_P)^2 = kappa_FI ~ M_s^2


@dataclass
class Point:
    S: complex
    T: np.ndarray      # (3,) complex
    Phi: np.ndarray    # (258,) complex

    @staticmethod
    def from_fixture(S, Re_T, Im_T, scale):
        """The F-A Phi configuration: for F_i (j = i-1), Phi = r e^{i theta},
        r = scale*(1 + (j mod 7)/10), theta = 2 pi (j mod 11)/11."""
        j = np.arange(N_FIELDS)
        r = scale * (1.0 + (j % 7) / 10.0)
        th = 2.0 * np.pi * (j % 11) / 11.0
        return Point(complex(S), np.array(Re_T, dtype=float) + 1j * np.array(Im_T, dtype=float),
                     r * np.exp(1j * th))

    def as_vector(self) -> np.ndarray:
        v = np.empty(N_COORD, dtype=complex)
        v[0] = self.S
        v[1:4] = self.T
        v[4:] = self.Phi
        return v

    @staticmethod
    def from_vector(v: np.ndarray) -> "Point":
        return Point(complex(v[0]), np.array(v[1:4]), np.array(v[4:]))


# --------------------------------------------------------------------------------------
# one full evaluation
# --------------------------------------------------------------------------------------

@dataclass
class Eval:
    point: Point
    y_S: float
    y: np.ndarray            # (3,)
    Y: float
    Z: np.ndarray            # (258,)
    K: float
    K_grad: np.ndarray       # (262,) dK/dz^I
    K_metric: np.ndarray     # (262,262) K_{I Jbar}
    K_hess: np.ndarray       # (262,262) d^2 K / dz^I dz^L  (holomorphic Hessian)
    W: complex
    W_grad: np.ndarray       # (262,)
    W_hess: np.ndarray       # (262,262)
    DW: np.ndarray           # (262,)  D_I W
    Kinv: np.ndarray         # (262,262) inverse of K_metric
    G: float                 # K^{IJbar} D_I W conj(D_J W)
    V_F: float
    D_abelian: np.ndarray    # (8,)
    D_nonabelian: dict       # factor -> (n_cartan,) array
    g2_u1: np.ndarray        # (8,)
    g2_na: np.ndarray        # (4,)
    kappa_FI: float
    V_D: float
    V: float
    theta_cache: tuple       # per plane: (Th0, Thc, dTh0, dThc, ddTh0, ddThc)


# Cartan-diagonal entries of the generators at the highest-weight component of a rep.
# Convention NA-1 (declared, see the report's ambiguity list): a Basis-C multiplet carries ONE
# chiral coordinate in the 262-patch, so its VEV is placed in the rep's highest-weight component.
# H_k = diag(1,..,1,-k,0,..)/sqrt(2k(k+1)) with k ones  (Tr H_j H_k = delta_jk/2).
def _cartan_hw_fund(N):
    return np.array([1.0 / np.sqrt(2.0 * k * (k + 1)) for k in range(1, N)])


def _cartan_hw_sextet_su4():
    # the 6 of SU(4) = antisymmetric [4x4]; highest weight component = e_1 ^ e_2
    h = np.zeros((3, 4))
    for k in range(1, 4):
        c = 1.0 / np.sqrt(2.0 * k * (k + 1))
        v = np.zeros(4)
        v[:k] = c
        v[k] = -k * c
        h[k - 1] = v
    return h[:, 0] + h[:, 1]


_NA_FACTORS = ("SU(4)_hid", "SU(3)_hid", "SU(3)_c", "SU(2)_L")
_NA_N = (4, 3, 3, 2)


def _na_cartan_weights(reps):
    """(4, 258) array: Cartan-generator diagonal entries at each field's highest-weight component."""
    out = np.zeros((4, N_FIELDS, 3))     # up to 3 Cartan generators (SU(4))
    nc = [3, 2, 2, 1]
    for A, (fac, N) in enumerate(zip(_NA_FACTORS, _NA_N)):
        base = _cartan_hw_fund(N)
        for I, rep in enumerate(reps):
            d = rep[A]
            if abs(d) == 1:
                continue
            if abs(d) == N:
                out[A, I, :nc[A]] = base if d > 0 else -base
            elif A == 0 and abs(d) == 6:
                s = _cartan_hw_sextet_su4()
                out[A, I, :3] = s if d > 0 else -s
            else:
                raise ValueError(f"unhandled rep {rep} on factor {fac}")
    return out, nc


class Model:
    def __init__(self, spec: Spectrum, params: Params | None = None):
        self.spec = spec
        self.p = params or Params()

        # ---- C-9a : assert the threshold row order AT LOAD TIME, before any evaluation.
        binding = tuple(spec.sp3["assembly_contract"]["threshold_row_ordering"]["binding_order"])
        if THRESHOLD_ROW_LABELS != binding:
            raise ValueError(
                "C-9a FAILED: this implementation's threshold row labels\n"
                f"  {THRESHOLD_ROW_LABELS}\ndo not equal the contract's binding order\n"
                f"  {binding}\nREFUSING TO RUN (assembly_contract.threshold_row_ordering).")
        if self.p.c_thresh.shape != (12, 3):
            raise ValueError(f"c_thresh must be (12,3) in binding order, got {self.p.c_thresh.shape}")
        self.threshold_row_labels = THRESHOLD_ROW_LABELS

        # ---- the ADOPTED weights.  Named `n_adopted` on the Spectrum so a superseded column
        #      cannot arrive under an adopted name ([ref] MF-5 / [ref].
        self.n = spec.n_adopted                    # (258,3)
        self.q = spec.q_u1                         # (258,8)
        self.levels_u1 = spec.levels_u1            # (8,)
        self.delta_GS_X = spec.delta_GS_X
        self.na_cartan, self.na_ncartan = _na_cartan_weights(spec.reps)

        # surviving trilinears only (the 4 eps_abc rows carry N_t := 0 and are NOT silently dropped)
        self.live = [t for t in spec.terms if t.status.startswith("NONZERO")]
        self.dead = [t for t in spec.terms if not t.status.startswith("NONZERO")]
        assert len(self.live) == 356 and len(self.dead) == 4
        self.leg_idx = np.array([t.legs for t in self.live], dtype=np.int64)      # (356,3)
        # per-term, per-plane factor kind -> integer code 0 = Theta_0, 1 = Theta_c, 2 = constant
        code = {"TH0": 0, "THC": 1, "ONE": 2}
        self.kind = np.array([[code[k] for k in t.plane_kind] for t in self.live], dtype=np.int64)

    # ---------------- Kahler sector ----------------

    def _kahler(self, pt: Point):
        p = self.p
        y_S = 2.0 * pt.S.imag
        y = 2.0 * pt.T.imag
        Y = y_S + (1.0 / EIGHT_PI2) * float(np.dot(p.delta_GS, np.log(y)))
        Z = np.exp(self.n @ np.log(y))                      # prod_a y_a^{n_I^(a)}
        aphi2 = np.abs(pt.Phi) ** 2
        sigma = float(np.dot(Z, aphi2))
        K = -np.log(Y) - float(np.log(y).sum()) + sigma
        return y_S, y, Y, Z, aphi2, sigma, K

    def _K_grad(self, pt, y, Y, Z, aphi2):
        p = self.p
        g = np.zeros(N_COORD, dtype=complex)
        g[0] = 1j / Y
        for a in range(3):
            g[1 + a] = (1j / y[a] + 1j * p.delta_GS[a] / (EIGHT_PI2 * Y * y[a])
                        - 1j * float(np.dot(Z * self.n[:, a], aphi2)) / y[a])
        g[IDX_PHI0:] = Z * np.conj(pt.Phi)
        return g

    def _K_metric(self, pt, y, Y, Z, aphi2):
        p, d = self.p, self.p.delta_GS
        M = np.zeros((N_COORD, N_COORD), dtype=complex)
        M[0, 0] = 1.0 / Y ** 2
        for b in range(3):
            M[0, 1 + b] = d[b] / (EIGHT_PI2 * y[b] * Y ** 2)
            M[1 + b, 0] = np.conj(M[0, 1 + b])
        ZP = Z * aphi2
        for a in range(3):
            for b in range(3):
                v = d[a] * d[b] / (64.0 * np.pi ** 4 * Y ** 2 * y[a] * y[b])
                v += float(np.dot(ZP, self.n[:, a] * self.n[:, b])) / (y[a] * y[b])
                if a == b:
                    v += 1.0 / y[a] ** 2 + d[a] / (EIGHT_PI2 * Y * y[a] ** 2)
                    v -= float(np.dot(ZP, self.n[:, a])) / y[a] ** 2
                M[1 + a, 1 + b] += v
        for a in range(3):
            col = Z * self.n[:, a] * (-1j / y[a]) * pt.Phi          # K_{T_a Phibar_I}
            M[1 + a, IDX_PHI0:] = col
            M[IDX_PHI0:, 1 + a] = np.conj(col)
        M[IDX_PHI0:, IDX_PHI0:] = np.diag(Z.astype(complex))
        return M

    def _K_hess(self, pt, y, Y, Z, aphi2):
        """Holomorphic Hessian d^2K/dz^I dz^L (needed for D_I W derivatives)."""
        d = self.p.delta_GS
        H = np.zeros((N_COORD, N_COORD), dtype=complex)
        dY_dS = -1j
        dY_dT = np.array([-1j * d[c] / (EIGHT_PI2 * y[c]) for c in range(3)])
        # K_S = i/Y
        H[0, 0] = -1j * dY_dS / Y ** 2
        for c in range(3):
            H[0, 1 + c] = -1j * dY_dT[c] / Y ** 2
            H[1 + c, 0] = H[0, 1 + c]
        ZP = Z * aphi2
        for a in range(3):
            for b in range(3):
                v = 0.0 + 0j
                if a == b:
                    v += -1.0 / y[a] ** 2                                   # d/dT_b (i/y_a)
                # d/dT_b [ i d_a /(8pi^2 Y y_a) ]
                v += 1j * d[a] / EIGHT_PI2 * (-dY_dT[b] / (Y ** 2 * y[a])
                                              + (1j if a == b else 0.0) / (Y * y[a] ** 2))
                # d/dT_b [ -i sum_I Z n^a |Phi|^2 / y_a ]
                v += -1j * (float(np.dot(ZP, self.n[:, a] * self.n[:, b])) * (-1j / y[b]) / y[a]
                            + (1j * float(np.dot(ZP, self.n[:, a])) / y[a] ** 2 if a == b else 0.0))
                H[1 + a, 1 + b] += v
        for a in range(3):
            row = -1j * Z * self.n[:, a] * np.conj(pt.Phi) / y[a]           # K_{T_a Phi_L}
            H[1 + a, IDX_PHI0:] = row
            H[IDX_PHI0:, 1 + a] = row
        # K_{Phi_I Phi_L} = 0
        return H

    # ---------------- superpotential ----------------

    def _theta_cache(self, T):
        return tuple(theta_all(T[a], R=self.p.theta_R) for a in range(3))

    def _plane_factors(self, tc):
        """(3,3) arrays f[a, code] and df[a, code]: value and dY/dT_a of each plane factor kind."""
        f = np.zeros((3, 3), dtype=complex)
        df = np.zeros((3, 3), dtype=complex)
        ddf = np.zeros((3, 3), dtype=complex)
        for a in range(3):
            t0, tcs, d0, dc, dd0, ddc = tc[a]
            f[a] = (t0, tcs, 1.0 + 0j)
            df[a] = (d0, dc, 0.0 + 0j)
            ddf[a] = (dd0, ddc, 0.0 + 0j)
        return f, df, ddf

    def _W_and_derivs(self, pt: Point, tc):
        """W_Y, its gradient and its holomorphic Hessian over the 262 coordinates.

        HOLOMORPHIC BLOCK -- no conjugation symbol appears below (gate 6)."""
        f, df, ddf = self._plane_factors(tc)
        idx = np.arange(len(self.live))
        Yv = f[0, self.kind[:, 0]] * f[1, self.kind[:, 1]] * f[2, self.kind[:, 2]]
        Nt = self.p.N_t
        # dY/dT_a
        dY = np.empty((len(self.live), 3), dtype=complex)
        for a in range(3):
            fac = np.ones(len(self.live), dtype=complex)
            for b in range(3):
                fac = fac * (df[b, self.kind[:, b]] if b == a else f[b, self.kind[:, b]])
            dY[:, a] = fac
        # d2Y/dT_a dT_b
        ddY = np.empty((len(self.live), 3, 3), dtype=complex)
        for a in range(3):
            for b in range(3):
                fac = np.ones(len(self.live), dtype=complex)
                for cc in range(3):
                    if cc == a == b:
                        fac = fac * ddf[cc, self.kind[:, cc]]
                    elif cc == a or cc == b:
                        fac = fac * df[cc, self.kind[:, cc]]
                    else:
                        fac = fac * f[cc, self.kind[:, cc]]
                ddY[:, a, b] = fac

        L0, L1, L2 = self.leg_idx[:, 0], self.leg_idx[:, 1], self.leg_idx[:, 2]
        p0, p1, p2 = pt.Phi[L0], pt.Phi[L1], pt.Phi[L2]
        prod = p0 * p1 * p2
        W = complex(np.sum(Nt * Yv * prod))

        gW = np.zeros(N_COORD, dtype=complex)
        for a in range(3):
            gW[1 + a] = np.sum(Nt * dY[:, a] * prod)
        pair = np.stack([p1 * p2, p0 * p2, p0 * p1], axis=1)          # (356,3) other-two products
        np.add.at(gW, IDX_PHI0 + self.leg_idx.ravel(), (Nt * Yv[:, None] * pair).ravel())

        HW = np.zeros((N_COORD, N_COORD), dtype=complex)
        for a in range(3):
            for b in range(3):
                HW[1 + a, 1 + b] = np.sum(Nt * ddY[:, a, b] * prod)
        for a in range(3):
            contrib = Nt * dY[:, a][:, None] * pair                     # (356,3)
            np.add.at(HW, (1 + a, IDX_PHI0 + self.leg_idx.ravel()), contrib.ravel())
            np.add.at(HW, (IDX_PHI0 + self.leg_idx.ravel(), 1 + a), contrib.ravel())
        # d2W/dPhi_L dPhi_M : the remaining leg
        third = np.stack([p2, p1, p0], axis=1)                          # partner of (0,1),(0,2),(1,2)
        pairs = [(0, 1, 2), (0, 2, 1), (1, 2, 0)]
        for (i, j, k) in pairs:
            v = Nt * Yv * pt.Phi[self.leg_idx[:, k]]
            np.add.at(HW, (IDX_PHI0 + self.leg_idx[:, i], IDX_PHI0 + self.leg_idx[:, j]), v)
            np.add.at(HW, (IDX_PHI0 + self.leg_idx[:, j], IDX_PHI0 + self.leg_idx[:, i]), v)
        return W, gW, HW, Yv, dY

    def W_ADS(self, pt: Point, det_M: complex = 1e-3):
        """The ONE ADS term (SU(4)_hid, C2 - N_f = 1, lambda_S = 4 pi k_4).  NOT a racetrack.
        Returned for the Sec.10.4 fixture arithmetic; enters W only when s_ADS = 1."""
        k4 = self.p.k_nonabelian
        C2_minus_Nf = 1.0
        expo = np.exp(2j * np.pi * (4.0 * np.pi * k4) * pt.S)
        eta_fac = 1.0 + 0j
        for j in range(3):
            c = self.p.c_thresh[ROW_NA_0 + 0, j]        # SU(4)_hid, C-9a binding order
            if c != 0.0:
                eta_fac = eta_fac * dedekind_eta(pt.T[j]) ** (-2.0 * c)
        return C2_minus_Nf * self.p.M_s ** 3 * expo * eta_fac * det_M

    # ---------------- D-terms ----------------

    def _re_f(self, pt: Point, k_a: float, c_row: np.ndarray) -> float:
        """Re f_a = k_a Im S + (1/8 pi^2) sum_j c_a^{(j)} Lambda_j,  Lambda_j = 2 ln|eta(T_j)|.

        Written as (1/16 pi^2) * c * 4 ln|eta| = (1/8 pi^2) * c * Lambda -- identical, and kept in
        that form so the frozen tree's arithmetic is unchanged by the C-9 pin.
        """
        v = k_a * pt.S.imag
        for j in range(3):
            if c_row[j] != 0.0:
                v += (1.0 / (16.0 * np.pi ** 2)) * c_row[j] * 4.0 * np.log(abs(dedekind_eta(pt.T[j])))
        return v

    # ---- C-9 support: the 12-vector in the BINDING row order, and Lambda_j reported separately.

    def lambda_j(self, pt: Point) -> list:
        """Lambda_j = Re ln eta^2(T_j) = 2 ln|eta(T_j)|.  NEW PIN, contract v2 (A-7.2)."""
        return [2.0 * float(np.log(abs(dedekind_eta(pt.T[j])))) for j in range(3)]

    def re_f_vector(self, pt: Point, k_override=None, c_override=None) -> np.ndarray:
        """(12,) Re f_a in the binding order `THRESHOLD_ROW_LABELS`.

        `k_override` (scalar or length-12) and `c_override` (12,3) exist FOR THE C-9b PROBE ONLY;
        with both None this returns the production/fixture vector.  The physics fixture stays at
        c_a^{(j)} = 0 -- the probe never touches it.
        """
        c = self.p.c_thresh if c_override is None else np.asarray(c_override, dtype=float)
        if c.shape != (12, 3):
            raise ValueError("c must be (12,3) in binding order")
        if k_override is None:
            k = np.concatenate([self.levels_u1, np.full(4, self.p.k_nonabelian)])
        else:
            k = np.full(12, float(k_override)) if np.isscalar(k_override) \
                else np.asarray(k_override, dtype=float)
        return np.array([self._re_f(pt, k[a], c[a]) for a in range(12)])

    def _V_D(self, pt, y, Y, Z, aphi2):
        p = self.p
        kappa = p.kappa_scale * self.delta_GS_X / Y
        x = Z * aphi2                                                    # the current density
        D = self.q.T @ x                                                 # (8,)
        D[0] += kappa                                                    # a = X is the first U(1)
        # C-9a binding order: U(1)_m is row ROW_U1_0 + m; factor A is row ROW_NA_0 + A
        g2 = np.array([1.0 / self._re_f(pt, self.levels_u1[m], p.c_thresh[ROW_U1_0 + m])
                       for m in range(8)])
        V = 0.5 * float(np.dot(g2, D ** 2))
        g2na = np.array([1.0 / self._re_f(pt, p.k_nonabelian, p.c_thresh[ROW_NA_0 + A])
                         for A in range(4)])
        Dna = {}
        for A, fac in enumerate(_NA_FACTORS):
            nc = self.na_ncartan[A]
            DA = self.na_cartan[A, :, :nc].T @ x                          # (nc,)
            Dna[fac] = DA
            V += 0.5 * g2na[A] * float(np.dot(DA, DA))
        return V, D, Dna, g2, g2na, kappa

    # ---------------- assembly ----------------

    def evaluate(self, pt: Point) -> Eval:
        y_S, y, Y, Z, aphi2, sigma, K = self._kahler(pt)
        Kg = self._K_grad(pt, y, Y, Z, aphi2)
        M = self._K_metric(pt, y, Y, Z, aphi2)
        Hk = self._K_hess(pt, y, Y, Z, aphi2)
        tc = self._theta_cache(pt.T)
        W, gW, HW, _, _ = self._W_and_derivs(pt, tc)
        if self.p.s_ADS:
            raise NotImplementedError(
                "s_ADS = 1 requires the meson field-space extension and a declared det Mcal; "
                "neither is available in the frozen stack (U26, U27).  sp3 Sec.9.3.")
        DW = gW + Kg * W
        Kinv = np.linalg.inv(M)
        u = Kinv @ DW
        G = float(np.real(np.vdot(DW, u)))
        eK = float(np.exp(K))
        V_F = eK * (G - 3.0 * abs(W) ** 2)
        V_D, D8, Dna, g2, g2na, kappa = self._V_D(pt, y, Y, Z, aphi2)
        return Eval(point=pt, y_S=y_S, y=y, Y=Y, Z=Z, K=K, K_grad=Kg, K_metric=M, K_hess=Hk,
                    W=W, W_grad=gW, W_hess=HW, DW=DW, Kinv=Kinv, G=G, V_F=V_F,
                    D_abelian=D8, D_nonabelian=Dna, g2_u1=g2, g2_na=g2na, kappa_FI=kappa,
                    V_D=V_D, V=V_F + V_D, theta_cache=tc)

    # ---------------- analytic gradient ----------------

    def grad_V(self, ev: Eval) -> np.ndarray:
        """dV/dz^L for all 262 holomorphic coordinates (V real  =>  dV/dzbar = conj)."""
        return self.grad_V_F(ev) + self.grad_V_D(ev)

    def _dM_dy(self, ev: Eval, which: int):
        """d K_{I Jbar} / d y  for which = -1 (y_S) or a in {0,1,2} (y_a).  Sparse pieces returned
        as (block4x4, T_Phi rows (3,258), Phi diagonal (258,))."""
        p, d = self.p, self.p.delta_GS
        y, Y, Z, pt = ev.y, ev.Y, ev.Z, ev.point
        aphi2 = np.abs(pt.Phi) ** 2
        ZP = Z * aphi2
        dY = 1.0 if which == -1 else d[which] / (EIGHT_PI2 * y[which])
        dZ = np.zeros(N_FIELDS) if which == -1 else Z * self.n[:, which] / y[which]
        dZP = dZ * aphi2
        B = np.zeros((4, 4), dtype=complex)
        B[0, 0] = -2.0 * dY / Y ** 3
        for b in range(3):
            t = d[b] / EIGHT_PI2 * (-2.0 * dY / (y[b] * Y ** 3))
            if which == b:
                t += d[b] / EIGHT_PI2 * (-1.0 / (y[b] ** 2 * Y ** 2))
            B[0, 1 + b] = t
            B[1 + b, 0] = np.conj(t)
        for a in range(3):
            for b in range(3):
                v = 0.0 + 0j
                v += d[a] * d[b] / (64.0 * np.pi ** 4) * (-2.0 * dY / (Y ** 3 * y[a] * y[b]))
                if which == a:
                    v += d[a] * d[b] / (64.0 * np.pi ** 4) * (-1.0 / (Y ** 2 * y[a] ** 2 * y[b]))
                if which == b:
                    v += d[a] * d[b] / (64.0 * np.pi ** 4) * (-1.0 / (Y ** 2 * y[a] * y[b] ** 2))
                v += float(np.dot(dZP, self.n[:, a] * self.n[:, b])) / (y[a] * y[b])
                if which == a:
                    v += -float(np.dot(ZP, self.n[:, a] * self.n[:, b])) / (y[a] ** 2 * y[b])
                if which == b:
                    v += -float(np.dot(ZP, self.n[:, a] * self.n[:, b])) / (y[a] * y[b] ** 2)
                if a == b:
                    if which == a:
                        v += -2.0 / y[a] ** 3
                    v += d[a] / EIGHT_PI2 * (-dY / (Y ** 2 * y[a] ** 2))
                    if which == a:
                        v += d[a] / EIGHT_PI2 * (-2.0 / (Y * y[a] ** 3))
                    v += -float(np.dot(dZP, self.n[:, a])) / y[a] ** 2
                    if which == a:
                        v += 2.0 * float(np.dot(ZP, self.n[:, a])) / y[a] ** 3
                B[1 + a, 1 + b] += v
        TP = np.zeros((3, N_FIELDS), dtype=complex)
        for a in range(3):
            col = dZ * self.n[:, a] * (-1j / y[a]) * pt.Phi
            if which == a:
                col = col + Z * self.n[:, a] * (1j / y[a] ** 2) * pt.Phi
            TP[a] = col
        return B, TP, dZ

    def grad_V_F(self, ev: Eval) -> np.ndarray:
        pt, M, Kinv, DW, W = ev.point, ev.K_metric, ev.Kinv, ev.DW, ev.W
        Kg, Hk, gW, HW = ev.K_grad, ev.K_hess, ev.W_grad, ev.W_hess
        u = Kinv @ DW
        eK = np.exp(ev.K)
        G, absW2 = ev.G, abs(W) ** 2
        out = np.zeros(N_COORD, dtype=complex)

        # term 1: e^K K_L (G - 3|W|^2)
        out += eK * Kg * (G - 3.0 * absW2)

        # dG/dz^L = -u^dag (dM/dz^L) u  +  sum_J conj(u_J) d_L(D_J W)  +  conj(W) D_L W
        dG = np.zeros(N_COORD, dtype=complex)

        uS, uT, uP = u[0], u[1:4], u[4:]
        u4 = u[:4]
        for L, which in ((0, -1), (1, 0), (2, 1), (3, 2)):
            B, TP, dZ = self._dM_dy(ev, which)
            val = np.vdot(u4, B @ u4)
            val += 2.0 * np.real(np.vdot(uT, TP @ uP))
            val += float(np.dot(dZ, np.abs(uP) ** 2))
            dG[L] += -(-1j) * val          # d/dz = (-i) d/dy; minus sign from -u^dag dM u
        # Phi directions: dM/dPhi_L touches only (T,T) and (T, Phibar_L)
        Z, y = ev.Z, ev.y
        aphi_bar = np.conj(pt.Phi)
        quad = np.zeros(N_FIELDS, dtype=complex)
        for a in range(3):
            for b in range(3):
                coef = self.n[:, a] * self.n[:, b] / (y[a] * y[b])
                if a == b:
                    coef = coef - self.n[:, a] / y[a] ** 2
                quad += np.conj(uT[a]) * uT[b] * Z * coef
        dG[IDX_PHI0:] += -(aphi_bar * quad)
        for a in range(3):
            dG[IDX_PHI0:] += -(np.conj(uT[a]) * (-1j * Z * self.n[:, a] / y[a]) * uP)

        # sum_J conj(u_J) [ W_{JL} + K_{JL} W + K_J W_L ]
        cu = np.conj(u)
        dG += cu @ HW                       # sum_J conj(u_J) W_{JL}
        dG += (cu @ Hk) * W                 # sum_J conj(u_J) K_{JL} * W
        dG += np.dot(cu, Kg) * gW           # (sum_J conj(u_J) K_J) * W_L
        dG += np.conj(W) * DW               # from d_L conj(D_J W) = K_{L Jbar} conj(W)

        out += eK * (dG - 3.0 * np.conj(W) * gW)
        return out

    def grad_V_D(self, ev: Eval) -> np.ndarray:
        """dV_D/dz^L.  V_D = 1/2 sum_a g_a^2 D_a^2 + 1/2 sum_A g_A^2 sum_alpha (D_A^alpha)^2.

        Reproduces [ref] in the chiral coordinates:
        the y_S piece is -1/4 sum_a k_a g_a^4 D_a^2 - g_X^2 D_X kappa_FI / Y."""
        p = self.p
        pt, y, Y, Z = ev.point, ev.y, ev.Y, ev.Z
        aphi2 = np.abs(pt.Phi) ** 2
        out = np.zeros(N_COORD, dtype=complex)
        D8, g2, kappa = ev.D_abelian, ev.g2_u1, ev.kappa_FI

        # ---- source (Phi) directions:  dD_a/dPhi_L = q_L^a Z_L conj(Phi_L)
        w = Z * np.conj(pt.Phi)
        out[IDX_PHI0:] += w * (self.q @ (g2 * D8))
        for A, fac in enumerate(_NA_FACTORS):
            nc = self.na_ncartan[A]
            out[IDX_PHI0:] += w * (self.na_cartan[A, :, :nc] @ (ev.g2_na[A] * ev.D_nonabelian[fac]))

        # ---- Kahler-moduli directions: D through Z_I and (a = X) through kappa_FI(Y);
        #      g_a^2 through Re f_a's threshold ln|eta|^4 (c_a^{(j)} is U4, zero at tree level)
        for L, c in ((1, 0), (2, 1), (3, 2)):
            dZ = Z * self.n[:, c] / y[c]                      # dZ/dy_c
            dx = dZ * aphi2
            dD = self.q.T @ dx
            dD[0] += -kappa * (p.delta_GS[c] / EIGHT_PI2) / (Y * y[c])
            val = float(np.dot(g2 * D8, dD))
            for A, fac in enumerate(_NA_FACTORS):
                nc = self.na_ncartan[A]
                val += ev.g2_na[A] * float(np.dot(ev.D_nonabelian[fac],
                                                  self.na_cartan[A, :, :nc].T @ dx))
            out[L] += (-1j) * val                              # d/dT_c = (-i) d/dy_c
            # threshold response of g_a^2 (exactly zero at c_a^{(j)} = 0)
            dle = dlog_eta2(pt.T[c])
            for m in range(8):
                cc = p.c_thresh[ROW_U1_0 + m, c]
                if cc:
                    out[L] += -0.5 * g2[m] ** 2 * D8[m] ** 2 * (cc / (16.0 * np.pi ** 2)) * dle
            for A, fac in enumerate(_NA_FACTORS):
                cc = p.c_thresh[ROW_NA_0 + A, c]
                if cc:
                    DA = ev.D_nonabelian[fac]
                    out[L] += -0.5 * ev.g2_na[A] ** 2 * float(np.dot(DA, DA)) * \
                        (cc / (16.0 * np.pi ** 2)) * dle

        # ---- dilaton: kappa_FI(Y) and Re f_a = k_a Im S
        out[0] += (-1j) * (g2[0] * D8[0] * (-kappa / Y))
        for m in range(8):
            out[0] += (-1j) * (-0.25) * self.levels_u1[m] * g2[m] ** 2 * D8[m] ** 2
        for A, fac in enumerate(_NA_FACTORS):
            DA = ev.D_nonabelian[fac]
            out[0] += (-1j) * (-0.25) * p.k_nonabelian * ev.g2_na[A] ** 2 * float(np.dot(DA, DA))
        return out
