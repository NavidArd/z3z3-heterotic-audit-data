"""The superpotential W over the 262 regime-O coordinates.

    W = W_Y + s_ADS * W_ADS + [ W_EXC_ABSENT_IN_REGIME_O ]

per ``[ref]`` Sec.9.3 == ``sp3_vf_terms.json::assembly_contract.W`` (JSON authoritative).

**Default: ``s_ADS = 0``, so ``W = W_Y`` alone** -- SP-3 Sec.6.4 / Sec.8.3 (``U26``): ``N_f = 3``
needs 10 lifted flavours and the frozen ceiling is ``rank M_{SU(4)} <= 9``; at that ceiling the
hidden sector supplies no superpotential term at all, and ``SU(3)_hid`` has none at any order.
Setting ``s_ADS = 1`` additionally requires the meson field-space extension and a declared
``det Mcal`` -- neither is in the frozen stack (``U26``, ``U27``).  The switch is therefore left OFF
and the reason is recorded, as the Stage-4 briefing requires.

``W_Y`` is a homogeneous cubic in the 258 ``Phi_I`` with T-dependent coefficients:

    W_Y = sum_{t in 356} N_t Y_t(T) Phi_I Phi_J Phi_K,
    Y_t(T) = prod_{a = 1..3} (plane-a dressing factor of row t).

No symmetry factor (SP-3 Sec.9.3: no repeated leg in any row, no repeated triple).
The four ``VANISHES_IDENTICALLY_eps_abc`` rows are omitted (equivalently ``N_t := 0``); they are
kept in the table with their reason.

``N_t`` is **P6 / DEFERRED D1** and is a named symbolic slot: it is a free complex parameter keyed by
``N_slot``, never a number.  ``U25`` (the 57 weight-gap plane slots) is likewise carried as the named
symbolic parameter ``PHI_W2_a``.  The test fixture F-A assigns arbitrary constants to both; that is a
fixture, not a ruling (SP-3 Sec.10.1 WARNING).

Convention M / branch rule (``[ref]`` Sec.4.1): the only exponential here is
``exp(2 pi i Q(lambda) T_a)`` with ``Q > 0``.  No ``conj``/``.real``/``.imag``/``abs`` appears in any
routine that defines a term of W (gate 6).

FROZEN 2026-08-03 -- [ref](``[ref]``).  REFRESHED 2026-08-03 to
``[ref]`` addendum **A-7 -- contract v2 (W4)**, per A-7.8 item 1, as a
dated addendum with superseded wording quoted in place (``[ref]`` Sec.8.6).
Record: ``[ref]``.
"""

from __future__ import annotations

import numpy as np

import theta as _th
from loaders import IDX_PHI0, IDX_S, IDX_T, N_COORDS, N_FIELDS

# ------------------------------------------------------------------ dressing-factor decoding

#: value assigned to each symbolic plane-factor family by TEST FIXTURE F-A.
#:
#: SUPERSEDED UNDER CONTRACT v1, QUOTED IN PLACE [ref]:
#:     "THETA_B1": "THETA0",   # THETA_B1_a = const * Theta_0(T_a),  required weight 1
#: Under contract v2 (W4) all 540 class-B slots require weight **0**, and a holomorphic weight-0
#: Gamma(3) form is a constant ([PF-1], dim M_0 = 1): ``THETA_B1_a.value = 1``.  This is the ONLY
#: change the re-issue makes to ``W``.  The frozen table no longer emits a ``THETA_B1_`` string at
#: all -- asserted in ``TermTable.selftest``.
FIXTURE_F_A = {
    "THETA_B1": "ONE",        # contract v2: THETA_B1_a = 1  (was const * Theta_0(T_a))
    "THETA_B0": "ONE",        # THETA_B0_a = 1
    "PHI": "ONE",             # PHI_W2_a = 1  (the symbolic_parameters block groups all 57
                              #  C2_weightGAP slots -- PHI_W2_* and PHI_W-1_* -- under PHI_W2_a)
}

_KIND_ONE = 0
_KIND_TH0 = 1
_KIND_THC = 2

#: contract v2 (A-7.1) added a MACHINE-READABLE plane-factor enum, ``planes[a].fixture_factor_kind``,
#: precisely so that two implementations no longer have to agree on how to parse a sentence.  THIS
#: IS NOW THE BINDING SOURCE; the prose ``theta_factor`` string is retained as an independent
#: cross-validator (1068 non-moot slots must agree, checked in ``TermTable.__init__``).
#: ``null`` marks the 12 moot slots inside the four eps_abc-vanishing rows: those rows carry
#: ``N_t := 0`` and are omitted from ``W_Y``, so no factor is ever consumed there.  A consumer that
#: reads a non-null kind on such a row is assembling a row it should not be assembling.
FIXTURE_KIND_ENUM = {"CONST_1": _KIND_ONE, "THETA_0": _KIND_TH0, "THETA_C": _KIND_THC}

#: census over all 1080 plane slots, contract v2 A-7.1
FIXTURE_KIND_CENSUS = {"THETA_C": 306, "THETA_0": 162, "CONST_1": 600, None: 12}


def _decode_plane_factor(theta_factor: str, plane: int, fixture: dict):
    """Map a frozen ``planes[a].theta_factor`` string to (kind, plane_index).

    Recognised families, exhaustively (checked in ``TermTable.selftest``):
        '1'                 -> constant 1                (class C0, weight 0, Liouville)
        'Theta_0(T_a)'      -> Theta_0                   (class A, coset c = 0)
        'Theta_c(T_a)'      -> Theta_c                   (class A, coset c != 0)
        'THETA_B1_a = ...'  -> symbolic, weight 1        (class B)
        'THETA_B0_a = ...'  -> symbolic, weight 0        (class B)
        'PHI_W2_a  [...]'   -> symbolic, U25 weight gap  (class C2)
        'PHI_W-1_a [...]'   -> symbolic, U25 weight gap  (class C2)
    """
    s = theta_factor.strip()
    if s == "1":
        return _KIND_ONE, plane - 1
    if s.startswith("Theta_0(T_"):
        return _KIND_TH0, int(s[10]) - 1
    if s.startswith("Theta_c(T_"):
        return _KIND_THC, int(s[10]) - 1
    if s.startswith("THETA_B1_"):
        fam = fixture["THETA_B1"]
    elif s.startswith("THETA_B0_"):
        fam = fixture["THETA_B0"]
    elif s.startswith("PHI_"):
        fam = fixture["PHI"]
    else:
        raise ValueError(f"unrecognised plane factor {s!r}")
    a = plane - 1
    return ({"ONE": _KIND_ONE, "THETA0": _KIND_TH0, "THETAC": _KIND_THC}[fam], a)


class TermTable:
    """The 360 frozen trilinears, decoded once into arrays."""

    def __init__(self, sp3: dict, fixture: dict = None, include_vanishing: bool = False):
        self.fixture = dict(FIXTURE_F_A if fixture is None else fixture)
        rows = sp3["terms"]
        self.all_rows = rows
        legs, kinds, ids, slots = [], [], [], []
        self.n_vanishing = 0
        #: contract-v2 enum vs prose-string cross-validation, accumulated over all 1080 slots
        self.kind_census = {}
        self.kind_disagreements = []
        for r in rows:
            vanishes = r["amplitude_status"].startswith("VANISHES")
            for p in r["planes"]:
                enum = p.get("fixture_factor_kind", "__MISSING__")
                self.kind_census[enum] = self.kind_census.get(enum, 0) + 1
                if enum is None:
                    # the 12 moot slots: null BY DESIGN, and only on a vanishing row
                    if not vanishes:
                        self.kind_disagreements.append(
                            (r["term_id"], p["plane"], "null kind on a SURVIVING row"))
                    continue
                if enum not in FIXTURE_KIND_ENUM:
                    self.kind_disagreements.append((r["term_id"], p["plane"], f"kind {enum!r}"))
                    continue
                by_string, _ = _decode_plane_factor(p["theta_factor"], p["plane"], self.fixture)
                if FIXTURE_KIND_ENUM[enum] != by_string:
                    self.kind_disagreements.append(
                        (r["term_id"], p["plane"],
                         f"enum {enum} vs string {p['theta_factor']!r}"))
            if vanishes:
                self.n_vanishing += 1
                if not include_vanishing:
                    continue
            legs.append([int(l[2:]) - 1 for l in r["legs"]])          # 0-based field index
            kk = [0, 0, 0]
            for p in r["planes"]:
                # BINDING: the machine-readable enum, not the prose string (contract v2 A-7.1)
                kk[p["plane"] - 1] = FIXTURE_KIND_ENUM[p["fixture_factor_kind"]]
            kinds.append(kk)
            ids.append(r["term_id"])
            slots.append(r["Y_dressing"]["N_slot"])
        if self.kind_disagreements:
            raise ValueError(
                "contract-v2 plane-factor enum disagrees with the prose theta_factor on "
                f"{len(self.kind_disagreements)} slot(s): {self.kind_disagreements[:5]}"
            )
        self.legs = np.array(legs, dtype=int)            # (n_t, 3)
        self.kinds = np.array(kinds, dtype=int)          # (n_t, 3)
        self.term_ids = ids
        self.N_slots = slots
        self.n_terms = len(ids)
        #: N_t, the P6 slot.  A free complex parameter per row -- NEVER a number from physics.
        self.N = np.ones(self.n_terms, dtype=complex)    # fixture F-A value

    # ---------------------------------------------------------------- dressing

    def plane_factors(self, T, R=_th.DEFAULT_R, order=0):
        """(3, 3) array f[kind][a] of plane-factor values (or their ``order``-th T-derivative)."""
        out = np.zeros((3, 3), dtype=complex)
        for a in range(3):
            out[_KIND_ONE, a] = 1.0 if order == 0 else 0.0
            out[_KIND_TH0, a] = _th.theta0(T[a], R, order)
            out[_KIND_THC, a] = _th.thetac(T[a], R, order)
        return out

    def Y(self, T, R=_th.DEFAULT_R):
        """Y_t(T) for every retained row."""
        f = self.plane_factors(T, R, 0)
        idx = np.arange(3)
        return f[self.kinds[:, 0], 0] * f[self.kinds[:, 1], 1] * f[self.kinds[:, 2], 2]

    def dY(self, T, R=_th.DEFAULT_R):
        """dY_t/dT_a, shape (n_t, 3)."""
        f0 = self.plane_factors(T, R, 0)
        f1 = self.plane_factors(T, R, 1)
        v0 = np.stack([f0[self.kinds[:, a], a] for a in range(3)], axis=1)
        v1 = np.stack([f1[self.kinds[:, a], a] for a in range(3)], axis=1)
        out = np.empty_like(v0)
        for a in range(3):
            prod = v1[:, a].copy()
            for b in range(3):
                if b != a:
                    prod = prod * v0[:, b]
            out[:, a] = prod
        return out

    def d2Y(self, T, R=_th.DEFAULT_R):
        """d^2 Y_t/dT_a dT_b, shape (n_t, 3, 3)."""
        f0 = self.plane_factors(T, R, 0)
        f1 = self.plane_factors(T, R, 1)
        f2 = self.plane_factors(T, R, 2)
        v = [np.stack([fk[self.kinds[:, a], a] for a in range(3)], axis=1)
             for fk in (f0, f1, f2)]
        out = np.zeros((self.n_terms, 3, 3), dtype=complex)
        for a in range(3):
            for b in range(3):
                prod = np.ones(self.n_terms, dtype=complex)
                for c in range(3):
                    deg = (1 if c == a else 0) + (1 if c == b else 0)
                    prod = prod * v[deg][:, c]
                out[:, a, b] = prod
        return out

    # ---------------------------------------------------------------- self-test

    def selftest(self, sp3):
        res = {}
        rows = sp3["terms"]
        res["n_rows"] = len(rows)
        res["n_vanishing"] = self.n_vanishing
        res["n_retained"] = self.n_terms
        # no repeated leg in any row; no repeated triple  (SP-3 Sec.9.3 no_symmetry_factor)
        seen = set()
        rep_leg = 0
        for r in rows:
            L = tuple(sorted(r["legs"]))
            if len(set(r["legs"])) != 3:
                rep_leg += 1
            seen.add(L)
        res["rows_with_repeated_leg"] = rep_leg
        res["distinct_triples"] = len(seen)
        # dressing-class census must reproduce the frozen 468 / 540 / 72
        cen = {}
        for r in rows:
            for p in r["planes"]:
                cen[p["dressing_class"]] = cen.get(p["dressing_class"], 0) + 1
        res["class_census"] = cen
        res["census_matches_frozen"] = (cen == {k: v for k, v in
                                                sp3["dressing_class_census"].items()})
        # ---- contract v2: the machine-readable plane-factor enum -------------------------
        res["fixture_kind_census"] = {str(k): v for k, v in self.kind_census.items()}
        res["fixture_kind_census_matches_A7_1"] = (
            self.kind_census == FIXTURE_KIND_CENSUS)
        res["enum_vs_prose_string_disagreements"] = len(self.kind_disagreements)
        # A-7.1: under W4 the 450 THETA_B1 slots became constants; the string must be GONE
        n_b1 = sum(1 for r in rows for p in r["planes"]
                   if p["theta_factor"].strip().startswith("THETA_B1_"))
        res["legacy_THETA_B1_strings_remaining"] = n_b1
        res["THETA_B1_slots_declared_by_contract"] = (
            sp3["symbolic_parameters"]["THETA_B1_a"]["count"])
        res["THETA_B1_value_under_v2"] = sp3["symbolic_parameters"]["THETA_B1_a"]["value"]
        res["pass"] = (res["census_matches_frozen"] and res["fixture_kind_census_matches_A7_1"]
                       and res["enum_vs_prose_string_disagreements"] == 0 and n_b1 == 0
                       and res["n_retained"] == 356 and res["n_vanishing"] == 4)
        return res


# ------------------------------------------------------------------ the ADS term

class ADSTerm:
    """The single ``SU(4)_hid`` ADS term -- carried behind an existence switch, DEFAULT OFF.

    ``[ref]`` Sec.6.1 (frozen):

        W_ADS = (C2 - N_f) * M_s^3 * exp( 2 pi i * 4 pi k_4 * S ) * prod_j eta(T_j)^{-2 c_4^{(j)}}
                * mfrak,

    with ``C2 - N_f = 1`` (NOT ``C2 = 4``: ``8 pi^2 / C2`` is the pure-SYM ``N_f = 0`` special case,
    which this model cannot reach -- ``[C9]``), so ``lambda_S = 4 pi k_4 ~ 12.566``.
    ``mfrak = det Mcal`` is an EXTERNAL SYMBOL (``U27``: the composite-meson Kaehler metric is not in
    the frozen stack).  ``c_4^{(j)}`` is ``U4`` and is a parameter, never a number.

    **BINDING (SP-3 Sec.6.1): a two-exponential racetrack must not be implemented.**  There is no
    second exponent: ``SU(3)_hid`` has no condensate at any order, and ``N_1/N_2`` is undefined for
    MSSM61.  This class contains exactly one exponential.
    """

    C2 = 4
    N_f = 3

    def __init__(self, k4=1.0, c4=(0.0, 0.0, 0.0), M_s=1.0, mfrak=1e-3):
        self.k4 = float(k4)
        self.c4 = np.asarray(c4, dtype=float)
        self.M_s = float(M_s)
        self.mfrak = complex(mfrak)          # external symbol; NOT derived here
        self.lambda_S = 4.0 * np.pi * self.k4

    def eta_factor(self, T):
        """prod_j eta(T_j)^{-2 c_4^{(j)}} -- unity at the U4 default c_4 = 0."""
        if not np.any(self.c4):
            return 1.0 + 0.0j
        out = 1.0 + 0.0j
        for j in range(3):
            out = out * _dedekind_eta(T[j]) ** (-2.0 * self.c4[j])
        return out

    def W(self, S, T):
        pref = (self.C2 - self.N_f) * self.M_s ** 3
        return pref * np.exp(2j * np.pi * self.lambda_S * S) * self.eta_factor(T) * self.mfrak

    def dW_dS(self, S, T):
        return 2j * np.pi * self.lambda_S * self.W(S, T)


def _dedekind_eta(tau, nmax=60):
    q = np.exp(2j * np.pi * tau)
    prod = 1.0 + 0.0j
    for n in range(1, nmax + 1):
        prod = prod * (1.0 - q ** n)
    return np.exp(1j * np.pi * tau / 12.0) * prod


# ------------------------------------------------------------------ assembled W

class Superpotential:
    """``W``, its gradient and its Hessian over the 262 coordinates."""

    def __init__(self, table: TermTable, s_ADS: int = 0, ads: ADSTerm = None,
                 R: int = _th.DEFAULT_R):
        self.table = table
        self.s_ADS = int(s_ADS)
        self.ads = ads if ads is not None else ADSTerm()
        self.R = R
        #: recorded reason the switch is OFF, as the briefing requires
        self.s_ADS_reason = (
            "s_ADS = 0 (default, SP-3 Sec.8.3 U26): N_f = 3 requires 10 lifted flavours while the "
            "frozen ceiling is rank M_{SU(4)} <= 9; at that ceiling the hidden sector supplies no "
            "superpotential term at all (N_f = 4 is the quantum-deformed constraint, N_f = 5 is "
            "s-confinement whose W vanishes on the classical F-flat locus), and SU(3)_hid has none "
            "at any order.  Turning it on would additionally require the meson field-space "
            "extension (U27) and a declared det Mcal, neither of which is in the frozen stack.  "
            "Conditional on the frozen ceiling; not a choice among excluded_terms C1-C5."
        )
        self.marker_W_exc = "W_EXC_ABSENT_IN_REGIME_O"

    # ------------------------------------------------------------- values

    def _leg_products(self, Phi):
        L = self.table.legs
        p = Phi[L]                                  # (n_t, 3)
        triple = p[:, 0] * p[:, 1] * p[:, 2]
        return p, triple

    def W(self, S, T, Phi):
        Yt = self.table.Y(T, self.R)
        _, triple = self._leg_products(Phi)
        w = complex(np.sum(self.table.N * Yt * triple))
        if self.s_ADS:
            w = w + self.ads.W(S, T)
        return w

    def grad(self, S, T, Phi):
        """dW/dz^i, length 262."""
        tab = self.table
        Yt = tab.Y(T, self.R)
        dYt = tab.dY(T, self.R)
        p, triple = self._leg_products(Phi)
        g = np.zeros(N_COORDS, dtype=complex)
        # dW/dT_a
        coef = tab.N * triple
        for a in range(3):
            g[IDX_T[a]] = np.sum(coef * dYt[:, a])
        # dW/dPhi_L
        w = tab.N * Yt
        contrib = np.empty((tab.n_terms, 3), dtype=complex)
        contrib[:, 0] = w * p[:, 1] * p[:, 2]
        contrib[:, 1] = w * p[:, 0] * p[:, 2]
        contrib[:, 2] = w * p[:, 0] * p[:, 1]
        acc = np.zeros(N_FIELDS, dtype=complex)
        for j in range(3):
            np.add.at(acc, tab.legs[:, j], contrib[:, j])
        g[IDX_PHI0:] = acc
        if self.s_ADS:
            g[IDX_S] += self.ads.dW_dS(S, T)
        return g

    def hess(self, S, T, Phi):
        """d^2 W/dz^i dz^j, 262 x 262 (symmetric)."""
        tab = self.table
        Yt = tab.Y(T, self.R)
        dYt = tab.dY(T, self.R)
        d2Yt = tab.d2Y(T, self.R)
        p, triple = self._leg_products(Phi)
        H = np.zeros((N_COORDS, N_COORDS), dtype=complex)
        coef = tab.N * triple
        # T-T
        for a in range(3):
            for b in range(3):
                H[IDX_T[a], IDX_T[b]] = np.sum(coef * d2Yt[:, a, b])
        # T-Phi
        w = tab.N
        pair = np.empty((tab.n_terms, 3), dtype=complex)
        pair[:, 0] = p[:, 1] * p[:, 2]
        pair[:, 1] = p[:, 0] * p[:, 2]
        pair[:, 2] = p[:, 0] * p[:, 1]
        for a in range(3):
            acc = np.zeros(N_FIELDS, dtype=complex)
            c = w * dYt[:, a]
            for j in range(3):
                np.add.at(acc, tab.legs[:, j], c * pair[:, j])
            H[IDX_T[a], IDX_PHI0:] = acc
            H[IDX_PHI0:, IDX_T[a]] = acc
        # Phi-Phi : for each row, the three ordered pairs of distinct legs
        c = w * Yt
        rows, cols, vals = [], [], []
        for j in range(3):
            for k in range(3):
                if j == k:
                    continue
                other = 3 - j - k
                rows.append(tab.legs[:, j])
                cols.append(tab.legs[:, k])
                vals.append(c * p[:, other])
        rows = np.concatenate(rows); cols = np.concatenate(cols)
        vals = np.concatenate(vals)
        blk = np.zeros((N_FIELDS, N_FIELDS), dtype=complex)
        np.add.at(blk, (rows, cols), vals)
        H[IDX_PHI0:, IDX_PHI0:] = blk
        if self.s_ADS:
            H[IDX_S, IDX_S] += (2j * np.pi * self.ads.lambda_S) * self.ads.dW_dS(S, T)
        return H

    # ------------------------------------------------------------- gradings

    def graded(self, S, T, Phi):
        """Return {degree in Phi: W_d}, used by cross-check C-5."""
        out = {3: complex(np.sum(self.table.N * self.table.Y(T, self.R)
                                 * self._leg_products(Phi)[1]))}
        if self.s_ADS:
            out[0] = self.ads.W(S, T)         # moduli-only piece at this switch position
        return out
