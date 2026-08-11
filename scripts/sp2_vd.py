"""
SP-2 — the D-term potential `V_D`
for MSSM61 on T^6/(Z_3 x Z_3), in Convention M (`[ref]` §1.1).

WHAT THIS SCRIPT IS
    The computational half of `[ref]`.  It (i) re-parses the
    frozen raw orbifolder block from scratch, (ii) rebuilds the 258 x 8 U(1) charge
    matrix independently of every existing rebuild parser, (iii) reconstructs the
    eight U(1) generators in the E8 x E8 weight lattice and hence the U(1) LEVEL
    MATRIX k_mn (which is what ties g_a^2 to Re f_a for the abelian factors),
    (iv) assembles V_D, and (v) runs the check battery the work order requires.

CATEGORY STATEMENT (made once, so no gate is mis-applied; cf.
`[ref]` §1.1).  `V_D` is a *scalar-potential* quantity built
from the KAEHLER potential and the real parts of the gauge kinetic functions.  It is
a function of the chiral coordinates AND their conjugates and is therefore *not*
holomorphic — legitimately so.  The seven-gate battery of `[ref]` §4.1
governs `W` and only `W`.  Gates 5 and 6 are therefore NOT run on the V_D routines
(`.real`, `abs`, and conjugation are correct there).  What IS run, in `checks_gates`,
is the branch/holomorphy battery on the one place an exponential enters the V_D chain
at all: `eta(T_j)` inside `Re f_a`, via `q = exp(2 pi i T)`.

CONVENTIONS FIXED ONCE, HERE [ref](i)):
    * chiral coordinates in the upper half plane; y_z = -i(z - zbar) = 2 Im z.
    * gauge:  V_a real vector superfield, chiral parameter Lambda_a,
                  Phi_I -> exp(-sum_a q_I^a Lambda_a) Phi_I,
                  V_a   -> V_a + Lambda_a + Lambdabar_a,
              so K_matter = sum_I Z_I Phibar_I exp(sum_a q_I^a V_a) Phi_I is invariant.
    * Green-Schwarz for the anomalous U(1)_X:  S -> S + i delta_GS^X Lambda_X,
              which makes  Y_X = -i(S - Sbar) - delta_GS^X V_X + (GS-T terms)  invariant.
    * D_a  ==  dK/dV_a at V=0;  V_D = (1/2) sum_ab [(Re f)^-1]^ab D_a D_b.
    * charges q are orbifolder's printed normalization; the level is
                  k_a = 2 (t_a. t_a),
      computed in the SAME normalization, so the physical, rescaling-invariant object
      is q_I^a q_J^a / k_a (verified in `check_rescaling_invariance`).
      THE CONVERSION IS NOT FREE AND IS NOT ASSUMED.  It is the unique conversion
      compatible with the single index normalisation
                  sum_{p in R} (p. t)^2  =  T(R). k                        (*)
      used for the abelian AND the non-abelian channels alike, and (*) is verified on
      MSSM61's OWN level-1 SU(2)_L and SU(3)_c roots in `level_conversion_check`,
      which runs BEFORE any level is used [ref](i), charter §1.1).
      [AMENDED 2026-08-03 by Gate SP, blocking amendments B1+B2: this pass previously
      declared "index = q^2/2 with k = t.t", i.e. both sides of (*) halved.  That
      pairing leaves every abelian GS ratio A_m/k_m unchanged and so is invisible to
      checks B3/B4, while the non-abelian channels were run UNHALVED — two conventions
      side by side.  It produced k_X = 40 and the retracted correction [C6].
      The frozen k_X = 80 of [ref] is CORRECT.]

NOTHING DOWNSTREAM OF THE RAW BLOCK IS READ AS INPUT.  The only frozen *results*
imported by hand are (a) the branch-(beta) modular-weight RULE of
`[ref]` §2.4 (re-implemented here from the rule, not copied
from the emitted table) and (b) the untwisted plane-of-descent assignment of §2.3
(field-name ranges), both of which are cross-checked against counts computed here.

Run:  python sp2_vd.py           (writes../data/sp2_vd.json)
"""

from __future__ import annotations

import os
import re
import json
import math
import cmath
from fractions import Fraction
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)
from _pkg import data_path, out_path
RAW = data_path("mssm61_raw_block.txt")
OUT = out_path("sp2_vd.json")

PI = math.pi
TWOPI = 2.0 * math.pi

# ---------------------------------------------------------------------------
# 0.  Independent parser
# ---------------------------------------------------------------------------

# summary listing row:  "    3 (  4, -3,  1,  1)_l  U(1) : (... )"      (no name)
# detail  listing row:  "    3 (  4, -3,  1,  1)_l  U(1) : (... )  F_41 " (name)
REP_RE = re.compile(
    r"^\s*(\d+)\s*\(\s*(-?\d+),\s*(-?\d+),\s*(-?\d+),\s*(-?\d+)\)_(l|r)\s+"
    r"U\(1\)\s*:\s*\((.*?)\)\s*(\S+)?\s*$"
)
# left-mover weight row: "( 8 nums ),  ( 8 nums ), ( rep )_tag  NAME"
WL_RE = re.compile(r"^\s*\(([^)]*)\),\s*\(([^)]*)\),\s*\(([^)]*)\)_(\w+)\s+(\S+)\s*$")
SECTOR_RE = re.compile(r"^\s*\((\d+),\s*(\d+)\)\s+twisted Sector")
LABEL_RE = re.compile(r"^\s*label:\s*(\S+)")
UNTW_RE = re.compile(r"^\s*untwisted Sector")


def _fracs(s):
    return [Fraction(x.strip()) for x in s.split(",")]


def parse_raw():
    """Return (summary, fields, weight_lines) parsed from the raw block alone."""
    lines = open(RAW, encoding="utf-8", errors="replace").read().splitlines()

    start = next(i for i, L in enumerate(lines) if "First U(1) is anomalous" in L)
    printed_trQ = float(re.search(r"tr Q_anom\s*=\s*(-?\d+\.\d+)", lines[start]).group(1))
    end = next(i for i, L in enumerate(lines)
               if i > start and L.startswith("/MSSM61/spectrum> ====="))

    summary = []
    for L in lines[start:end]:
        m = REP_RE.match(L)
        if m and not m.group(8):                       # summary rows carry no field name
            summary.append(dict(mult=int(m.group(1)),
                                rep=[int(m.group(k)) for k in (2, 3, 4, 5)],
                                chi=m.group(6),
                                q=_fracs(m.group(7))))

    fields, sector, label = [], None, None
    for L in lines[end:]:
        if UNTW_RE.search(L):
            sector, label = (0, 0), "U"
            continue
        ms = SECTOR_RE.search(L)
        if ms:
            sector = (int(ms.group(1)), int(ms.group(2)))
            continue
        ml = LABEL_RE.match(L)
        if ml:
            label = ml.group(1)
            continue
        m = REP_RE.match(L)
        if m and m.group(8):
            fields.append(dict(mult=int(m.group(1)),
                               rep=[int(m.group(k)) for k in (2, 3, 4, 5)],
                               chi=m.group(6),
                               q=_fracs(m.group(7)),
                               name=m.group(8),
                               sector=sector,
                               label=label))

    wl = []
    for L in lines[end:]:
        m = WL_RE.match(L)
        if m:
            wl.append((m.group(5), _fracs(m.group(1)) + _fracs(m.group(2))))

    return summary, fields, wl, printed_trQ


# ---------------------------------------------------------------------------
# 1.  Group theory bookkeeping (Basis C, cross-factor weighting)
# ---------------------------------------------------------------------------

# [ref]:  T(fund)=T(antifund)=1/2, T(6 of SU(4))=1,
# T(1)=0, C_2(G)=N.  Adjoints do not occur among the 258 chiral multiplets.
T_R = {1: Fraction(0), 2: Fraction(1, 2), 3: Fraction(1, 2),
       4: Fraction(1, 2), 6: Fraction(1), 8: Fraction(1, 2)}
FACTORS = ["SU(4)_hid", "SU(3)_hid", "SU(3)_c", "SU(2)_L"]


def full_mult(e):
    """cross-factor weighted count: mult x prod_j dim(R_j)  (stage1 §1.4)."""
    p = e["mult"]
    for r in e["rep"]:
        p *= abs(r)
    return p


def cross_mult(e, idx):
    """mult x prod_{j != idx} dim(R_j)."""
    p = e["mult"]
    for j, r in enumerate(e["rep"]):
        if j != idx:
            p *= abs(r)
    return p


def _witness_from_support(Qf, supp):
    """Exact FI-cancelling monomial witness on a D-flat LP support (amendment N1).

    Gate SP N1: this witness used to be a hard-coded literal, contradicting §0's
    discipline statement.  It is now computed.  Take the 7 non-anomalous charge rows
    restricted to the support, row-reduce EXACTLY over Q, read off the null space; a
    strictly positive integer null vector is a monomial invariant under the seven
    non-anomalous U(1)s, its coordinate sum is the degree, and its q_X is the net
    anomalous charge (negative = FI-cancelling).
    """
    from math import gcd
    if not supp:
        return None
    n = len(supp)
    M = [[Qf[i][m] for i in supp] for m in range(1, 8)]     # 7 x n, exact Fractions
    piv, r = [], 0
    for c in range(n):
        pr = next((i for i in range(r, len(M)) if M[i][c] != 0), None)
        if pr is None:
            continue
        M[r], M[pr] = M[pr], M[r]
        pv = M[r][c]
        M[r] = [x / pv for x in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[r])]
        piv.append(c)
        r += 1
    free = [c for c in range(n) if c not in piv]
    out = dict(support_size=n, exact_rank_of_7_constraints=r,
               null_space_dimension=len(free), vectors=[])
    for fc in free:
        v = [Fraction(0)] * n
        v[fc] = Fraction(1)
        for i, c in enumerate(piv):
            v[c] = -M[i][fc]
        den = 1
        for x in v:
            den = den * x.denominator // gcd(den, x.denominator)
        iv = [int(x * den) for x in v]
        g = 0
        for x in iv:
            g = gcd(g, abs(x))
        if g:
            iv = [x // g for x in iv]
        if all(x <= 0 for x in iv):
            iv = [-x for x in iv]
        qx = sum(Fraction(iv[j]) * Qf[supp[j]][0] for j in range(n))
        out["vectors"].append(dict(
            exponents=iv,
            strictly_positive=all(x > 0 for x in iv),
            degree=sum(iv),
            qX=str(qx),
            FI_cancelling=bool(qx < 0)))
    out["note"] = ("computed in this pass from the min-L1 LP support; a strictly "
                   "positive vector with q_X < 0 is an explicit FI-cancelling D-flat "
                   "direction, bounding the minimal such degree from above.")
    return out


def level_conversion_check(wl, fields):
    """THE DISCRIMINATING INVARIANT for level <-> lattice norm.  Runs before any level.

    Amendment B2 (Gate SP, blocking).  The seven abelian Green-Schwarz channels
    A_m / k_m are INVARIANT under halving the index and the level together, so they
    cannot fix the conversion; only a comparison against a factor whose level is
    pinned independently can.  MSSM61 supplies two: SU(2)_L and SU(3)_c are
    simply-laced with roots of norm^2 = 2, hence level 1, and their fundamentals have
    T(R) = 1/2.

    Take a root as a difference of two weights inside one COMPLETE multiplet and build
    the Cartan generator t = alpha/2 (so the doublet carries charges +-1/2).  Then

        sum_{p in R} (p. t)^2  =  T(R). k        with  k = 1,  t.t = 1/2
        ==>  k = 2 (t. t)      for U(1) generators in this same charge normalisation.

    Cross-check outside this program (not computed here, quoted as the textbook case):
    SU(5) hypercharge Y = diag(-1/3,-1/3,-1/3,1/2,1/2) has sum_5 Y^2 = 5/6 = (1/2) k_Y
    ==> k_Y = 5/3.
    """
    byfield = defaultdict(list)
    for name, p in wl:
        byfield[name].append(p)
    repof = {f["name"]: f["rep"] for f in fields}

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    out = {"instances": []}
    diffs = Counter()
    for name, ws in sorted(byfield.items()):
        rep = repof.get(name)
        if rep is None:
            continue
        dim = 1
        for r in rep:
            dim *= abs(r)
        if len(ws) != dim:
            continue                       # only multiplets whose weights are all listed
        for i in range(len(ws)):
            for j in range(i + 1, len(ws)):          # unordered pairs
                a = [x - y for x, y in zip(ws[i], ws[j])]
                diffs[str(dot(a, a))] += 1
    out["weight_difference_norm2_histogram_unordered_pairs"] = dict(sorted(diffs.items()))

    wanted = {2: "SU(2)_L", 3: "SU(3)"}
    for dim_want, label in wanted.items():
        for name, ws in sorted(byfield.items()):
            rep = repof.get(name)
            if rep is None:
                continue
            dim = 1
            for r in rep:
                dim *= abs(r)
            if len(ws) != dim or dim != dim_want:
                continue
            alpha = [x - y for x, y in zip(ws[0], ws[1])]
            if dot(alpha, alpha) != 2:
                continue
            t = [x / 2 for x in alpha]
            tt = dot(t, t)
            s = sum(dot(p, t) ** 2 for p in ws)
            out["instances"].append(dict(
                field=name, rep=list(rep), label=label,
                alpha_norm2=str(dot(alpha, alpha)),
                t_dot_t=str(tt),
                charges=[str(dot(p, t)) for p in ws],
                sum_p_dot_t_squared=str(s),
                T_R_expected=str(T_R[dim_want]),
                k_pinned_by_simply_laced_root=1,
                implied_k_over_t_dot_t=str(Fraction(1) / tt),
            ))
            break
    out["PASS_index_identity_sum_pt2_eq_TR_k"] = bool(out["instances"]) and all(
        Fraction(d["sum_p_dot_t_squared"]) == Fraction(d["T_R_expected"]) * 1
        for d in out["instances"])
    out["PASS_conversion_is_k_eq_2_t_dot_t"] = bool(out["instances"]) and all(
        Fraction(d["implied_k_over_t_dot_t"]) == 2 for d in out["instances"])
    out["conversion"] = "k = 2 (t. t)   [B2; the halved pairing (q^2/2, t.t) is REFUTED here]"
    return out


# ---------------------------------------------------------------------------
# 2.  Modular weights  (branch (beta), [ref] — RULE, re-implemented
# ---------------------------------------------------------------------------

def eta_twist(k, l):
    """local twist eta_a of sector T(k,l): v(k,l) = (l, k, -k-l)/3, taken mod 1."""
    raw = [l % 3, k % 3, (-k - l) % 3]
    return [Fraction(x, 3) for x in raw]


def n_weights_beta(k, l):
    """branch (beta) ADOPTED: n_a = eta_a(-k,-l) - 1  (kahler_sector_matter §2.4)."""
    return [e - 1 for e in eta_twist(-k, -l)]


def n_weights_alpha(k, l):
    """branch (alpha) EXCLUDED by I3/I4; carried so no consumer inherits a silent choice."""
    return [e - 1 for e in eta_twist(k, l)]


# untwisted plane of descent, [ref] (derived there from the
# right-mover weights; the raw block extracted for the rebuild does not carry them).
# Counts (4,7,4) are cross-checked below against this script's own parse.
UNTW_PLANE = {}
for i in range(1, 5):
    UNTW_PLANE["F_%d" % i] = 3
for i in range(5, 12):
    UNTW_PLANE["F_%d" % i] = 1
for i in range(12, 16):
    UNTW_PLANE["F_%d" % i] = 2


def n_weights_untw(name):
    p = UNTW_PLANE[name]
    return [Fraction(-1) if (a + 1) == p else Fraction(0) for a in range(3)]


def Z_of(n, y):
    """Z_I = prod_a (2 Im T_a)^{n_a} = prod_a y_a^{n_a}   (conventions §2.4)."""
    z = 1.0
    for na, ya in zip(n, y):
        z *= ya ** float(na)
    return z


# ---------------------------------------------------------------------------
# 3.  Kaehler / gauge-kinetic objects in Convention M
# ---------------------------------------------------------------------------

def dedekind_eta(T, N=3000):
    """eta(T) = q^{1/24} prod_{n>=1} (1 - q^n),  q = exp(2 pi i T)   [Convention M]."""
    q = cmath.exp(2j * PI * T)
    out = cmath.exp(2j * PI * T / 24.0)
    for n in range(1, N + 1):
        out *= (1.0 - q ** n)
    return out


def Y_dilaton(S, T, delta_GS_a=(0.0, 0.0, 0.0)):
    """Y = -i(S - Sbar) + (1/8pi^2) sum_a delta_GS^a ln[-i(T_a - Tbar_a)]  (conventions §2.1,
    with the ADOPTED s_Y = +1 GS package of §3.5)."""
    y = -1j * (S - S.conjugate())
    tot = y.real
    for d, Ta in zip(delta_GS_a, T):
        ya = (-1j * (Ta - Ta.conjugate())).real
        tot += d * math.log(ya) / (8.0 * PI ** 2)
    return tot


def Re_f(k_a, S, T, c_a=(0.0, 0.0, 0.0)):
    """Re f_a = k_a Im S + (1/16 pi^2) sum_j c_a^{(j)} ln|eta(T_j)|^4   (conventions §3.3).

    c_a^{(j)} = b_a^{N=2,(j)} - k_a delta_GS^{(j)} is **U4, open**; default 0 = tree level.
    This routine is the ONLY place g_a^2 is defined, and it is defined as 1/Re f_a — the
    tie the [ref] finding says was never written."""
    out = k_a * S.imag
    for cj, Tj in zip(c_a, T):
        out += cj * math.log(abs(dedekind_eta(Tj)) ** 4) / (16.0 * PI ** 2)
    return out


def g2(k_a, S, T, c_a=(0.0, 0.0, 0.0)):
    """physical (Wilsonian) gauge coupling squared entering V_D:  g_a^2 = 1 / Re f_a."""
    rf = Re_f(k_a, S, T, c_a)
    if rf <= 0.0:
        raise ValueError("DOMAIN GATE FAILED: Re f_a <= 0 (g_a^2 undefined)")
    return 1.0 / rf


def kappa_FI(trQX, S, T, delta_GS_a=(0.0, 0.0, 0.0)):
    """kappa_FI = delta_GS^X / Y  in M_P = 1 units, delta_GS^X = Tr Q_X/(96 pi^2)
    [ref].  NORMALIZATION IS U12-TIED: the power of g and
    the mass scale (M_P vs M_* vs M_s) are not fixed by the Atick-Dixon-Sen equation."""
    return (trQX / (96.0 * PI ** 2)) / Y_dilaton(S, T, delta_GS_a)


# ---------------------------------------------------------------------------
# 4.  The D-terms and V_D
# ---------------------------------------------------------------------------

def D_abelian(Q, Zx, phi2, a, fi=0.0):
    """D_a = sum_I q_I^a Z_I |Phi_I|^2 + delta_{aX} kappa_FI   (this is dK/dV_a at V=0)."""
    return float(np.dot(Q[:, a] * Zx, phi2) + fi)


def V_D(Q, Zx, phi2, kfi, levels, S, T, c_ab=None):
    """V_D = (1/2) sum_a (Re f_a)^{-1} D_a^2  over the eight U(1)s.

    Non-abelian D-terms vanish identically on any configuration in which only
    non-abelian singlets have VEVs (proved in the companion document §3.4); the
    general non-abelian piece is implemented separately in `D_nonabelian_sq`."""
    if c_ab is None:
        c_ab = [(0.0, 0.0, 0.0)] * 8
    tot, parts = 0.0, []
    for a in range(8):
        fi = kfi if a == 0 else 0.0
        Da = D_abelian(Q, Zx, phi2, a, fi)
        ga2 = g2(levels[a], S, T, c_ab[a])
        parts.append(dict(a=a + 1, D=Da, g2=ga2, term=0.5 * ga2 * Da * Da))
        tot += 0.5 * ga2 * Da * Da
    return tot, parts


def D_nonabelian_sq(reps, Zx, Phi):
    """sum_alpha (D^alpha)^2 for one non-abelian factor, D^alpha = sum_I Z_I Phibar_I T^alpha Phi_I.

    Implemented for the check only, in the fundamental/antifundamental basis: for a set
    of colour vectors v_I (dim d) the adjoint vector is D^alpha = sum_I Z_I v_I^dag T^alpha v_I,
    and sum_alpha (D^alpha)^2 = (1/2)[ tr(M^2) - (tr M)^2/d ] with M = sum_I Z_I v_I v_I^dag,
    using the SU(d) normalisation tr(T^a T^b) = delta^{ab}/2."""
    d = reps
    M = np.zeros((d, d), dtype=complex)
    for z, v in zip(Zx, Phi):
        M += z * np.outer(v, v.conjugate())
    return 0.5 * (np.trace(M @ M).real - (np.trace(M).real ** 2) / d)


# ---------------------------------------------------------------------------
# 5.  Checks
# ---------------------------------------------------------------------------

def main():
    rec = {}
    rec["meta"] = dict(
        item="SP-2", produced="2026-08-03",
        generated_by="code/sp2_vd.py",
        freeze=("FROZEN 2026-08-03 - Gate SP PASS; amendments applied; changes by dated "
                "addendum only.  Gate: [ref] - verdict PASS; blocking "
                "B1 (levels k = 2 t.t, k_X = 80, abelian block of V_D halved), B2 (single "
                "index convention, pinned against the level-1 non-abelian roots before use), "
                "B3 (degree bound split: q_X != 0 at exactly 9; FI-cancelling q_X < 0 in "
                "[13,14]); non-blocking N1 (witness computed, not hard-coded), N2, N3, N9.  "
                "[C6] (k_X = 40) is REJECTED and RETRACTED: the frozen k_X = 80 stands."))
    summary, fields, wl, printed_trQ = parse_raw()

    # ---------- A. spectrum-level invariants (independent recomputation) ----------
    A = {}
    A["summary_entries"] = len(summary)
    A["summary_total_mult"] = sum(s["mult"] for s in summary)
    A["summary_mult_histogram"] = dict(Counter(s["mult"] for s in summary))
    A["summary_all_left"] = sorted({s["chi"] for s in summary}) == ["l"]
    A["detail_entries"] = len(fields)
    A["detail_chirality"] = dict(Counter(f["chi"] for f in fields))
    A["states_cross_factor"] = sum(full_mult(s) for s in summary)

    trQ = [sum(Fraction(full_mult(s)) * s["q"][i] for s in summary) for i in range(8)]
    trQ3 = [sum(Fraction(full_mult(s)) * s["q"][i] ** 3 for s in summary) for i in range(8)]
    A["Tr_Q"] = [str(x) for x in trQ]
    A["Tr_Q3"] = [str(x) for x in trQ3]
    A["orbifolder_printed_trQanom"] = printed_trQ
    A["PASS_trQ_matches_printed"] = (float(trQ[0]) == printed_trQ)
    A["PASS_one_anomalous_U1"] = all(trQ[i] == 0 for i in range(1, 8))

    # mixed U(1)_X - G_a - G_a anomalies
    A_a = {}
    for idx, nm in enumerate(FACTORS):
        tot = Fraction(0)
        for s in summary:
            d = abs(s["rep"][idx])
            if d == 1:
                continue
            tot += Fraction(cross_mult(s, idx)) * s["q"][0] * T_R[d]
        A_a[nm] = str(tot)
    A["A_a_mixed"] = A_a
    A["Tr_QX_over_24"] = str(trQ[0] / 24)
    A["PASS_GS_universality_nonabelian"] = all(Fraction(v) == trQ[0] / 24 for v in A_a.values())
    rec["A_spectrum_invariants"] = A

    # ---------- B. U(1) generators and the level matrix (NEW) ----------
    B = {}
    charge_by_name = {f["name"]: f["q"] for f in fields}
    rows, rhs = [], []
    for name, p in wl:
        if name in charge_by_name:
            rows.append(p)
            rhs.append(charge_by_name[name])
    Af = np.array([[float(x) for x in r] for r in rows])
    Bf = np.array([[float(x) for x in r] for r in rhs])
    B["weight_lines_used"] = len(rows)
    B["lattice_rank"] = int(np.linalg.matrix_rank(Af))
    Tsol, *_ = np.linalg.lstsq(Af, Bf, rcond=None)
    B["lstsq_max_residual"] = float(np.abs(Af @ Tsol - Bf).max())
    gens = [[Fraction(v).limit_denominator(10000) for v in Tsol[:, m]] for m in range(8)]
    exact = all(sum(a * b for a, b in zip(r, gens[m])) == q[m]
                for r, q in zip(rows, rhs) for m in range(8))
    B["PASS_exact_rational_reproduction"] = bool(exact)
    B["generators"] = [[str(x) for x in g] for g in gens]
    gram = [[sum(a * b for a, b in zip(gens[m], gens[n])) for n in range(8)] for m in range(8)]
    B["gram_t_m_dot_t_n_diag"] = [str(gram[m][m]) for m in range(8)]
    B["PASS_gram_diagonal"] = all(gram[m][n] == 0 for m in range(8) for n in range(8) if m != n)

    # ---- the conversion, checked against the pinned non-abelian levels FIRST (B2) ----
    B["level_conversion_check"] = level_conversion_check(wl, fields)
    assert B["level_conversion_check"]["PASS_conversion_is_k_eq_2_t_dot_t"], \
        "level<->lattice-norm conversion failed its discriminating invariant"
    kmat = [[2 * gram[m][n] for n in range(8)] for m in range(8)]        # k = 2 (t.t)
    B["level_matrix_diag"] = [str(kmat[m][m]) for m in range(8)]
    B["PASS_level_matrix_diagonal"] = all(kmat[m][n] == 0 for m in range(8) for n in range(8) if m != n)
    levels = [float(kmat[m][m]) for m in range(8)]

    # GS universality *inside* the abelian sector.  NOTE (B2): this ratio is INVARIANT
    # under halving index and level together, so it does NOT discriminate k — it tests
    # GS universality only.  The discriminating check is level_conversion_check above.
    C1mn = [[sum(Fraction(full_mult(s)) * s["q"][0] * s["q"][m] * s["q"][n] for s in summary)
             for n in range(8)] for m in range(8)]
    B["Tr_QX_Qm_Qn_offdiag_all_zero"] = all(C1mn[m][n] == 0 for m in range(8)
                                            for n in range(8) if m != n)
    ratios = [str(C1mn[m][m] / kmat[m][m]) for m in range(1, 8)]         # index = q^2, k = 2 t.t
    B["Tr_QX_Qm2_over_km"] = ratios
    B["PASS_GS_universality_abelian"] = all(Fraction(r) == trQ[0] / 24 for r in ratios)
    B["NOTE_abelian_channels_blind_to_k"] = (
        "A_m/k_m is invariant under (index, k) -> (index/2, k/2); B3/B4 below cannot "
        "fix the conversion and are not offered as doing so (Gate SP amendment B2).")
    # cubic channel with the descent multinomials written out:
    #   Tr Q_X^3 / k_X = 3 (Tr Q_X T(R_a)) / k_a = 3 (Tr Q_X / 24)
    kX_from_anomaly = trQ3[0] / (3 * (trQ[0] / 24))
    B["k_X_from_cubic_anomaly"] = str(kX_from_anomaly)
    B["k_X_from_lattice"] = str(kmat[0][0])                             # 2 t_X. t_X
    B["PASS_kX_two_derivations_agree"] = (kX_from_anomaly == kmat[0][0])
    B["frozen_kX_in_kahler_geometric_3p1"] = 80
    B["PASS_kX_matches_frozen_80"] = (float(kmat[0][0]) == 80.0)
    B["RETRACTED_C6"] = (
        "[C6] (k_X = 40, this pass's original claim) is RETRACTED per Gate SP §1: the "
        "two 'independent routes' shared one declaration (index = q^2/2 with k = t.t) "
        "and were one route in disguise; the frozen k_X = 80 stands.")
    rec["B_u1_levels"] = B

    # ---------- C. the 258 x 8 charge matrix and the singlet census ----------
    C = {}
    basisC = []          # one entry per Basis-C multiplet (mult expanded)
    for f in fields:
        if f["chi"] != "l":
            continue
        for _ in range(f["mult"]):
            basisC.append(f)
    C["basisC_multiplets"] = len(basisC)
    C["sector_histogram"] = {str(k): v for k, v in
                             sorted(Counter(f["sector"] for f in basisC).items())}

    singlets = [f for f in basisC if all(abs(r) == 1 for r in f["rep"])]
    C["singlets"] = len(singlets)
    C["singlet_sector_histogram"] = {str(k): v for k, v in
                                     sorted(Counter(f["sector"] for f in singlets).items())}
    qs = [f["q"][0] for f in singlets]
    C["qX_positive"] = sum(1 for x in qs if x > 0)
    C["qX_negative"] = sum(1 for x in qs if x < 0)
    C["qX_zero"] = sum(1 for x in qs if x == 0)
    C["Tr_QX_restricted_to_singlets"] = str(sum(qs))
    C["fully_U1_8_neutral_singlets"] = sum(1 for f in singlets if all(x == 0 for x in f["q"]))
    # the FI-inert singlets (SP-1's U20): q_X = 0, hence absent from D_X
    inert = sorted({(f["name"], str(f["sector"]), tuple(str(x) for x in f["q"]))
                    for f in singlets if f["q"][0] == 0})
    C["FI_inert_singlets"] = [dict(name=n, sector=s, q=list(q)) for n, s, q in inert]
    C["FI_inert_charged_under"] = sorted(
        {m + 1 for _, _, q in inert for m in range(8) if Fraction(q[m]) != 0})

    Qs = np.array([[float(x) for x in f["q"]] for f in singlets])
    C["singlet_charge_matrix_shape"] = list(Qs.shape)
    C["singlet_charge_matrix_rank"] = int(np.linalg.matrix_rank(Qs))
    Qall = np.array([[float(x) for x in f["q"]] for f in basisC])
    C["full_charge_matrix_rank"] = int(np.linalg.matrix_rank(Qall))
    rec["C_charge_matrix"] = C

    # ---------- D. Z_I assignment and its own invariant checks ----------
    D = {}
    nbeta, nalpha = [], []
    for f in basisC:
        if f["sector"] == (0, 0):
            nb = na = n_weights_untw(f["name"])
        else:
            k, l = f["sector"]
            nb, na = n_weights_beta(k, l), n_weights_alpha(k, l)
        nbeta.append(nb)
        nalpha.append(na)
    D["untwisted_count"] = sum(1 for f in basisC if f["sector"] == (0, 0))
    D["untwisted_plane_histogram"] = dict(Counter(
        UNTW_PLANE[f["name"]] for f in basisC if f["sector"] == (0, 0)))
    D["PASS_untw_planes_474"] = (D["untwisted_plane_histogram"] == {1: 7, 2: 4, 3: 4})
    sums_tw = {str(f["sector"]): str(sum(nb))
               for f, nb in zip(basisC, nbeta) if f["sector"] != (0, 0)}
    D["PASS_beta_sum_minus2_all_twisted"] = all(v == "-2" for v in sums_tw.values())
    D["PASS_untw_sum_minus1"] = all(sum(nb) == -1 for f, nb in zip(basisC, nbeta)
                                    if f["sector"] == (0, 0))
    # Sum_a n_a is branch-independent on every N=2 sector (the per-plane SPLIT is what
    # moves); it differs only on the N=1 pair {T(1,1), T(2,2)}, which is exactly why
    # (alpha) is excluded by I3/I4.  This is the correct form of the M5(d) invariant.
    diff = sorted({str(f["sector"]) for f, a, b in zip(basisC, nalpha, nbeta)
                   if sum(a) != sum(b)})
    D["sectors_where_Sum_n_differs_alpha_vs_beta"] = diff
    D["PASS_Sum_n_branch_independent_except_T22"] = (diff == ["(2, 2)"])
    rec["D_modular_weights"] = D

    # ---------- E. V_D assembled and evaluated ----------
    E = {}
    ISO = 2.005212                                   # conventions §4.2 modular-canonical
    ANI = (2.005212, 1.674530, 1.343305)             # eps = 0.015 / 0.03 / 0.06
    S = complex(0.0, 1.98944)                        # Im S = 1/g^2 at alpha_GUT = 1/25

    for tag, ImT in (("isotropic", (ISO, ISO, ISO)), ("flavor_targets", ANI)):
        T = tuple(complex(0.0, t) for t in ImT)
        y = tuple(2.0 * t for t in ImT)
        Zx = np.array([Z_of(nb, y) for nb in nbeta])
        Zx_a = np.array([Z_of(na, y) for na in nalpha])
        kfi = kappa_FI(float(trQ[0]), S, T)
        # a random, strictly positive test configuration of |Phi_I|^2 on the singlets only
        rng = np.random.default_rng(20260803)
        phi2 = np.zeros(len(basisC))
        sidx = [i for i, f in enumerate(basisC) if all(abs(r) == 1 for r in f["rep"])]
        phi2[sidx] = rng.uniform(0.0, 1e-3, size=len(sidx))
        tot, parts = V_D(Qall, Zx, phi2, kfi, levels, S, T)
        E[tag] = dict(
            Im_T=list(ImT), y=list(y), Y=Y_dilaton(S, T), kappa_FI=kfi,
            delta_GS_X=float(trQ[0]) / (96.0 * PI ** 2),
            Re_f=[Re_f(levels[a], S, T) for a in range(8)],
            g2=[g2(levels[a], S, T) for a in range(8)],
            Z_beta_distinct=sorted(set(round(z, 9) for z in Zx)),
            Z_alpha_distinct=sorted(set(round(z, 9) for z in Zx_a)),
            V_D_at_test_point=tot,
            D_a_at_test_point=[p["D"] for p in parts],
        )
    E["delta_GS_X_closed_form"] = "Tr Q_X/(96 pi^2) = 480/(96 pi^2) = 5/pi^2"
    E["delta_GS_X_value"] = 5.0 / PI ** 2
    rec["E_VD_assembled"] = E

    # ---------- F. gauge invariance, term by term ----------
    F = {}
    T = tuple(complex(0.0, t) for t in ANI)
    y = tuple(2.0 * t for t in ANI)
    Zx = np.array([Z_of(nb, y) for nb in nbeta])
    kfi = kappa_FI(float(trQ[0]), S, T)
    rng = np.random.default_rng(7)
    phi = (rng.normal(size=len(basisC)) + 1j * rng.normal(size=len(basisC))) * 1e-2
    phi2 = np.abs(phi) ** 2
    V0, _ = V_D(Qall, Zx, phi2, kfi, levels, S, T)

    # (F1) invariance under the U(1)^8 gauge phases themselves
    theta = rng.uniform(0, 2 * PI, size=8)
    phi_rot = phi * np.exp(1j * (Qall @ theta))
    V1, _ = V_D(Qall, Zx, np.abs(phi_rot) ** 2, kfi, levels, S, T)
    F["F1_U1_phase_invariance_reldiff"] = abs(V1 - V0) / abs(V0)

    # (F2) D_a really is dK/dV_a at V=0 (finite difference on the gauged K)
    def K_gauged(Vvec):
        Yv = Y_dilaton(S, T) - (float(trQ[0]) / (96.0 * PI ** 2)) * Vvec[0]
        out = -math.log(Yv) - sum(math.log(ya) for ya in y)
        out += float(np.sum(Zx * phi2 * np.exp(Qall @ Vvec)))
        return out

    h = 1e-6
    fd, ana = [], []
    for a in range(8):
        e = np.zeros(8)
        e[a] = h
        fd.append((K_gauged(e) - K_gauged(-e)) / (2 * h))
        ana.append(D_abelian(Qall, Zx, phi2, a, kfi if a == 0 else 0.0))
    F["F2_D_from_dK_dV_max_absdiff"] = float(np.max(np.abs(np.array(fd) - np.array(ana))))
    F["F2_D_analytic"] = ana

    # (F3) gauge invariance of the GS-corrected Y_X under S -> S + i d Lambda, V_X -> V_X + 2 Re Lambda
    d = float(trQ[0]) / (96.0 * PI ** 2)
    Lam = complex(0.31, -0.47)
    VX = 0.23
    before = (-1j * (S - S.conjugate())).real - d * VX
    S2 = S + 1j * d * Lam
    after = (-1j * (S2 - S2.conjugate())).real - d * (VX + 2.0 * Lam.real)
    F["F3_YX_gauge_invariance_absdiff"] = abs(after - before)

    # (F4) non-abelian D-terms vanish on singlet-only configurations, and are covariant otherwise
    #      D^alpha_A = sum_{I in non-trivial rep of A} Z_I Phibar_I T^alpha Phi_I; on a
    #      singlet-only configuration every field in that sum has zero VEV.
    nonsing = [i for i, f in enumerate(basisC) if not all(abs(r) == 1 for r in f["rep"])]
    phi2_singlet_only = phi2.copy()
    phi2_singlet_only[nonsing] = 0.0
    F["F4_nonabelian_source_sum_on_singlet_config"] = float(
        np.sum(Zx[nonsing] * phi2_singlet_only[nonsing]))
    F["F4_nonsinglet_multiplet_count"] = len(nonsing)
    vecs = [rng.normal(size=3) + 1j * rng.normal(size=3) for _ in range(5)]
    zz = list(rng.uniform(0.1, 1.0, size=5))
    d0 = D_nonabelian_sq(3, zz, vecs)
    U, _ = np.linalg.qr(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    d1 = D_nonabelian_sq(3, zz, [U @ v for v in vecs])
    F["F4_nonabelian_SU3_invariance_reldiff"] = abs(d1 - d0) / abs(d0)

    # (F5) V_D depends on the U(1) normalisation only through q^2/k  (rescale t_1 -> 2 t_1)
    Q2 = Qall.copy()
    Q2[:, 0] *= 2.0
    lev2 = list(levels)
    lev2[0] *= 4.0
    kfi2 = kfi * 2.0            # delta_GS^X ~ Tr Q_X scales linearly with the generator
    V2, _ = V_D(Q2, Zx, phi2, kfi2, lev2, S, T)
    F["F5_generator_rescaling_reldiff"] = abs(V2 - V0) / abs(V0)
    rec["F_gauge_invariance"] = F

    # ---------- G. the D-flat locus: structure and dimension counting ----------
    G = {}
    Qsing = np.array([[float(x) for x in f["q"]] for f in singlets])   # 135 x 8
    Zsing = np.array([Zx[i] for i, f in enumerate(basisC)
                      if all(abs(r) == 1 for r in f["rep"])])
    kfi_ref = kfi

    # feasibility of  x >= 0,  Q^T x = -kappa e_X       (x_I = Z_I |Phi_I|^2)
    beq = np.zeros(8)
    beq[0] = -kfi_ref
    res = linprog(c=np.ones(Qsing.shape[0]), A_eq=Qsing.T, b_eq=beq,
                  bounds=[(0, None)] * Qsing.shape[0], method="highs")
    G["LP_feasible"] = bool(res.status == 0)
    G["LP_status"] = int(res.status)
    Qf_sing = [f["q"] for f in singlets]          # exact Fractions, for the N1 witness
    supp_for_witness = []
    if res.status == 0:
        x = res.x
        supp = np.where(x > 1e-14)[0]
        supp_for_witness = [int(i) for i in supp]
        G["min_L1_support_size"] = int(len(supp))
        G["broken_U1s_on_that_support"] = int(np.linalg.matrix_rank(Qsing[supp]))
        G["unbroken_U1s_on_that_support"] = 8 - int(np.linalg.matrix_rank(Qsing[supp]))
        G["max_residual_Deq"] = float(np.abs(Qsing.T @ x - beq).max())
        G["phi2_from_x_all_nonneg"] = bool(np.all(x / Zsing >= -1e-18))
        # exact scaling law:  S(lambda kappa) = lambda S(kappa)
        lam = 3.7
        res2 = linprog(c=np.ones(Qsing.shape[0]), A_eq=Qsing.T, b_eq=lam * beq,
                       bounds=[(0, None)] * Qsing.shape[0], method="highs")
        G["scaling_law_LP_feasible_at_lambda"] = bool(res2.status == 0)
        G["scaling_law_residual"] = float(np.abs(Qsing.T @ (lam * x) - lam * beq).max())
        G["support_qX_signs"] = dict(Counter(
            "neg" if singlets[i]["q"][0] < 0 else ("pos" if singlets[i]["q"][0] > 0 else "zero")
            for i in supp))

        # FIXES SCALE, NOT SHAPE — demonstrated, not asserted.  Different LP objectives at
        # the SAME kappa_FI return D-flat points with different supports that are not
        # proportional to one another; and every solution scales rigidly with kappa_FI.
        rg = np.random.default_rng(11)
        shapes = []
        for _ in range(6):
            r = linprog(c=rg.uniform(0.5, 2.0, size=Qsing.shape[0]), A_eq=Qsing.T, b_eq=beq,
                        bounds=[(0, None)] * Qsing.shape[0], method="highs")
            if r.status == 0:
                shapes.append(r.x)
        sup = [tuple(np.where(s > 1e-14)[0]) for s in shapes]
        G["distinct_supports_found_at_fixed_kappa"] = len(set(sup))
        if len(shapes) >= 2:
            u, v = shapes[0], shapes[1]
            cosang = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
            G["cos_angle_between_two_D_flat_shapes"] = cosang
            G["shapes_are_non_proportional"] = bool(cosang < 0.999999)
        # GENERIC rank, computed rigorously rather than sampled: S_max = { I : some
        # feasible x has x_I > 0 }, obtained by maximizing each coordinate in turn.
        # rank(Q_{S_max}) is then the number of U(1)s broken at a generic point of the
        # locus, and 8 - rank is the subgroup unbroken EVERYWHERE on it.
        Smax = []
        for i in range(Qsing.shape[0]):
            cc = np.zeros(Qsing.shape[0])
            cc[i] = -1.0
            r = linprog(c=cc, A_eq=Qsing.T, b_eq=beq,
                        bounds=[(0, 1e6)] * Qsing.shape[0], method="highs")
            if r.status == 0 and r.x[i] > 1e-9:
                Smax.append(i)
        G["S_max_size"] = len(Smax)
        G["rank_at_generic_D_flat_point"] = int(np.linalg.matrix_rank(Qsing[Smax]))
        G["U1s_unbroken_everywhere_on_locus"] = 8 - int(np.linalg.matrix_rank(Qsing[Smax]))
        # best (largest) unbroken subgroup found on a lower-rank stratum, by sampling vertices
        best = 0
        rg2 = np.random.default_rng(2026)
        for _ in range(60):
            r = linprog(c=rg2.uniform(0.2, 3.0, size=Qsing.shape[0]), A_eq=Qsing.T, b_eq=beq,
                        bounds=[(0, None)] * Qsing.shape[0], method="highs")
            if r.status == 0:
                s = np.where(r.x > 1e-14)[0]
                best = max(best, 8 - int(np.linalg.matrix_rank(Qsing[s])))
        G["max_unbroken_U1s_found_on_a_stratum"] = best
        G["max_unbroken_U1s_upper_bound"] = 7      # U(1)_X is broken whenever kappa_FI != 0
    # ---- lowest-degree gauge-invariant monomials (the BDFS / Luty-Taylor basis, degree <= 3) ----
    qi = [tuple(f["q"]) for f in singlets]
    zero = tuple([Fraction(0)] * 8)

    def add(a, b):
        return tuple(x + y for x, y in zip(a, b))

    n2_all = sum(1 for i in range(len(qi)) for j in range(i, len(qi))
                 if add(qi[i], qi[j]) == zero)
    n2_7 = sum(1 for i in range(len(qi)) for j in range(i, len(qi))
               if add(qi[i], qi[j])[1:] == zero[1:])
    idx = defaultdict(list)
    for j, q in enumerate(qi):
        idx[q].append(j)
    n3_all = 0
    for i in range(len(qi)):
        for j in range(i, len(qi)):
            need = tuple(-x for x in add(qi[i], qi[j]))
            n3_all += sum(1 for kk in idx.get(need, []) if kk >= j)
    # FI-SOURCING monomials: invariant under the 7 non-anomalous U(1)s but with q_X < 0
    n2_src = sum(1 for i in range(len(qi)) for j in range(i, len(qi))
                 if add(qi[i], qi[j])[1:] == zero[1:] and add(qi[i], qi[j])[0] < 0)
    idx7 = defaultdict(list)
    for j, q in enumerate(qi):
        idx7[q[1:]].append(j)
    n3_src = 0
    for i in range(len(qi)):
        for j in range(i, len(qi)):
            need7 = tuple(-(qi[i][m] + qi[j][m]) for m in range(1, 8))
            for kk in idx7.get(need7, []):
                if kk >= j and (qi[i][0] + qi[j][0] + qi[kk][0]) < 0:
                    n3_src += 1
    G["degree2_U1_8_invariant_monomials"] = n2_all
    G["degree2_invariant_under_7_nonanomalous"] = n2_7
    G["degree2_FI_sourcing"] = n2_src
    G["degree3_U1_8_invariant_monomials"] = n3_all
    G["degree3_FI_sourcing"] = n3_src
    G["monomial_basis_status"] = ("Hilbert basis of {x in Z^135_{>=0} : Q^T x = 0} — "
                                  "rank-8 torus on 135 variables; NOT enumerable. "
                                  "Degrees 2 and 3 counted exhaustively above.")

    # EXHAUSTIVE low-degree scan: is there ANY monomial invariant under the seven
    # non-anomalous U(1)s that carries q_X != 0?  (Only such a monomial can source the
    # FI term.)  Charges are cleared of denominators by x3 so the keys are integers.
    Dv = sorted(set(tuple(int(3 * x) for x in f["q"]) for f in singlets))
    G["distinct_singlet_charge_vectors"] = len(Dv)

    def _tab(deg):
        best = defaultdict(lambda: 10 ** 9)
        worst = defaultdict(lambda: -10 ** 9)
        for combo in __import__("itertools").combinations_with_replacement(range(len(Dv)), deg):
            s = [0] * 8
            for i in combo:
                v = Dv[i]
                for m in range(8):
                    s[m] += v[m]
            k = tuple(s[1:])
            if s[0] < best[k]:
                best[k] = s[0]
            if s[0] > worst[k]:
                worst[k] = s[0]
        return dict(best), dict(worst)

    tabs = {d: _tab(d) for d in (1, 2, 3, 4)}
    scan = {}
    for d in range(2, 9):
        lo = hi = None
        for a in range(1, d // 2 + 1):
            b = d - a
            if a not in tabs or b not in tabs:
                continue
            (Ab, Aw), (Bb, Bw) = tabs[a], tabs[b]
            # amendment N9 (Gate SP): iterate over the SMALLER table but look the
            # partner up in the OTHER one, so the pairing is symmetric in (Ab, Bb)
            # and stays exhaustive when len(Bb) < len(Ab) at higher degree.
            if len(Ab) <= len(Bb):
                pairs = ((k7, Ab, Aw, Bb, Bw) for k7 in Ab)
            else:
                pairs = ((k7, Bb, Bw, Ab, Aw) for k7 in Bb)
            for k7, P, Pw, Q_, Qw in pairs:
                neg = tuple(-v for v in k7)
                if neg in Q_:
                    t = P[k7] + Q_[neg]
                    lo = t if lo is None else min(lo, t)
                    u = Pw[k7] + Qw[neg]
                    hi = u if hi is None else max(hi, u)
        scan[d] = dict(min_3qX=lo, max_3qX=hi)
    G["low_degree_7invariant_qX_range"] = scan
    # --- amendment B3 (Gate SP, blocking): TWO separate statements, not one ---
    # (i) q_X != 0 at all — what this exhaustive scan actually tests;
    # (ii) q_X < 0, the FI-CANCELLING sign, which is what D-flatness needs
    #      (kappa_FI > 0 requires sum q_X x = -kappa_FI < 0).
    G["PASS_no_qX_nonzero_7invariant_monomial_below_degree_9"] = all(
        v["min_3qX"] == 0 and v["max_3qX"] == 0 for v in scan.values())
    G["PASS_no_FI_cancelling_monomial_below_degree_9"] = all(
        v["min_3qX"] == 0 for v in scan.values())
    G["degree_bound_statement"] = {
        "minimal_degree_with_qX_nonzero": "exactly 9 (attained; scanned exhaustively to 12)",
        "minimal_degree_with_qX_negative": "in [13, 14] (none through 12; witness at 14)",
        "why_two_statements": ("a monomial with q_X > 0 cannot source the FI term: with "
                               "kappa_FI > 0 D-flatness needs sum_I q_I^X x_I = -kappa_FI "
                               "< 0, i.e. NET NEGATIVE q_X (§2.1)."),
        "provenance_degrees_9_to_12": ("computed at Gate SP by code/gate_sp/gate_deg2.py "
                                       "and gate_deg3.py [ref]: "
                                       "3q_X range = [0, +120] at degrees 9, 10, 11, 12, "
                                       "i.e. q_X in [0, +40] — non-zero attained at 9, "
                                       "negative attained nowhere through 12.  NOT "
                                       "recomputed here (~14 min); flagged as external, "
                                       "with its generating script named."),
    }
    # explicit FI-cancelling witness — COMPUTED here (amendment N1), not asserted.
    G["FI_cancelling_witness"] = _witness_from_support(Qf_sing, supp_for_witness)

    # sign-robustness of the FI constraint (kahler_sector_geometric §3.3 item 1)
    res_flip = linprog(c=np.ones(Qsing.shape[0]), A_eq=Qsing.T, b_eq=-beq,
                       bounds=[(0, None)] * Qsing.shape[0], method="highs")
    G["LP_feasible_with_opposite_FI_sign"] = bool(res_flip.status == 0)
    G["real_dim_singlet_space"] = 2 * Qsing.shape[0]
    G["D_constraints"] = 8
    G["real_dim_D_flat_locus"] = 2 * Qsing.shape[0] - 8
    G["real_dim_modulo_gauge"] = 2 * Qsing.shape[0] - 16
    G["complex_dim_modulo_gauge"] = Qsing.shape[0] - 8
    G["Z_independence_of_flat_locus"] = "x_I = Z_I |Phi_I|^2 >= 0 iff |Phi_I|^2 >= 0 (Z_I > 0)"
    rec["G_dflat_structure"] = G

    # ---------- H. gate battery on the one exponential in the V_D chain ----------
    H = {}
    Tt = complex(0.13, 1.7)
    q = cmath.exp(2j * PI * Tt)
    H["q_branch_abs"] = abs(q)
    H["q_branch_expected"] = math.exp(-TWOPI * Tt.imag)
    H["PASS_q_branch"] = abs(abs(q) - math.exp(-TWOPI * Tt.imag)) < 1e-14
    H["PASS_q_suppressed"] = abs(q) < 1.0
    # volume suppression: |q| strictly decreasing in Im T
    H["PASS_volume_suppression"] = (abs(cmath.exp(2j * PI * complex(0.13, 2.7)))
                                    < abs(cmath.exp(2j * PI * complex(0.13, 1.7))))
    # Cauchy-Riemann on the HOLOMORPHIC half of f_a, namely ln eta^2(T)
    def hol(z):
        return 2.0 * cmath.log(dedekind_eta(z))
    hh = 1e-5
    dbar = (hol(Tt + hh) - hol(Tt - hh)) / (2 * hh) + 1j * (hol(Tt + 1j * hh) - hol(Tt - 1j * hh)) / (2 * hh)
    H["CR_residual_ln_eta2"] = abs(dbar) / abs(hol(Tt))
    H["CR_tolerance"] = 1e-8
    H["PASS_CR_ln_eta2"] = abs(dbar) / abs(hol(Tt)) < 1e-8
    # axion periodicity of the REAL threshold |eta|^4 that actually enters Re f_a
    r1 = abs(dedekind_eta(Tt)) ** 4
    r2 = abs(dedekind_eta(Tt + 1.0)) ** 4
    H["axion_periodicity_reldiff_ln_eta4"] = abs(r2 - r1) / r1
    H["PASS_axion_periodicity"] = abs(r2 - r1) / r1 < 1e-10
    H["no_exponential_in_kappa_FI"] = "kappa_FI = delta_GS^X / Y is rational in y_S, ln y_a"
    H["gates_5_6_not_run"] = "V_D is not a term of W (category statement, module docstring)"
    rec["H_gates"] = H

    # ---------- I. domain gates at every quoted configuration ----------
    I = {}
    for tag, ImT in (("isotropic", (ISO, ISO, ISO)), ("flavor_targets", ANI)):
        T = tuple(complex(0.0, t) for t in ImT)
        I[tag] = dict(
            Y_positive=Y_dilaton(S, T) > 0,
            Im_T_positive=all(t > 0 for t in ImT),
            Re_f_positive=[Re_f(levels[a], S, T) > 0 for a in range(8)],
            regime="O (orbifold point): Z_I(T) power law, |Phi|^2 << 1 required",
        )
    # ---- the truncation gate: how large must the singlet VEVs be to solve D_X = 0? ----
    # min over the D-flat locus of max_I |Phi_I|^2, by LP:  min m  s.t.  x >= 0,
    # x_I <= m Z_I, Q^T x = -kappa e_X.  Regime O requires the answer to be << 1.
    nS = Qsing.shape[0]
    trunc = {}
    for lbl, scale in (("kappa_FI at M_P^2 (as derived)", 1.0),
                       ("kappa_FI at M_s^2 (M_s/M_P = 1.7e-2)", (1.7e-2) ** 2)):
        b = np.zeros(8)
        b[0] = -kfi_ref * scale
        c = np.zeros(nS + 1)
        c[-1] = 1.0
        Aub = np.hstack([np.eye(nS), -Zsing.reshape(-1, 1)])
        r = linprog(c=c, A_eq=np.hstack([Qsing.T, np.zeros((8, 1))]), b_eq=b,
                    A_ub=Aub, b_ub=np.zeros(nS),
                    bounds=[(0, None)] * nS + [(0, None)], method="highs")
        trunc[lbl] = dict(status=int(r.status),
                          min_max_phi2=float(r.x[-1]) if r.status == 0 else None,
                          min_max_phi=float(math.sqrt(r.x[-1])) if r.status == 0 else None,
                          truncation_ok=bool(r.status == 0 and r.x[-1] < 1e-2))
    I["min_over_locus_of_max_phi2"] = trunc
    I["regime_G_forbidden_note"] = ("kahler_sector_geometric §2.7.5: at Im T in "
                                    "[1.34, 2.01] the geometric K has no domain of validity "
                                    "in the xi directions; the isotropic ray u_L = u_P is "
                                    "outside the Kaehler cone everywhere (W1).")
    rec["I_domain"] = I

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=2, default=str)

    # ---------- transcript ----------
    def p(k, v):
        print(f"  {k:52s} {v}")

    print("=" * 78)
    print("SP-2  V_D construction — check transcript")
    print("=" * 78)
    print("[A] spectrum invariants (independent parse)")
    p("summary entries / total mult", f"{A['summary_entries']} / {A['summary_total_mult']}")
    p("Tr Q_i", A["Tr_Q"])
    p("Tr Q_i^3", A["Tr_Q3"])
    p("orbifolder printed tr Q_anom", A["orbifolder_printed_trQanom"])
    p("PASS Tr Q_X matches printed invariant", A["PASS_trQ_matches_printed"])
    p("PASS exactly one anomalous U(1)", A["PASS_one_anomalous_U1"])
    p("A_a = sum Q_X T(R_a)", A["A_a_mixed"])
    p("PASS GS universality (non-abelian)", A["PASS_GS_universality_nonabelian"])
    print("[B] U(1) generators and levels")
    p("weight lines used / lattice rank", f"{B['weight_lines_used']} / {B['lattice_rank']}")
    p("PASS exact rational reproduction", B["PASS_exact_rational_reproduction"])
    p("PASS index identity sum_p (p.t)^2 = T(R) k",
      B["level_conversion_check"]["PASS_index_identity_sum_pt2_eq_TR_k"])
    p("PASS conversion k = 2 (t.t)  [B2]",
      B["level_conversion_check"]["PASS_conversion_is_k_eq_2_t_dot_t"])
    p("Gram t_m.t_n diagonal", B["gram_t_m_dot_t_n_diag"])
    p("level matrix diagonal k_mm = 2 t_m.t_m", B["level_matrix_diag"])
    p("PASS level matrix exactly diagonal", B["PASS_level_matrix_diagonal"])
    p("Tr(Q_X Q_m^2)/k_m, m=2..8", B["Tr_QX_Qm2_over_km"])
    p("PASS GS universality (abelian)", B["PASS_GS_universality_abelian"])
    p("k_X from cubic anomaly / from lattice",
      f"{B['k_X_from_cubic_anomaly']} / {B['k_X_from_lattice']}")
    p("PASS k_X matches frozen 80  [C6 RETRACTED]", B["PASS_kX_matches_frozen_80"])
    print("[C] charge matrix")
    p("Basis-C multiplets / singlets", f"{C['basisC_multiplets']} / {C['singlets']}")
    p("q_X  >0 / <0 / =0", f"{C['qX_positive']} / {C['qX_negative']} / {C['qX_zero']}")
    p("Tr Q_X restricted to singlets", C["Tr_QX_restricted_to_singlets"])
    p("rank of 135 x 8 charge matrix", C["singlet_charge_matrix_rank"])
    p("fully U(1)^8-neutral singlets", C["fully_U1_8_neutral_singlets"])
    p("FI-inert singlets (q_X = 0)", [d["name"] for d in C["FI_inert_singlets"]])
    p("... charged under U(1)_m, m =", C["FI_inert_charged_under"])
    print("[D] modular weights")
    p("PASS untwisted planes (7,4,4)", D["PASS_untw_planes_474"])
    p("PASS beta: Sum n = -2 on all twisted", D["PASS_beta_sum_minus2_all_twisted"])
    p("sectors where Sum n moves (alpha vs beta)", D["sectors_where_Sum_n_differs_alpha_vs_beta"])
    p("PASS Sum n branch-indep. except T(2,2)", D["PASS_Sum_n_branch_independent_except_T22"])
    print("[E] V_D assembled")
    for tag in ("isotropic", "flavor_targets"):
        p(f"{tag}: Y / kappa_FI",
          f"{E[tag]['Y']:.6f} / {E[tag]['kappa_FI']:.6e}")
        p(f"{tag}: g_a^2 (8 U(1)s)",
          "[" + ", ".join(f"{v:.3e}" for v in E[tag]["g2"]) + "]")
        p(f"{tag}: distinct Z_I (branch beta)", E[tag]["Z_beta_distinct"])
    p("delta_GS^X = 5/pi^2", E["delta_GS_X_value"])
    print("[F] gauge invariance, term by term")
    for k, v in F.items():
        p(k, v)
    print("[G] D-flat locus")
    for k, v in G.items():
        p(k, v)
    print("[H] gate battery on the FI/coupling chain")
    for k, v in H.items():
        p(k, v)
    print("[I] domain gates")
    for k, v in I.items():
        p(k, v)
    print("\nwrote", os.path.normpath(OUT))
    return rec


if __name__ == "__main__":
    main()
