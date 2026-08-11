#!/usr/bin/env python3
"""
SP-3 -- V_F assembly spec: P6 Yukawa extraction + ADS ingredient extraction.

Generates `operators/sp3_vf_terms.json`, the machine-readable table that
`[ref]` specifies.  Consumed by BOTH Stage-4
implementations.

WHAT THIS SCRIPT DOES
---------------------
1. Parses the exhaustive 360-term renormalizable superpotential of MSSM61 from the
   raw orbifolder `create coupling(F F F)` output (ground truth; existence only).
2. Joins each leg to the FROZEN per-field data:
      - `[ref]` (Basis-C, 258 rows:
        sector, fixed-point label, 6-digit localisation, rep, branch-(beta) and
        branch-(alpha) modular weights)
      - `spectrum/sp1_map.json::field_roles` (FROZEN SP-1: canonical
        per-plane locus (P1,P2,P3) with None on the free plane, blow-up role,
        exceptional class id)
3. Classifies, PER PLANE a in {1,2,3}, the worldsheet-instanton dressing class of
   every trilinear per the FROZEN form of `[ref]`
   Sec.F.1/F.3, and emits the coset label, Q_min and the open normalization slot.
4. Extracts the hidden-sector mass operators that feed `det M(T)` of the single
   ADS term (`[ref]` v2 + `[ref]`
   Sec.3.4), with the frozen rank ceilings carried as flags.
5. Runs an invariant-check battery (I-1... I-12) BEFORE anything is emitted.

WHAT THIS SCRIPT DOES NOT DO
----------------------------
It computes no amplitude, no VEV, no potential and no verdict.  Every quantum
normalization `N_IJK` is emitted as a NAMED SYMBOLIC SLOT (P6 / DEFERRED D1),
never as a number.  See `[ref]` Sec.9 (anti-claim discipline).

Convention: Convention M (`[ref]`, FROZEN).  No `Im T = 4.31` (F7).
No real exponential of a chiral coordinate (F2).  No float `eps` (F18).

GATE-6 SCOPING NOTE (F19).  This module defines NO routine that evaluates a term
of `W` -- it emits symbolic strings only.  The `abs(...)` occurrences are
representation-dimension bookkeeping in `hidden_slots`; `conj_label` is the CPT
sector-label map used by invariant check I-5; and the single `conj(...)` string
is inside the quoted SUGRA `V_F` formula, where the bar sits on `D_J W` and not
inside `W`.  [ref] must be run against the STAGE-4 implementations, where it
bites.

Run:  python scripts/sp3_extract.py
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter, defaultdict
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)
from _pkg import PKG as ROOT, data_path, out_path
REPO = ROOT

W_RAW = data_path("out_step3_all_trilinears.txt")
WEIGHTS_MD = data_path("mssm61_matter_modular_weights.md")
SP1_JSON = data_path("sp1_map.json")
OUT_JSON = out_path("sp3_vf_terms.json")

# ---------------------------------------------------------------------------
# Frozen inputs transcribed here, each with its source.  No number from memory.
# ---------------------------------------------------------------------------

# Point-group twist vector eta_a per Basis-C sector label, as printed in
# [ref] (column "eta (planes 1,2,3)").
ETA = {
    "U":      (Fraction(0), Fraction(0), Fraction(0)),
    "T(0,1)": (Fraction(1, 3), Fraction(0),    Fraction(2, 3)),
    "T(0,2)": (Fraction(2, 3), Fraction(0),    Fraction(1, 3)),
    "T(1,0)": (Fraction(0),    Fraction(1, 3), Fraction(2, 3)),
    "T(1,1)": (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3)),
    "T(1,2)": (Fraction(2, 3), Fraction(1, 3), Fraction(0)),
    "T(2,0)": (Fraction(0),    Fraction(2, 3), Fraction(1, 3)),
    "T(2,1)": (Fraction(1, 3), Fraction(2, 3), Fraction(0)),
    "T(2,2)": (Fraction(2, 3), Fraction(2, 3), Fraction(2, 3)),
}

# The four renormalizable trilinears that VANISH IDENTICALLY by the eps_{abc}
# antisymmetry of W_untw = eps_{abc} Tr(A^a A^b A^c).  Frozen:
# [ref] 2026-08-03 (ii);
# [ref] 2026-08-03 (i);
# [ref]; sustained by [ref]
EPS_ABC_VANISHING = [
    ("F_2", "F_3", "F_4"),
    ("F_7", "F_8", "F_9"),
    ("F_5", "F_6", "F_11"),
    ("F_13", "F_14", "F_15"),
]

# Frozen Stage-1 / [ref] census of the 360 by sector signature
# [ref].
EXPECTED_SIGNATURE_CENSUS = {
    ("T(0,2)", "T(1,2)", "T(2,2)"): 225,
    ("T(2,2)", "T(2,2)", "T(2,2)"): 81,
    ("T(1,2)", "T(2,1)", "U"): 27,
    ("T(0,1)", "T(0,2)", "U"): 18,
    ("U", "U", "U"): 9,
}

# Frozen Stage-1 hidden-sector content [ref],
# Sec.3.1-3.2, reproduced at [ref].  Used as invariant only.
EXPECTED_HIDDEN = {
    "SU4_fund_slots": 13, "SU4_antifund_slots": 13, "SU4_sextet_slots": 3,
    "SU3h_trip_slots": 13, "SU3h_antitrip_slots": 13,
    "SumTR_SU4": Fraction(16), "SumTR_SU3h": Fraction(13),
}

# Frozen count of hidden mass operators: 40 = 37 (SU(4) bilinear) + 3 (SU(3)_h),
# 0 sextet Majorana [ref].
EXPECTED_MASSOPS = {"total": 40, "su4": 37, "su3h": 3, "sextet": 0}

# Frozen: 45 singlet^3 operators [ref].
EXPECTED_SINGLET3 = 45


# ---------------------------------------------------------------------------
# CONTRACT v2 -- W4.  Re-issue 2026-08-03 (post-[ref]).
# ---------------------------------------------------------------------------

CONTRACT_VERSION = "contract v2 -- W4"

# --- MF-5 ([ref]) : the ADOPTED-RULE TAG and header-driven column bind.
#
# The weight table is a Stage-4 INPUT and it MOVED ([ref], rule W4, on
# 180 of 258 fields).  The frozen generator bound its weight columns BY
# POSITION; run unchanged against the regenerated table it silently rebinds
# W4 -> "n_beta", W1(beta) -> "n_alpha", W1(alpha) -> "n_w2".  (Verified: three
# invariant checks then fail, so it is loud rather than silent -- but the bind
# itself is positional and must not stay that way.)  Contract v2 therefore
# locates every weight column BY ITS HEADER TAG and asserts the adopted tag.
ADOPTED_WEIGHT_RULE = "W4"
ADOPTED_WEIGHT_RULE_MARKER = "WEIGHT_RULE_W4_ADOPTED"
WEIGHT_COLUMN_HEADERS = {
    # role                 header cell in [ref]
    "adopted": "W4 (ADOPTED) n_I^(a)",
    "w1beta":  "W1 (beta) SUPERSEDED n_I^(a)",
    "w1alpha": "W1 (alpha) n_I^(a)",
    "w2":      "W2 n_I^(a)",
}

# --- MF-1 ([ref], BLOCKING FOR STAGE 5) : the 12-row threshold ordering.
#
# The two Stage-4 twins indexed the 12-factor threshold array c_a^{(j)} in
# OPPOSITE orders.  Invisible at the fixture c_a^{(j)} = 0, worth 1.7e-1 in
# Re f_a the moment U4/U21 thresholds are switched on.  [ref]'s recommendation
# is A's ordering, which is also the order the D3 row is already printed in.
THRESHOLD_FACTOR_ORDER = [
    "U(1)_1", "U(1)_2", "U(1)_3", "U(1)_4",
    "U(1)_5", "U(1)_6", "U(1)_7", "U(1)_8",
    "SU(4)_hid", "SU(3)_hid", "SU(3)_c", "SU(2)_L",
]

# The TEST-ONLY asymmetric probe.  It exists so that C-9 fails under the wrong
# row order WHILE THE PHYSICS FIXTURE STAYS AT c_a^{(j)} = 0.  It is never a
# value of U4: it is a 12x3 integer pattern chosen so that every row sum is
# distinct (sum_j C_PROBE[a][j] = 9a + 6), hence every Re f_a is distinct, hence
# ANY permutation of the rows moves ALL TWELVE entries.
C_PROBE = [[3 * a + j + 1 for j in range(3)] for a in range(12)]


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------

def parse_W(path: str):
    """Return the ordered list of 360 (I,J,K) field-name triples."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        txt = fh.read()
    m = re.search(r"^\s*W\s*=\s*(.*?)\n\s*\n", txt, re.S | re.M)
    if not m:
        raise RuntimeError("could not locate the 'W =...' block")
    body = m.group(1)
    # strip the trailing prompt lines that may be glued on
    body = body.split("/MSSM61")[0]
    terms = []
    for chunk in body.split("+"):
        legs = re.findall(r"F_\d+", chunk)
        if not legs:
            continue
        if len(legs) != 3:
            raise RuntimeError("non-trilinear chunk: %r -> %r" % (chunk, legs))
        terms.append(tuple(legs))
    return terms


def _frac(tok: str) -> Fraction:
    tok = tok.strip()
    return Fraction(tok)


def _hdr_cells(line: str):
    return [x.strip().strip("*").strip()
            for x in line.strip().strip("|").split("|")]


def parse_weights(path: str):
    """
    Parse the 258-row weight table, binding every weight column BY ITS HEADER
    TAG (contract v2 / MF-5).  The LAST header row in the file wins, so an
    append-only regeneration that adds a column is picked up correctly and a
    table whose adopted column is renamed or removed FAILS THE BUILD rather
    than silently rebinding by position.

    Returns (rows, provenance).  `rows[name]["n_adopted"]` is the rule named by
    ADOPTED_WEIGHT_RULE; the three superseded/excluded columns are carried
    under their own names for the audit checks (I-20, I-21, I-21') and are
    NEVER used to dress anything.
    """
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()

    hdr, hdr_line_no = None, None
    for i, line in enumerate(lines):
        if line.startswith("| field |"):
            hdr, hdr_line_no = _hdr_cells(line), i + 1
    if hdr is None:
        raise SystemExit("no header row '| field |' found in %s" % path)

    col = {}
    for role, tag in WEIGHT_COLUMN_HEADERS.items():
        if tag not in hdr:
            raise SystemExit(
                "MF-5 / contract v2: weight column %r (role %r) is not present "
                "in the header of %s.\n  header = %r\n"
                "  The Stage-4 contract binds weight columns BY HEADER TAG, "
                "never by position.  Either the table moved or the adopted "
                "rule changed; neither may be absorbed silently."
                % (tag, role, path, hdr))
        col[role] = hdr.index(tag)

    # the ADOPTED-RULE TAG assertion ([ref] MF-5 / [ref] M5(a) / addendum A-4)
    adopted_tag = WEIGHT_COLUMN_HEADERS["adopted"]
    if "ADOPTED" not in adopted_tag or not adopted_tag.startswith(
            ADOPTED_WEIGHT_RULE):
        raise SystemExit("adopted-rule tag inconsistent: %r vs rule %r"
                         % (adopted_tag, ADOPTED_WEIGHT_RULE))

    rows = {}
    for line in lines:
        if not line.startswith("| F_"):
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) != len(hdr):
            continue
        name, sector, fp, loc, plane, rep, branch = c[0:7]

        def vec(role):
            return tuple(_frac(t) for t in c[col[role]].strip("()").split(","))

        rows[name] = {
            "field": name,
            "sector": sector,
            "fp_label": fp,
            "loc_digits": None if loc == "-" else loc,
            "untwisted_plane": None if plane == "-" else plane,
            "rep": rep,
            "branch_flag": branch,
            # the ADOPTED rule -- the only column that dresses anything
            "n_adopted": vec("adopted"),
            "n_adopted_sum": _frac(c[col["adopted"] + 1]),
            # audit-only columns
            "n_beta": vec("w1beta"),      # W1(beta), SUPERSEDED by W4
            "n_beta_sum": _frac(c[col["w1beta"] + 1]),
            "n_alpha": vec("w1alpha"),    # W1(alpha), branch-excluded
            "n_w2": vec("w2"),            # legacy fold, traceability only
        }

    provenance = {
        "adopted_rule": ADOPTED_WEIGHT_RULE,
        "adopted_rule_marker": ADOPTED_WEIGHT_RULE_MARKER,
        "adopted_column_header": adopted_tag,
        "header_row_line_number": hdr_line_no,
        "header_cells": hdr,
        "column_index_of_each_role": col,
        "binding": ("columns are located BY HEADER TAG, never by position "
                    "([ref] MF-5). A table whose adopted column is renamed, "
                    "moved or removed FAILS THE BUILD."),
    }
    return rows, provenance


def parse_rep(rep: str):
    """'(4,-3,1,1)' -> (4,-3,1,1) over (SU4, SU3h, SU3c, SU2L)."""
    return tuple(int(x) for x in rep.strip("()").split(","))


# ---------------------------------------------------------------------------
# Per-plane dressing classification
# ---------------------------------------------------------------------------

CLASS_A = "A_three_localised"     # 3 legs twisted on plane a -> Theta_{c}(T_a)
CLASS_B = "B_two_localised"       # 2 legs twisted, 1 delocalised -> U24
CLASS_C = "C_none_localised"      # 0 legs twisted -> no instanton on plane a

# [PF-1] The admissibility criterion for a plane factor, stated ONCE and applied
# UNIFORMLY ([ref]).  Every plane record carries the tag; the
# text lives at payload["plane_factor_admissibility_criterion"].
ADMISSIBILITY_CRITERION_TAG = "PF-1"
ADMISSIBILITY_CRITERION = (
    "[PF-1] A plane-a factor of Y_IJK is a HOLOMORPHIC modular form of the "
    "required weight w_a for Gamma(3), holomorphic at all four cusps, whose "
    "q-grade is set by the space-group coset of the fixed points ("
    "Part A: the q-exponents of a twisted-sector coupling are classical "
    "instanton actions, pinned to Q(coset) + Z_{>=0}, INDEPENDENT of the "
    "operator's modular weight).  Stated once and applied uniformly to every "
    "class and every weight.  Consequences, all of which follow from it and "
    "none of which may be applied selectively: dim M_k(Gamma(3)) = k + 1 for "
    "k >= 1 and dim M_0 = 1, with the k+1 monomials Theta_0^{k-b} Theta_c^b a "
    "basis (Liu-Ding 1907.01488 Table 1; Feruglio 1706.08749; carried at "
    "[ref] C-11/C-12).  Hence "
    "weight 0 => a CONSTANT (this excludes branch (alpha) on class A AND "
    "forces THETA_B0_a to be a constant -- the delivered version used the "
    "inference for the first and refused it for the second); weight 1 at "
    "grade 0 => the one-dimensional line spanned by Theta_0; NEGATIVE weight "
    "=> identically zero.")


def classify_plane(legs_meta, a: int):
    """
    Classify plane a (0-based) for one trilinear.

    Returns dict with the dressing class, the localised legs' canonical labels,
    the coset label (where determined), Q_min, and the MODULAR WEIGHT the plane-a
    dressing factor must carry.

    Weight requirement [ref]: under a modular transformation
    acting on plane a alone, W -> J^{-1} W and Phi_I -> J^{n_I^(a)} rho Phi_I.
    So the plane-a factor of Y_IJK must be a modular form of weight

        w_a  =  -1  -  sum_I n_I^{(a)}

    This is [ref]'s identity, run per plane on the real
    branch-(beta) weight table instead of on the idealised "three legs at -2/3".
    """
    etas = [ETA[m["sector"]][a] for m in legs_meta]
    localised = [i for i, e in enumerate(etas) if e != 0]
    labels = []
    for i in localised:
        P = legs_meta[i]["locus"][a]
        labels.append(P)

    n_sum = sum(m["n_adopted"][a] for m in legs_meta)
    w_req = Fraction(-1) - n_sum
    n_sum_beta = sum(m["n_beta"][a] for m in legs_meta)
    w_req_beta = Fraction(-1) - n_sum_beta
    n_sum_alpha = sum(m["n_alpha"][a] for m in legs_meta)
    w_req_alpha = Fraction(-1) - n_sum_alpha
    n_sum_w2 = sum(m["n_w2"][a] for m in legs_meta)
    w_req_w2 = Fraction(-1) - n_sum_w2

    out = {
        "plane": a + 1,
        "eta_per_leg": [str(e) for e in etas],
        "eta_sum": str(sum(etas)),
        "point_group_ok": (sum(etas) % 1 == 0),
        "n_localised": len(localised),
        "localised_legs": [legs_meta[i]["field"] for i in localised],
        "localised_labels": labels,
        "weight_rule_adopted": ADOPTED_WEIGHT_RULE,
        "sum_n_adopted": str(n_sum),
        "required_form_weight": str(w_req),
        # audit columns -- superseded / excluded rules, never used to dress
        "sum_n_beta_SUPERSEDED": str(n_sum_beta),
        "required_form_weight_beta_SUPERSEDED": str(w_req_beta),
        "sum_n_alpha": str(n_sum_alpha),
        "required_form_weight_alpha": str(w_req_alpha),
        "sum_n_w2": str(n_sum_w2),
        "required_form_weight_w2": str(w_req_w2),
        "admissibility_criterion": ADMISSIBILITY_CRITERION_TAG,
    }

    if len(localised) == 0:
        # Contract v2 / W4: the 45 formerly-gapped slots now require weight 0
        # and join the 15 allowed U^3 slots -- 60 @ w = 0.  U25 is CLOSED.
        # The residual 12 (4 @ w=2, 8 @ w=-1) lie ENTIRELY inside the four
        # eps_abc-vanishing trilinears and are MOOT.  A-5.1 / A-5.2.
        carried_PHI_W2_slot = (w_req_beta not in (Fraction(0),))
        if w_req == 0:
            out.update({
                "dressing_class": CLASS_C,
                "subclass": "C0_weight0",
                "coset_label": None,
                "Q_min": "0",
                "theta_factor": "1",
                "fixture_factor_kind": "CONST_1",
                "T_dependence": False,
                "status": "DERIVED",
                "was_PHI_W2_slot_under_W1beta": carried_PHI_W2_slot,
                "reason": ("no leg is twisted on this plane; "
                           "[ref] (Liouville / no "
                           "rational curves on T^2) gives S_cl = 0, so the plane "
                           "contributes the factor 1 exactly -- and under the "
                           "ADOPTED rule W4 the required form weight is 0, so "
                           "the constant 1 also closes the modular bookkeeping. "
                           + ("This slot required weight %s under the SUPERSEDED "
                              "W1(beta) and was carried as the symbolic PHI_W2 "
                              "slot of U25; W4 CLOSES it -- the weight was never "
                              "2, it is 0, and a constant is exactly a weight-0 "
                              "object [ref] A-5.2)."
                              % str(w_req_beta) if carried_PHI_W2_slot else "")),
            })
        else:
            out.update({
                "dressing_class": CLASS_C,
                "subclass": "C_gapped_MOOT_eps_abc",
                "coset_label": None,
                "Q_min": "0",
                "theta_factor": "0  [MOOT -- the coupling vanishes identically]",
                # deliberately NOT "CONST_1": this slot's factor is never
                # consumed, because its row carries N_t := 0 and is OMITTED
                # from W_Y.  Labelling it a constant would assert something
                # about an object that does not enter the potential -- the
                # under-labelling failure mode this contract has recorded
                # three times (Sec.9).
                "fixture_factor_kind": None,
                "fixture_factor_kind_reason": (
                    "null BY DESIGN. The row's amplitude_status is "
                    "VANISHES_IDENTICALLY_eps_abc, so N_t := 0 and the row is "
                    "OMITTED from W_Y; no plane factor is ever consumed. A "
                    "consumer that reads a non-null kind here is reading a row "
                    "it should not be assembling."),
                "T_dependence": False,
                "status": "MOOT_eps_abc_zero",
                "was_PHI_W2_slot_under_W1beta": carried_PHI_W2_slot,
                "reason": ("no leg is twisted on this plane, and under the "
                           "ADOPTED rule W4 the required form weight is %s != 0. "
                           "Every such slot lies inside one of the four "
                           "eps_abc-vanishing trilinears, whose amplitude is "
                           "identically zero, so the slot is MOOT: 4 slots at "
                           "w = 2 and 8 at w = -1, 12 in total, and NONE in a "
                           "surviving coupling. Asserted by check I-21p. "
                           "(Negative weight independently forces vanishing -- "
                           "I-19.) U25 is CLOSED; this is not a gap."
                           % str(w_req)),
            })
        return out

    if len(localised) == 3:
        assert None not in labels
        ssum = sum(labels) % 3
        distinct = len(set(labels))
        if distinct == 1:
            coset, qmin, theta = "c=0", "0", "Theta_0(T_%d)" % (a + 1)
            kind = "THETA_0"
        elif distinct == 3:
            coset, qmin, theta = "c!=0", "1/3", "Theta_c(T_%d)" % (a + 1)
            kind = "THETA_C"
        else:
            coset, qmin, theta, kind = "INCONSISTENT", None, None, None
        out.update({
            "dressing_class": CLASS_A,
            "subclass": "A_weight1",
            "fixture_factor_kind": kind,
            "weight_closes_at_1": (w_req == 1),
            "label_sum_mod3": ssum,
            "space_group_ok": (ssum == 0),
            "n_distinct_labels": distinct,
            "coset_label": coset,
            "Q_min": qmin,
            "theta_factor": theta,
            "T_dependence": True,
            "status": "DERIVED",
            "reason": ("three localised legs; [ref] "
                       "applies verbatim: c = 0 iff all three sit at the same "
                       "fixed point, c != 0 iff all three are distinct"),
        })
        return out

    # len(localised) == 2  -> the case Sec.F.1 does not cover
    assert len(localised) == 2, localised
    assert None not in labels
    # Contract v2 / W4: ALL 540 class-B slots require weight 0 -> CONSTANT.
    # The 450/90 asymmetry of the superseded W1(beta) is GONE, and [PF-1]'s
    # "stated once and applied uniformly" is satisfied by construction (A-5.3).
    sub = "B0_weight0" if w_req == 0 else "B_weightOTHER"
    if w_req == 0:
        fac = ("THETA_B0_%d = const  [FIXED under [PF-1]: dim M_0(Gamma(3)) = 1, "
               "so a weight-0 holomorphic form IS a constant. Absorbable into "
               "N_IJK; U24 residue CLOSED]" % (a + 1))
        qmin = "0"
    else:
        fac = "THETA_B_%d  [UNEXPECTED under W4, weight %s]" % (a + 1, str(w_req))
        qmin = None
    out.update({
        "dressing_class": CLASS_B,
        "subclass": sub,
        "fixture_factor_kind": "CONST_1",
        "was_THETA_B1_slot_under_W1beta": (w_req_beta == 1),
        "labels_coincide": (labels[0] == labels[1]),
        "label_difference_mod3": (labels[0] - labels[1]) % 3,
        "delocalised_leg": [m["field"] for i, m in enumerate(legs_meta)
                            if i not in localised][0],
        "delocalised_leg_is_untwisted": [
            m["sector"] == "U" for i, m in enumerate(legs_meta)
            if i not in localised][0],
        "coset_label": "c=0 (coincident pair)",
        "Q_min": qmin,
        "theta_factor": fac,
        "T_dependence": False,
        "status": "FIXED_up_to_P6  [U24 residue CLOSED by W4]",
        "reason": ("exactly two legs are twisted on this plane and the third is "
                   "delocalised; [ref] is written for "
                   "three twisted legs and does not cover this configuration "
                   "VERBATIM. SP-1 check I-L establishes the two labels COINCIDE "
                   "in all such planes of MSSM61, so the coset is c = 0 and the "
                   "q-grade is 0; modular covariance fixes the weight to %s. "
                   "Under [PF-1] applied uniformly, weight + grade then fix the "
                   "FUNCTION: dim M_0(Gamma(3)) = 1, so a holomorphic weight-0 "
                   "form IS a constant, absorbable into N_IJK, i.e. into P6. "
                   "Under the ADOPTED rule W4 this is the case on ALL 540 "
                   "class-B slots -- the superseded W1(beta) split them "
                   "450 @ w=1 (Theta_0-dressed) / 90 @ w=0, and that asymmetry "
                   "is GONE [ref] A-5.3). The residual "
                   "T-dependence the 450 carried -- O(q_a) = 6 eps_a^3, "
                   "2.0e-5 at eps = 0.015 -- is now exactly ZERO. The U24 "
                   "residue is CLOSED; the rho_{T'}-component check survives "
                   "only as corroboration of the grade-0 coset reading."
                   % str(w_req)),
    })
    return out


# ---------------------------------------------------------------------------
# Hidden-sector bookkeeping (ADS ingredients)
# ---------------------------------------------------------------------------

def hidden_slots(rep):
    """
    Cross-factor-weighted slot counts for one Basis-C multiplet.
    Weighting convention: [ref] -- a multiplet
    in rep (r4, r3h, r3c, r2) supplies dim(other non-abelian factors) copies of
    each non-trivial factor's rep.
    """
    r4, r3h, r3c, r2 = rep
    d = lambda r: abs(r) if r != 0 else 1
    out = {"su4_fund": 0, "su4_antifund": 0, "su4_sextet": 0,
           "su3h_trip": 0, "su3h_antitrip": 0}
    mult4 = d(r3h) * d(r3c) * d(r2)
    mult3h = d(r4) * d(r3c) * d(r2)
    if r4 == 4:
        out["su4_fund"] = mult4
    elif r4 == -4:
        out["su4_antifund"] = mult4
    elif abs(r4) == 6:
        out["su4_sextet"] = mult4
    if r3h == 3:
        out["su3h_trip"] = mult3h
    elif r3h == -3:
        out["su3h_antitrip"] = mult3h
    return out


def is_full_singlet(rep):
    return rep == (1, 1, 1, 1)


def is_hidden_charged(rep):
    return rep[0] != 1 or rep[1] != 1


def is_nonabelian_singlet(rep):
    return rep == (1, 1, 1, 1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    checks = {}

    terms = parse_W(W_RAW)
    weights, weight_provenance = parse_weights(WEIGHTS_MD)
    with open(SP1_JSON, "r", encoding="utf-8") as fh:
        sp1 = json.load(fh)
    roles = sp1["field_roles"]

    # ---- I-1: inventory integrity -------------------------------------------
    checks["I-1_term_count"] = {
        "statement": "the raw orbifolder block parses to exactly 360 trilinears",
        "value": len(terms), "expected": 360, "pass": len(terms) == 360}
    checks["I-2_field_count"] = {
        "statement": "the frozen weight table carries exactly 258 Basis-C rows",
        "value": len(weights), "expected": 258, "pass": len(weights) == 258}
    all_legs = sorted({f for t in terms for f in t})
    unknown = [f for f in all_legs if f not in weights or f not in roles]
    checks["I-3_leg_join"] = {
        "statement": "every leg of every trilinear joins to both frozen tables",
        "n_distinct_legs": len(all_legs), "unjoined": unknown,
        "pass": not unknown}
    if unknown:
        raise SystemExit("unjoined legs: %r" % unknown)

    # ---- assemble per-field metadata ----------------------------------------
    meta = {}
    for name, w in weights.items():
        r = roles[name]
        rep = parse_rep(w["rep"])
        # SP-1's canonical locus is the frozen per-plane fixed-point coordinate.
        locus = r["locus"] if r["locus"] is not None else [None, None, None]
        meta[name] = {
            "field": name,
            "sector": w["sector"],
            "fp_label": w["fp_label"],
            "loc_digits": w["loc_digits"],
            "locus": locus,
            "rep": rep,
            "rep_str": w["rep"],
            "role": r["role"],
            "class_id": r["class_id"],
            "n_adopted": w["n_adopted"],
            "n_adopted_sum": w["n_adopted_sum"],
            "n_beta": w["n_beta"],
            "n_alpha": w["n_alpha"],
            "n_w2": w["n_w2"],
            "n_beta_sum": w["n_beta_sum"],
            "untwisted_plane": w["untwisted_plane"],
        }

    # ---- I-4: locus <-> eta consistency (free plane == eta_a == 0) ----------
    bad = []
    for name, m in meta.items():
        eta = ETA[m["sector"]]
        for a in range(3):
            free = (m["locus"][a] is None)
            if free != (eta[a] == 0):
                bad.append((name, a + 1, str(eta[a]), m["locus"][a]))
    checks["I-4_locus_matches_twist"] = {
        "statement": ("for every field and plane, the SP-1 canonical locus is "
                      "undefined iff the sector's twist eta_a vanishes"),
        "violations": bad, "n_tested": 258 * 3, "pass": not bad}

    # ---- I-5: conjugation-invariance of the localisation pattern -----------
    # branch (beta) says the physical twist is eta(-k,-l).  Check that this
    # changes NO plane's localised/delocalised status  --  [ref](i).
    def conj_label(s):
        if s == "U":
            return "U"
        k, l = s[2], s[4]
        return "T(%d,%d)" % ((-int(k)) % 3, (-int(l)) % 3)
    bad = []
    for s in ETA:
        e, ec = ETA[s], ETA[conj_label(s)]
        for a in range(3):
            if (e[a] == 0) != (ec[a] == 0):
                bad.append((s, a + 1))
    checks["I-5_branch_independence_of_localisation"] = {
        "statement": ("the set of planes on which a sector is localised is "
                      "identical for the label and its CPT conjugate, so the "
                      "dressing-class assignment is independent of the U17 "
                      "branch (alpha)/(beta) ruling"),
        "violations": bad, "pass": not bad}

    # ---- build the term table -----------------------------------------------
    eps_set = {tuple(sorted(t)) for t in EPS_ABC_VANISHING}
    rows = []
    sig_census = Counter()
    pg_viol, sg_viol, coincide_viol, inconsistent = [], [], [], []
    class_census = Counter()

    for idx, t in enumerate(terms):
        lm = [meta[f] for f in t]
        sig = tuple(sorted(m["sector"] for m in lm))
        sig_census[sig] += 1
        planes = [classify_plane(lm, a) for a in range(3)]
        for p in planes:
            class_census[p["dressing_class"]] += 1
            if not p["point_group_ok"]:
                pg_viol.append((idx, p["plane"]))
            if p["dressing_class"] == CLASS_A:
                if not p["space_group_ok"]:
                    sg_viol.append((idx, p["plane"]))
                if p["coset_label"] == "INCONSISTENT":
                    inconsistent.append((idx, p["plane"]))
            if p["dressing_class"] == CLASS_B and not p["labels_coincide"]:
                coincide_viol.append((idx, p["plane"]))

        vanishes = tuple(sorted(t)) in eps_set
        reps = [m["rep"] for m in lm]

        # theta-product string, in Convention M.  Under the ADOPTED rule W4
        # ONLY the class-A planes carry any T-dependence: the 540 class-B and
        # 72 class-C slots are constants absorbed into N_IJK (A-5.3, A-5.2).
        factors = [p["theta_factor"] for p in planes
                   if p["dressing_class"] == CLASS_A]
        prod = " * ".join(factors) if factors else "1"

        # the machine-readable per-plane fixture factor, so that no implementer
        # has to parse `theta_factor`'s prose.  Exactly one of three values.
        kinds = [p.get("fixture_factor_kind") for p in planes]

        # the wrapped-coordinate set for gate 5 / D9 (ADMITTED_COORDS).
        # CONTRACT v2: CLASS-A PLANES ONLY (addendum A-6.1).  D9 tightens.
        admitted = ["T_%d" % p["plane"] for p in planes
                    if p["dressing_class"] == CLASS_A]
        # gate 3 / F20: lambda_{T_a} = Q_min > 0 only on c != 0 planes
        lam = {}
        for p in planes:
            if p["dressing_class"] == CLASS_A:
                lam["T_%d" % p["plane"]] = p["Q_min"]

        leading_eps_power = sum(
            1 for p in planes
            if p["dressing_class"] == CLASS_A and p["coset_label"] == "c!=0")

        rows.append({
            "term_id": "W3_%03d" % (idx + 1),
            "legs": list(t),
            "sectors": [m["sector"] for m in lm],
            "sector_signature": "|".join(sig),
            "fp_labels": [m["fp_label"] for m in lm],
            "canonical_locus": [m["locus"] for m in lm],
            "reps": [m["rep_str"] for m in lm],
            "roles": [m["role"] for m in lm],
            "modular_weights_adopted": [
                [str(x) for x in m["n_adopted"]] for m in lm],
            "modular_weights_beta_SUPERSEDED": [
                [str(x) for x in m["n_beta"]] for m in lm],
            "modular_weights_alpha": [[str(x) for x in m["n_alpha"]] for m in lm],
            # NOTE: modular weight is a PER-PLANE statement [ref]
            # Sec.4.5 -- SL(2,Z) acts on one plane at a time).  There is no
            # meaningful "total" weight; see planes[*].required_form_weight.
            "required_form_weights": [
                p["required_form_weight"] for p in planes],
            "planes": planes,
            "Y_dressing": {
                "form": "Y_IJK(T) = N_IJK * " + prod,
                "N_slot": "N_%s_%s_%s" % t,
                "N_status": "OPEN -- P6 / [ref] DEFERRED D1",
                "theta_product": prod,
                "fixture_factor_kind_per_plane": kinds,
                "admitted_coords": admitted,
                "lambda_per_coord": lam,
                "leading_eps_power": leading_eps_power,
                "leading_magnitude": ("|Y| = |N| * 3^%d * eps^%d * (1 + O(eps^3))"
                                      % (leading_eps_power, leading_eps_power)),
            },
            "amplitude_status": ("VANISHES_IDENTICALLY_eps_abc" if vanishes
                                 else "NONZERO_at_selection_rule_level"),
            "selection_rule_provenance": {
                "existence": ("orbifolder 1.2.1 create coupling(F F F), "
                              "exhaustive scan over all 258 left-chiral "
                              "multiplets; out_step3_all_trilinears.txt"),
                "point_group_recomputed_here": all(p["point_group_ok"] for p in planes),
                "space_group_recomputed_here": all(
                    p.get("space_group_ok", True) for p in planes),
                "amplitude_check_not_done_by_orbifolder": (
                    "eps_abc antisymmetry of W_untw is an amplitude statement, "
                    "not a selection rule -- [ref]"),
            },
            "hidden_mass_operator": None,   # filled below
        })

    checks["I-6_sector_signature_census"] = {
        "statement": ("the 360 reproduce the frozen [ref] sector census "
                      "225/81/27/18/9"),
        "value": {"|".join(k): v for k, v in sorted(sig_census.items())},
        "expected": {"|".join(k): v for k, v in
                     sorted(EXPECTED_SIGNATURE_CENSUS.items())},
        "pass": dict(sig_census) == EXPECTED_SIGNATURE_CENSUS}
    checks["I-7_point_group_rule"] = {
        "statement": ("sum of the three legs' twists is an integer on every "
                      "plane of every trilinear (1080 tests)"),
        "n_tested": 1080, "violations": pg_viol, "pass": not pg_viol}
    checks["I-8_space_group_sum_rule"] = {
        "statement": ("where all three legs are localised, the canonical labels "
                      "satisfy P1+P2+P3 = 0 (mod 3) -- reproduces SP-1 check I-L"),
        "n_tested": class_census[CLASS_A], "violations": sg_viol,
        "pass": not sg_viol}
    checks["I-9_two_leg_coincidence"] = {
        "statement": ("where exactly two legs are localised, their canonical "
                      "labels coincide -- reproduces SP-1 check I-L"),
        "n_tested": class_census[CLASS_B], "violations": coincide_viol,
        "pass": not coincide_viol}
    checks["I-10_coset_dichotomy"] = {
        "statement": ("in every class-A plane the three labels are either all "
                      "equal or all distinct -- the only two solutions of "
                      "P1+P2+P3 = 0 (mod 3); no third coset class arises"),
        "violations": inconsistent, "pass": not inconsistent}

    # ---- I-11: global-orientation invariance (SP-1 amendment N6) ------------
    # A global flip P_a -> -P_a must move no dressing class.
    flipped_bad = []
    for row in rows:
        for p in row["planes"]:
            if p["dressing_class"] == CLASS_A:
                fl = [(-x) % 3 for x in p["localised_labels"]]
                if (len(set(fl)) != p["n_distinct_labels"]
                        or sum(fl) % 3 != p["label_sum_mod3"]):
                    flipped_bad.append(row["term_id"])
            elif p["dressing_class"] == CLASS_B:
                fl = [(-x) % 3 for x in p["localised_labels"]]
                if (fl[0] == fl[1]) != p["labels_coincide"]:
                    flipped_bad.append(row["term_id"])
    # ---- I-16 / I-17: modular-weight closure, per plane ---------------------
    wcen = Counter()
    for row in rows:
        for p in row["planes"]:
            wcen[(p["dressing_class"], p["required_form_weight"])] += 1
    a_ok = all(p["required_form_weight"] == "1"
               for r in rows for p in r["planes"]
               if p["dressing_class"] == CLASS_A)
    eta_sum_A = Counter(p["eta_sum"] for r in rows for p in r["planes"]
                        if p["dressing_class"] == CLASS_A)
    checks["I-16_class_A_weight_closure"] = {
        "statement": ("on EVERY plane where all three legs are localised, the "
                      "ADOPTED (W4) weights give sum_I n_I^(a) = -2, so the "
                      "required dressing-form weight is exactly +1 -- which is "
                      "the weight of the Gamma(3) doublet (Theta_0, Theta_c). "
                      "[ref] run on the real table. "
                      "W4 and the superseded W1(beta) AGREE IDENTICALLY on "
                      "class A: no class-A leg has eta_a = 0 on its own plane, "
                      "which is the single clause in which the rules differ "
                      "[ref] A-5.5)."),
        "n_tested": class_census[CLASS_A],
        "weights_seen": sorted({p["required_form_weight"] for r in rows
                                for p in r["planes"]
                                if p["dressing_class"] == CLASS_A}),
        "weights_seen_under_SUPERSEDED_W1beta": sorted(
            {p["required_form_weight_beta_SUPERSEDED"] for r in rows
             for p in r["planes"] if p["dressing_class"] == CLASS_A}),
        "actual_content_restated_A9": (
            "The whole content of I-16 and I-20 is ONE BIT. A class-A plane has "
            "three legs with eta_a in {1/3, 2/3} and sum eta_a in Z, whose only "
            "solutions are (1/3,1/3,1/3) with sum 1 and (2/3,2/3,2/3) with "
            "sum 2 -- so ALL THREE LEGS OF A CLASS-A PLANE CARRY THE SAME "
            "TWIST. With w_beta = -1 + sum eta and w_alpha = 2 - sum eta, "
            "w_beta = 1 <=> sum eta = 2 <=> w_alpha = 0. I-16 and I-20 "
            "therefore assert exactly: EVERY CLASS-A PLANE OF MSSM61 HAS "
            "sum_a eta = 2. Stated that way it is checkable by hand."),
        "eta_sum_census_over_class_A": dict(eta_sum_A),
        "MODEL_CONTINGENT": (
            "This is a fact about MSSM61, not a structural one. A class-A plane "
            "with all three legs at eta = 1/3 would give w_beta = 0 and "
            "w_alpha = 1 -- and the branch corroboration of I-20 would point "
            "THE OTHER WAY. MSSM61 has no such plane; another catalog model "
            "may. [ref]"),
        "pass": a_ok and set(eta_sum_A) == {"2"}}
    checks["I-17_weight_closure_census"] = {
        "statement": ("full per-plane census of the required dressing-form "
                      "weight w_a = -1 - sum_I n_I^(a) under the ADOPTED rule "
                      "W4. CONTRACT v2: this census now CLOSES -- it no longer "
                      "splits class B and no longer exposes a class-C gap in "
                      "any surviving coupling. Asserted, not merely reported."),
        "census": {"%s|w=%s" % k: v for k, v in sorted(wcen.items())},
        "expected": {"A_three_localised|w=1": 468,
                     "B_two_localised|w=0": 540,
                     "C_none_localised|w=-1": 8,
                     "C_none_localised|w=0": 60,
                     "C_none_localised|w=2": 4},
        "pass": ({"%s|w=%s" % k: v for k, v in sorted(wcen.items())}
                 == {"A_three_localised|w=1": 468,
                     "B_two_localised|w=0": 540,
                     "C_none_localised|w=-1": 8,
                     "C_none_localised|w=0": 60,
                     "C_none_localised|w=2": 4}),
        "note": ("class A: 468/468 at w=1 (the Gamma(3) doublet). class B: "
                 "540/540 at w=0 -- CONSTANTS, uniformly; the superseded "
                 "W1(beta) split them 450 @ w=1 / 90 @ w=0 and that asymmetry "
                 "is gone. class C: 60 at w=0 (the 15 allowed U^3 slots PLUS "
                 "the 45 that were U25's PHI_W2 slots), and 12 residual "
                 "(4 @ w=2, 8 @ w=-1) lying ENTIRELY inside the four "
                 "eps_abc-vanishing U^3 terms, hence MOOT. 468+540+72 = 1080, "
                 "0 gapped slots in any surviving coupling."),
        "superseded_census_W1beta_quoted_in_place": {
            "%s|w=%s" % k: v for k, v in sorted(Counter(
                (p["dressing_class"], p["required_form_weight_beta_SUPERSEDED"])
                for r in rows for p in r["planes"]).items())}}

    # ---- I-18: the weight gap correlates exactly with the eps_abc result ----
    gapped_terms = sorted({r["term_id"] for r in rows for p in r["planes"]
                           if p["dressing_class"] == CLASS_C
                           and p["required_form_weight"] != "0"
                           and not r["amplitude_status"].startswith("VANISHES")})
    van_gap = sorted({r["term_id"] for r in rows for p in r["planes"]
                      if p["dressing_class"] == CLASS_C
                      and p["required_form_weight"] not in ("0", "1")
                      and r["amplitude_status"].startswith("VANISHES")})
    # the 57 slots that carried the symbolic PHI_W2_a under the SUPERSEDED rule
    legacy_phi_w2 = [(r["term_id"], p["plane"]) for r in rows
                     for p in r["planes"]
                     if p["dressing_class"] == CLASS_C
                     and p.get("was_PHI_W2_slot_under_W1beta")]
    legacy_phi_w2_surviving = [
        (tid, pl) for (tid, pl) in legacy_phi_w2
        if not next(r for r in rows if r["term_id"] == tid)
        ["amplitude_status"].startswith("VANISHES")]
    checks["I-18_weight_gap_localisation"] = {
        "statement": ("CONTRACT v2 -- THIS CHECK INVERTS UNDER W4. Superseded "
                      "statement, quoted in place [ref]: 'the "
                      "class-C weight gap sits on exactly the 45 couplings with "
                      "signature U.T(1,2).T(2,1) (plane 3) and U.T(0,1).T(0,2) "
                      "(plane 2), one gapped plane each'. Under the ADOPTED "
                      "rule W4 those 45 require weight 0, a constant fills them, "
                      "and the gap is GONE: ZERO surviving couplings are gapped. "
                      "The 57 slots that carried the symbolic PHI_W2_a under "
                      "W1(beta) are identified explicitly below so the closure "
                      "is auditable slot by slot (45 surviving + 12 moot)."),
        "n_legacy_PHI_W2_slots_under_W1beta": len(legacy_phi_w2),
        "n_legacy_PHI_W2_slots_in_SURVIVING_couplings": len(
            legacy_phi_w2_surviving),
        "required_weight_of_those_45_under_W4": sorted(
            {p["required_form_weight"] for r in rows for p in r["planes"]
             if p["dressing_class"] == CLASS_C
             and p.get("was_PHI_W2_slot_under_W1beta")
             and not r["amplitude_status"].startswith("VANISHES")}),
        "the_U_leg_observation_is_a_CONSEQUENCE_not_a_finding": (
            "in all 45 the untwisted leg's plane of descent IS the class-C "
            "plane (27 x plane 3, 18 x plane 2), 45/45. [ref]"
            "A12: this is NOT an independent finding -- it is FORCED by the "
            "weight census. A class-C plane at w = 1 is absent from the "
            "census, and w_a = -1 + (#legs descending from plane a) on an "
            "untwisted leg, so the U leg must descend from the gapped plane. "
            "Verified 45/45; recorded as a consequence."),
        "n_gapped_nonzero_terms_under_W4": len(gapped_terms),
        "gapped_signatures": sorted({r["sector_signature"] for r in rows
                                     if r["term_id"] in gapped_terms}),
        "vanishing_terms_also_gapped": van_gap,
        "allowed_U3_terms_gap_free": sorted(
            {r["term_id"] for r in rows if r["sector_signature"] == "U|U|U"
             and not r["amplitude_status"].startswith("VANISHES")}),
        "pass": (len(gapped_terms) == 0 and len(van_gap) == 4
                 and len(legacy_phi_w2) == 57
                 and len(legacy_phi_w2_surviving) == 45)}

    # ---- I-19: negative required weight => the coupling cannot be dressed ---
    neg = defaultdict(list)
    for row in rows:
        for p in row["planes"]:
            if Fraction(p["required_form_weight"]) < 0:
                neg[row["term_id"]].append(p["plane"])
    neg_van = {k: v for k, v in neg.items()
               if any(r["term_id"] == k
                      and r["amplitude_status"].startswith("VANISHES")
                      for r in rows)}
    checks["I-19_negative_weight_forces_vanishing"] = {
        "statement": ("a holomorphic modular form of NEGATIVE weight, holomorphic "
                      "on H and at the cusps, is identically zero. Any coupling "
                      "whose required plane-a dressing weight w_a = -1 - sum_I "
                      "n_I^(a) is negative therefore has NO admissible dressing "
                      "and its amplitude must vanish. This fires on exactly the "
                      "four eps_abc-vanishing trilinears (two planes each at "
                      "w = -1) and on NONE of the other 356."),
        "scope_RESCOPED_by_gate_SP3_A5": (
            "This is NOT a fourth INDEPENDENT derivation, and the delivered "
            "wording that called it one -- 'disjoint from... the "
            "plane-of-descent assignment' -- is WITHDRAWN. For a U^3 coupling "
            "w_a = -1 + (#legs descending from plane a) and sum_a (#legs) = 3, "
            "so ( some plane has w_a < 0 ) <=> ( some plane has 0 descending "
            "legs ) <=> ( the three descent planes are NOT all distinct ) <=> "
            "( eps_{abc} = 0 ). The two tests are LOGICALLY EQUIVALENT given "
            "the same input, namely [ref]'s "
            "plane-of-descent assignment. What is genuinely new is that a "
            "DIFFERENT second ingredient -- modular covariance, in place of the "
            "10d eps_{abc} antisymmetry -- reaches the same conclusion from "
            "that input. It is a CROSS-FRAMEWORK CONSISTENCY CHECK, and it is "
            "strictly MORE assumption-laden than the eps_{abc} argument, being "
            "conditional on U1 and on rule W1, which that argument is not."),
        "terms_with_negative_weight_plane": {k: v for k, v in sorted(neg.items())},
        "n_such_terms": len(neg),
        "all_are_eps_abc_vanishing": set(neg) == set(neg_van),
        "no_surviving_coupling_affected": all(
            not r["amplitude_status"].startswith("NONZERO") for r in rows
            if r["term_id"] in neg),
        "pass": (len(neg) == 4 and set(neg) == set(neg_van))}

    # ---- I-20: the branch ruling, re-tested from the coupling side ----------
    a_beta = {p["required_form_weight"] for r in rows for p in r["planes"]
              if p["dressing_class"] == CLASS_A}
    a_alpha = {p["required_form_weight_alpha"] for r in rows for p in r["planes"]
               if p["dressing_class"] == CLASS_A}
    checks["I-20_branch_ruling_from_the_coupling_side"] = {
        "statement": ("under branch (beta) every class-A plane requires a "
                      "weight-1 dressing form -- exactly the weight of the "
                      "Gamma(3) doublet (Theta_0, Theta_c) that "
                      "[ref] supplies. Under branch "
                      "(alpha) every class-A plane requires weight 0, for which "
                      "the only holomorphic candidate is a constant -- i.e. NO "
                      "worldsheet-instanton dressing at all, contradicting the "
                      "Sec.F.1 form. This CORROBORATES the [ref] ruling for "
                      "(beta) from the coupling side."),
        "beta_weights_on_class_A": sorted(a_beta),
        "alpha_weights_on_class_A": sorted(a_alpha),
        "caveat": ("NOT logically independent of [ref]'s checks I3/I4: both are "
                   "driven by the same per-plane weight sum. What is new is that "
                   "the test is run against the INSTANTON FORM rather than "
                   "against the T^2/Z_3 ground-state sum rule. Reported as "
                   "corroboration, and U1/U17 are NOT closed by it."),
        "alpha_exclusion_uses_PF1": (
            "the (alpha) exclusion is 'weight 0 => the only holomorphic "
            "candidate is a constant => no dressing at all'. That inference is "
            "[PF-1] (dim M_0(Gamma(3)) = 1) and it is now applied UNIFORMLY: "
            "the same inference fixes THETA_B0_a to be a constant. The "
            "delivered version used it here and refused it there; both cannot "
            "stand. [ref]"),
        "MODEL_CONTINGENT": (
            "see I-16: the corroboration rests on every class-A plane of "
            "MSSM61 having sum_a eta = 2, which is model-specific and would "
            "REVERSE on an all-eta=1/3 class-A plane. [ref]"),
        "pass": (a_beta == {"1"} and a_alpha == {"0"})}

    # ---- I-21: the SAME identity run on the superseded W2 column ------------
    # [ref]  W2 is the legacy fold n_a = -fold(eta_a), carried
    # in the frozen table "for traceability only".  Running the coupling-side
    # weight identity on it is a DECISIVE exclusion, and it is stronger than the
    # existing docstring argument of [ref]
    w2cen = Counter()
    for row in rows:
        for p in row["planes"]:
            w2cen[(p["dressing_class"], p["required_form_weight_w2"])] += 1
    w2_B = {w: n for (cl, w), n in w2cen.items() if cl == CLASS_B}
    w2_B_nonintegral = {w: n for w, n in w2_B.items()
                        if Fraction(w).denominator != 1}
    w2_C_gapped = sum(n for (cl, w), n in w2cen.items()
                      if cl == CLASS_C and w not in ("0", "1"))
    w2_C_gapped_in_surviving = sum(
        1 for r in rows for p in r["planes"]
        if p["dressing_class"] == CLASS_C
        and p["required_form_weight_w2"] not in ("0", "1")
        and not r["amplitude_status"].startswith("VANISHES"))
    checks["I-21_W2_coupling_side_exclusion"] = {
        "statement": ("the per-plane weight identity w_a = -1 - sum_I n_I^(a), "
                      "run on the SUPERSEDED W2 column of the frozen table. W2 "
                      "requires a modular form of weight -1/3 on all 540 "
                      "class-B slots. A NON-INTEGRAL weight is not a form at "
                      "all, so this is a DECISIVE COUPLING-SIDE EXCLUSION of "
                      "W2 -- independent of, and stronger than, "
                      "[ref]'s existing argument (that W2 "
                      "contradicts its own docstring)."),
        "census": {"%s|w=%s" % k: v for k, v in sorted(w2cen.items())},
        "class_B_weights": w2_B,
        "class_B_non_integral_weights": w2_B_nonintegral,
        "class_C_gapped_slots_under_W2": w2_C_gapped,
        "class_C_gapped_slots_under_W2_in_SURVIVING_couplings":
            w2_C_gapped_in_surviving,
        "the_sharp_statement": (
            "NO MEMBER OF THE FROZEN {W1, W2} PAIR MAKES THE MODULAR "
            "BOOKKEEPING CLOSE ON ALL 1080 SLOTS. W1 closes class A (468 at "
            "w = 1) and class B (450 at w = 1, 90 at w = 0) and BREAKS class C "
            "on 45 SURVIVING couplings. W2 CLOSES those 45 (class C collapses "
            "to 60 at w = 0, the residual 4 at w = 2 and 8 at w = -1 sitting "
            "entirely inside the four eps_abc-vanishing terms, hence moot) but "
            "BREAKS class A (w = 0, i.e. no dressing at all, contradicting the "
            "Sec.F.1 form) and BREAKS class B (fractional weight -1/3, not a "
            "form). This is a new, sharp, decision-relevant fact for U1."),
        "cross_reference": ("[ref] register entry U1, by dated "
                           "addendum 2026-08-03 (post-[ref])"),
        "scope": ("a statement about the COUPLING side of the weight "
                  "bookkeeping. It does not by itself settle U1's "
                  "equation-level Ibanez-Lust reading, and no verdict on U1 is "
                  "declared here."),
        "pass": (w2_B == {"-1/3": 540} and w2_C_gapped_in_surviving == 0)}

    # ---- I-21p: the FOUR-RULE closure census (contract v2, addendum A-5.1) ---
    # The census that SELECTS W4: it is the only one of the four candidate
    # rules under which no slot of any SURVIVING coupling is gapped.
    ROLE_KEY = {"adopted (W4)": "required_form_weight",
                "W1(beta) SUPERSEDED": "required_form_weight_beta_SUPERSEDED",
                "W1(alpha) excluded": "required_form_weight_alpha",
                "W2 legacy fold": "required_form_weight_w2"}
    closure = {}
    for label, key in ROLE_KEY.items():
        cen = Counter()
        gapped_all, gapped_surv = 0, 0
        for r in rows:
            surviving = not r["amplitude_status"].startswith("VANISHES")
            for p in r["planes"]:
                w = p[key]
                cen["%s|w=%s" % (p["dressing_class"], w)] += 1
                need = 1 if p["dressing_class"] == CLASS_A else 0
                if Fraction(w) != need:
                    gapped_all += 1
                    if surviving:
                        gapped_surv += 1
        closure[label] = {"census": dict(sorted(cen.items())),
                          "gapped_slots_total": gapped_all,
                          "gapped_slots_in_SURVIVING_couplings": gapped_surv}
    checks["I-21p_four_rule_closure_census"] = {
        "statement": ("the per-plane weight identity w_a = -1 - sum_I n_I^(a) "
                      "run on ALL FOUR candidate weight columns over all 1080 "
                      "(term, plane) slots, with 'gapped' meaning: class A does "
                      "not require weight 1, or class B / class C does not "
                      "require weight 0. EXACTLY ONE rule leaves zero gapped "
                      "slots in a surviving coupling, and it is the ADOPTED "
                      "rule W4. This is the check that SELECTS the rule, and it "
                      "is the coupling-side counterpart of [ref]'s "
                      "equation-level Ibanez-Lust reading -- NOT a substitute "
                      "for it. [ref] A-5.1."),
        "by_rule": closure,
        "expected_gapped_in_surviving": {"adopted (W4)": 0,
                                         "W1(beta) SUPERSEDED": 495,
                                         "W1(alpha) excluded": 963,
                                         "W2 legacy fold": 1008},
        "pass": ({k: v["gapped_slots_in_SURVIVING_couplings"]
                  for k, v in closure.items()}
                 == {"adopted (W4)": 0, "W1(beta) SUPERSEDED": 495,
                     "W1(alpha) excluded": 963, "W2 legacy fold": 1008})}

    # ---- I-22: the ADOPTED-RULE TAG  ([ref] MF-5) --------------------------
    n_movers = sum(1 for m in meta.values()
                   if tuple(m["n_adopted"]) != tuple(m["n_beta"]))
    n_sum_movers = sum(1 for m in meta.values()
                       if sum(m["n_adopted"]) != sum(m["n_beta"]))
    checks["I-22_adopted_rule_tag"] = {
        "statement": ("MF-5. The weight table is a Stage-4 INPUT and it MOVED. "
                      "This build binds every weight column BY ITS HEADER TAG, "
                      "asserts that the adopted column is the one named by "
                      "ADOPTED_WEIGHT_RULE, and re-derives the 180-row mover "
                      "set against the SUPERSEDED W1(beta) column carried in "
                      "the same table. A twin that cannot disagree about its "
                      "input is not a twin: BOTH Stage-4 loaders must take the "
                      "adopted rule as an EXPLICIT switch, locate the column by "
                      "header, and assert this tag (cross-check C-10)."),
        "adopted_rule": ADOPTED_WEIGHT_RULE,
        "marker": ADOPTED_WEIGHT_RULE_MARKER,
        "weight_column_provenance": weight_provenance,
        "n_rows_with_any_per_plane_entry_moved_vs_W1beta": n_movers,
        "n_rows_with_Sum_a_n_moved_vs_W1beta": n_sum_movers,
        "expected_movers": 180,
        "mover_set_identity": ("the per-plane mover set EQUALS the Sum_a n "
                               "mover set -- [ref] M3 (the prescribed '243' "
                               "was wrong and is corrected to 180)"),
        "pass": (n_movers == 180 and n_sum_movers == 180
                 and weight_provenance["adopted_rule"] == ADOPTED_WEIGHT_RULE)}

    # ---- I-23: the c_a^{(j)} ROW-ORDER probe  ([ref] MF-1, BLOCKING) -------
    # The probe must DISCRIMINATE: under any permutation of the 12 rows every
    # entry of Re f_a must move, and by an amount vastly above the 1e-10
    # acceptance criterion.  Checked here on the row sums alone, which is the
    # rule-independent part (the sealed Re f_a values live in the contract).
    probe_sums = [sum(C_PROBE[a]) for a in range(12)]
    B_ORDER_PERM = [8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7]   # the twins' clash
    permuted = [probe_sums[p] for p in B_ORDER_PERM]
    checks["I-23_c_a_row_order_probe_discriminates"] = {
        "statement": ("MF-1. The 12-row ordering of the threshold array "
                      "c_a^{(j)} was NOT pinned and the two Stage-4 twins chose "
                      "OPPOSITE orders -- invisible at the fixture c_a = 0, "
                      "worth 1.7e-1 in Re f_a the moment U4/U21 thresholds are "
                      "switched on. Contract v2 pins the order and supplies a "
                      "TEST-ONLY asymmetric probe so the pin is TESTABLE while "
                      "the physics fixture stays at c_a = 0. This check asserts "
                      "the probe actually discriminates: every row sum distinct, "
                      "and all 12 entries move under the twins' own clash."),
        "binding_row_order": THRESHOLD_FACTOR_ORDER,
        "C_PROBE": C_PROBE,
        "row_sums": probe_sums,
        "all_row_sums_distinct": len(set(probe_sums)) == 12,
        "n_entries_moved_under_the_twins_clash": sum(
            1 for x, y in zip(probe_sums, permuted) if x != y),
        "pass": (len(set(probe_sums)) == 12
                 and all(x != y for x, y in zip(probe_sums, permuted))
                 and len(THRESHOLD_FACTOR_ORDER) == 12)}

    checks["I-11_global_orientation_invariance"] = {
        "statement": ("a global flip P_a -> -P_a of the canonical labels changes "
                      "no coset label -- SP-1 amendment N6 forbids attaching "
                      "meaning to a numeric P_a"),
        "violations": sorted(set(flipped_bad)), "pass": not flipped_bad}

    # ---- I-12: the four eps_abc-vanishing terms are present and are U^3 -----
    found = [r["term_id"] for r in rows
             if r["amplitude_status"].startswith("VANISHES")]
    sigs = {r["sector_signature"] for r in rows
            if r["amplitude_status"].startswith("VANISHES")}
    checks["I-12_eps_abc_vanishing"] = {
        "statement": ("the four eps_abc-vanishing trilinears are located and all "
                      "sit in the U^3 signature"),
        "found": found, "n_found": len(found), "signatures": sorted(sigs),
        "pass": len(found) == 4 and sigs == {"U|U|U"}}

    # ---- hidden-sector census and the ADS mass operators --------------------
    slots = {k: 0 for k in
             ("su4_fund", "su4_antifund", "su4_sextet",
              "su3h_trip", "su3h_antitrip")}
    for m in meta.values():
        for k, v in hidden_slots(m["rep"]).items():
            slots[k] += v
    checks["I-13_hidden_slot_census"] = {
        "statement": ("cross-factor-weighted hidden slot counts reproduce the "
                      "frozen Stage-1 content 13 x 4, 13 x 4bar, 3 x 6 (SU(4)) "
                      "and 13 x 3, 13 x 3bar (SU(3)_h)"),
        "value": slots,
        "expected": {"su4_fund": 13, "su4_antifund": 13, "su4_sextet": 3,
                     "su3h_trip": 13, "su3h_antitrip": 13},
        "pass": (slots["su4_fund"] == 13 and slots["su4_antifund"] == 13
                 and slots["su4_sextet"] == 3 and slots["su3h_trip"] == 13
                 and slots["su3h_antitrip"] == 13)}

    massops = {"su4": [], "su3h": [], "sextet": []}
    for row in rows:
        lm = [meta[f] for f in row["legs"]]
        hid = [m for m in lm if is_hidden_charged(m["rep"])]
        neu = [m for m in lm if is_full_singlet(m["rep"])]
        if len(hid) == 2 and len(neu) == 1:
            a, b = hid[0]["rep"], hid[1]["rep"]
            kind = None
            if {a[0], b[0]} == {4, -4}:
                kind = "su4"
            elif abs(a[0]) == 6 and abs(b[0]) == 6:
                kind = "sextet"
            elif {a[1], b[1]} == {3, -3} and a[0] == 1 and b[0] == 1:
                kind = "su3h"
            if kind:
                entry = {
                    "term_id": row["term_id"],
                    "legs": row["legs"],
                    "bilinear": [hid[0]["field"], hid[1]["field"]],
                    "bilinear_reps": [hid[0]["rep_str"], hid[1]["rep_str"]],
                    "singlet_leg": neu[0]["field"],
                    "singlet_sector": neu[0]["sector"],
                    "Y_dressing": row["Y_dressing"]["form"],
                    "N_slot": row["Y_dressing"]["N_slot"],
                    "theta_product": row["Y_dressing"]["theta_product"],
                    "leading_eps_power": row["Y_dressing"]["leading_eps_power"],
                    "vanishes_eps_abc": row["amplitude_status"].startswith("VANISHES"),
                }
                massops[kind].append(entry)
                row["hidden_mass_operator"] = kind

    n_mo = {k: len(v) for k, v in massops.items()}
    checks["I-14_hidden_mass_operator_census"] = {
        "statement": ("the trilinears with exactly two hidden-charged legs and "
                      "one fully gauge-neutral leg reproduce the frozen 40 = "
                      "37 (SU(4)) + 3 (SU(3)_h) + 0 (sextet Majorana)"),
        "value": {**n_mo, "total": sum(n_mo.values())},
        "expected": EXPECTED_MASSOPS,
        "pass": (n_mo["su4"] == 37 and n_mo["su3h"] == 3
                 and n_mo["sextet"] == 0)}

    n_s3 = sum(1 for r in rows
               if all(is_nonabelian_singlet(meta[f]["rep"]) for f in r["legs"]))
    checks["I-15_singlet_cubed_superset"] = {
        "statement": ("the trilinears all of whose legs are non-abelian singlets "
                      "number 81 = 45 (hypercharge-neutral singlet^3) + 36 "
                      "(anti_e_c e_c singlet); the 45/36 split needs the "
                      "hypercharge embedding and is DATA-GAP S1, so only the 81 "
                      "is checked here"),
        "value": n_s3, "expected": 81, "pass": n_s3 == 81}

    # ---- ADS assembly block --------------------------------------------------
    su4_vanishing = [e for e in massops["su4"] if e["vanishes_eps_abc"]]
    ads = {
        "factor": "SU(4)_hid",
        "status": "CONDITIONALLY_ADMITTED",
        "n_terms_in_W": 1,
        "why_one_term": (
            "[ref] Bottom line: SU(3)_hid has NO condensate "
            "at any order (N_f >= 4 > 3 = N, to all orders, by the Lemma that "
            "F_1 = (4,3bar) has no (4bar,3) partner), so there is no W term for "
            "that factor at all; N1/N2 is UNDEFINED for MSSM61. A two-exponential "
            "racetrack must NOT be implemented."),
        "form_convention_M": (
            "W_ADS = (C2 - N_f) * ( Lambda_L^{3 C2 - N_f} / det Mcal )^{1/(C2 - N_f)}"
            ";  C2 = 4, N_f = 3, so (C2 - N_f) = 1 and "
            "W_ADS = Lambda_L^9 / det Mcal"),
        "exponent": {
            "denominator_symbol": "C2(G) - N_f",
            "denominator_value": 1,
            "NOT": "C2(G) = 4 -- that is the N_f = 0 pure-SYM special case",
            "lambda_S": "4 * pi * k_4   (k_4 = 1)",
            "exp_form": ("exp(-8 pi^2 f_4 / (C2 - N_f)) = exp(2 pi i * 4 pi k_4 * S)"
                         " * prod_j eta(T_j)^{-2 c_4^{(j)}}"),
            "f_4": "f_4 = -i k_4 S + (1/8pi^2) sum_j c_4^{(j)} ln eta^2(T_j)",
            "c_4_status": "OPEN -- U4 (threshold coefficients, never a number)",
        },
        "Lambda_L_matching": {
            "b_L": 9,
            "identity": "b_L = b_0 + sum(T_R decoupled) = -4 + 10 + 3 = 9",
            "Lambda_L^9": ("M_s^{-4} * exp(-8 pi^2 f_4) * det M_h(T,<s>) * "
                           "prod_{i=1}^{3} mu_i(T,<s>)"),
            "source": "[ref]",
        },
        "det_M_h": {
            "matrix": "13 x 13 over the SU(4) fundamental / antifundamental slots",
            "entries": "M_h[i][j] = sum over the SU(4) mass operators of "
                       "N_IJK * Theta-product(T) * <s>",
            "feeding_operators": massops["su4"],
            "n_feeding_operators": len(massops["su4"]),
            "n_feeding_operators_vanishing_eps_abc": len(su4_vanishing),
            "vanishing_operators": [e["term_id"] for e in su4_vanishing],
            "structural_rank_bound": 9,
            "rank_bound_source": ("[ref] 2026-08-03 (ii): "
                                  "rank M_{SU(4)} <= 9, superseding the [ref] "
                                  "bound <= 10; F_1 (3 slots) unliftable to all "
                                  "orders, F_5 (1 slot) unliftable at "
                                  "renormalizable order"),
            "consequence_flagged": (
                "N_f = 13 - rank M. The ADS window needs rank = 10 -> N_f = 3. "
                "At rank <= 9, N_f >= 4 = N and SU(4) LEAVES the ADS window "
                "(quantum-deformed constraint at N_f = 4, s-confining at 5). "
                "[ref] explicitly declines to draw the "
                "consequence; SP-3 therefore carries the ADS term behind an "
                "EXISTENCE SWITCH and registers U26."),
        },
        "det_N_sextet": {
            "matrix": "symmetric 3 x 3 over the sextet slots",
            "value": "det N = 0 at renormalizable order",
            "reason": ("zero s.6.6 operators among the 360 -- "
                       "[ref]"),
            "n_feeding_operators": len(massops["sextet"]),
            "status": "condition C1 -- BINDING, NOT DISCHARGED",
            "note_on_C9": (
                "det N = 0 is also the SECOND reason the [ref] "
                "SP-3 display cannot be read as the instruction: the displayed "
                "mfrak_a = det M * det N / M_s^{sum T_R} contains det N, so the "
                "displayed form evaluates to W = 0 identically for MSSM61. "
                "Sec.6.1 implements the [ref] Lambda_L^9 "
                "form, which has no det N factor because the sextets are "
                "DECOUPLED (their +3 sits in b_L) -- that is condition C1. "
                "[ref]"),
        },
        "conditions_carried": {
            "C1": "the three sextets must acquire mass; no renormalizable "
                  "operator exists (det N = 0). BINDING.",
            "C2": "the singlet VEVs realizing the rank must be D- and F-flat "
                  "[ref] P3-P5).",
            "C3": "scale ordering Lambda_L < <s> <~ M_s, and the light meson "
                  "sector inside the EFT field range.",
            "C4": "the VEV configuration must realize the GENERIC rank; the "
                  "realized rank may be lower, which changes the regime.",
            "C5": "SU(3)_hid must be a spectator at the SU(4) scale; not "
                  "determined (b_L(SU(3)_h) in [-4, 5]).",
            "source": "[ref] C1-C5 (D6 addendum)",
        },
        "SU3_hid": {
            "status": "NO TERM -- structurally excluded to all orders",
            "reason": "N_f >= 4 > 3 = N; [ref]",
            "must_not_implement": "any second exponential / racetrack leg",
            "if_U25_resolves_by_vanishing": (
                "rank M_{SU(3)_hid} drops 1 -> 0 at renormalizable order (all "
                "three of its mass operators W3_014/W3_020/W3_026 lie inside "
                "the U25 set of 45). det M_{SU(3)_h} is 0 either way (rank 1 "
                "<< 13), so det M does NOT move; N_f(SU(3)_hid) moves from "
                "<= 12 to <= 13, still >= 4, so [ref]'s "
                "Bottom line is UNTOUCHED. Non-blocking reach for the owner of "
                "[ref]: the Lemma's stated interval "
                "N_f in [4, 12] becomes [4, 13] ([ref])."),
        },
        "default_W_at_the_frozen_rank_ceiling": {
            "statement": (
                "At the frozen ceiling rank M_{SU(4)} <= 9 the hidden sector "
                "supplies NO superpotential term to V_F at all, so the default "
                "W is W_Y ALONE -- a homogeneous cubic in the 258 Phi_I with NO "
                "moduli-only piece."),
            "why_it_is_more_than_a_conservative_default": (
                "the frozen inventory is COMPLETE over N_f [ref] "
                "Sec.3.7.5). N_f = 4 = N is the quantum-deformed CONSTRAINT -- "
                "'no W term. A constraint, not a superpotential' (Sec.3.7.3). "
                "N_f = 5 = N+1 is s-confinement: a W term of the CONFINED "
                "theory, not a moduli term, and W_{s-conf} = 0 on the entire "
                "classical F-flat locus (Sec.3.7.2 + residue R2). SU(3)_hid has "
                "no term at any order (the Lemma). So every branch at the "
                "ceiling gives the same answer."),
            "two_consequences_for_stage_4_5": [
                "W == 0, D_I W == 0 and V_F == 0 on the ENTIRE Phi = 0 locus "
                "(confirmed numerically at test point P1) -- the whole of V_F "
                "lives in the matter directions, and there is no moduli-sector "
                "stationary-point problem to pose at Phi = 0",
                "<W> = 0 (cross-check C-4) is not an accident of the fixture "
                "but the generic structure of the default W",
            ],
            "scope": ("CONDITIONAL on the frozen rank ceiling, and it is NOT a "
                      "choice among [ref] C1-C5. [ref] "
                      "amendment A11."),
        },
        "composite_Kahler_gap": (
            "ADS introduces the composite mesons Mcal as light degrees of "
            "freedom that the Stage-3 Kahler sector does not contain "
            "[ref] E-D6). V_F cannot be evaluated on the meson "
            "directions; this is carried as U27."),
    }

    # ---- U23 wiring ----------------------------------------------------------
    u23 = {
        "term": "W_exc = A_A * exp(2 pi i lambda_A xi_A)",
        "regime_G": {
            "expressible": True,
            "admitted": False,
            "blocker": "NEW-2 (the duality action on xi_A) -- "
                       "[ref]",
            "coordinates": "xi_A, A = 1..81 (regime-G patch: S, T_1..3, xi_1..81)",
        },
        "regime_O": {
            "expressible": False,
            "absence_marker": "W_EXC_ABSENT_IN_REGIME_O",
            "statement": ("The regime-O patch is {S, T_1, T_2, T_3} u {Phi_I}_{258} "
                          "= 262 chiral coordinates and contains NO xi. SP-1 "
                          "Sec.6.1 gives only Im xi_A as a REAL quadratic form in "
                          "the Phi_I. No holomorphic xi_A(Phi) exists or is "
                          "claimed. A holomorphic W cannot be a function of a real "
                          "quantity, so there is no W_exc to write in the patch "
                          "Stage 4 uses."),
            "potentially_leading": True,
            "why": "|exp(2 pi i lambda xi)| -> 1 as Im xi -> 0, so the term does "
                   "not switch off at the orbifold point",
            "forbidden_repairs": [
                "writing any map xi_A(Phi), holomorphic or otherwise",
                "promoting Im xi_A = c_A Z_A |phi_A|^2 (1+...) to a chiral "
                "coordinate (it is real, regime-O-only, and carries U5(ii))",
                "silently omitting the term with no marker -- that is a claim "
                "that W is complete",
            ],
            "where_the_physics_must_reappear": (
                "as higher-order holomorphic terms in the twisted-singlet "
                "superpotential; that identification is made nowhere"),
        },
        "register": "U23 [ref], post-Gate-SP addendum 2026-08-03)",
        "binding_on_stage4": ("both implementations must carry the marker as a "
                              "named machine-readable field and must assert its "
                              "presence in their own test suite"),
    }

    # ---- the assembly contract ----------------------------------------------
    # The reference values below were produced by an independent throwaway
    # evaluator that implements this contract under TEST FIXTURE F-A.  That
    # evaluator is deliberately NOT in the repository (charter Sec.2: the two
    # Stage-4 implementations must be written from the documents alone).  The
    # numbers are transcribed constants here, not recomputed by this script.
    # ---- D3 and D12, EXECUTED at the three quoted configurations ------------
    # [ref] (BLOCKING).  D12 says the U12 arrangement "must be
    # reported for any quoted configuration"; the delivered document quoted three
    # and reported it for none.  D3 was likewise unreported.  Both are computed
    # here from the fixture rule and the frozen sp2 Sec.5.3 numbers, not quoted.
    #
    # Frozen inputs [ref], FROZEN):
    #   kappa_FI ~ M_P^2 :  kappa_FI = 0.127     best D-flat max_I |Phi_I|^2 = 1.30e-2
    #   kappa_FI ~ M_s^2 :  kappa_FI = 3.7e-5    best D-flat max_I |Phi_I|^2 = 3.75e-6
    U12_ARRANGEMENTS = {
        "kappa_FI ~ M_P^2": {"kappa_FI": 0.127,
                             "best_D_flat_max_abs_Phi_sq": 1.30e-2},
        "kappa_FI ~ M_s^2": {"kappa_FI": 3.7e-5,
                             "best_D_flat_max_abs_Phi_sq": 3.75e-6,
                             "MF_2_defined_value_of_the_literal": {
                                 "(M_s/M_P)^2": 2.89e-4,
                                 "M_s/M_P": 1.7e-2,
                                 "why": ("[ref] MF-2: this literal is "
                                         "hard-coded in implementation A's "
                                         "source (vd.MS_OVER_MP) and is a free "
                                         "caller parameter in B "
                                         "(Params.kappa_scale). Numerically "
                                         "identical today, but a literal that "
                                         "lives in one implementation's source "
                                         "and the other's caller can drift. It "
                                         "is stated here as the DEFINED value "
                                         "of the U12 M_s arrangement and must "
                                         "be carried as a PARAMETER on both "
                                         "sides."),
                                 "ADDENDUM_STILL_OWED": (
                                     "[ref] prescribes this as a dated "
                                     "addendum to [ref] "
                                     "Sec.5.3. That document is FROZEN and is "
                                     "NOT edited by this re-issue -- the value "
                                     "is carried here so the re-run is not "
                                     "blocked, and the sp2 addendum remains "
                                     "OWED."),
                             }},
    }
    N_NONABELIAN_FACTORS, N_ABELIAN_FACTORS = 4, 8

    def fixture_max_abs_Phi_sq(scale):
        """max_I |Phi_I|^2 under the fixture rule r = scale*(1 + (j mod 7)/10)."""
        return max((scale * (1 + (j % 7) / 10.0)) ** 2 for j in range(258))

    # --- MF-1 : the sealed c_a^{(j)} row-order probe (contract v2) -----------
    # Lambda_j = Re ln eta^2(T_j) = 2 ln|eta(T_j)|, with the SAME q = e^{2 pi i T}
    # the Theta functions already use, eta(T) = q^{1/24} prod_{n>=1}(1 - q^n).
    # Re f_a^{probe} = k_a Im S + (1/8 pi^2) sum_j C_PROBE[a][j] Lambda_j,
    # k_a = 1 (fixture).  Values sealed by the re-issue's independent throwaway
    # evaluator; [ref] re-issue section.
    C9_SEALED = {
        "P1_isotropic_origin": {
            "Lambda_j": [-1.0499332980266256] * 3,
            "Re_f_a_probe": [
                1.909651636623829, 1.789973591559573, 1.6702955464953166,
                1.5506175014310604, 1.4309394563668043, 1.311261411302548,
                1.1915833662382918, 1.0719053211740355, 0.9522272761097794,
                0.8325492310455231, 0.7128711859812669, 0.5931931409170106]},
        "P2_isotropic_matter": {
            "Lambda_j": [-1.0499332980266256] * 3,
            "Re_f_a_probe": [
                1.909651636623829, 1.789973591559573, 1.6702955464953166,
                1.5506175014310604, 1.4309394563668043, 1.311261411302548,
                1.1915833662382918, 1.0719053211740355, 0.9522272761097794,
                0.8325492310455231, 0.7128711859812669, 0.5931931409170106]},
        "P3_anisotropic_axions": {
            "Lambda_j": [-1.0499320088720343, -0.8767985143700571,
                         -0.7032192449780716],
            "Re_f_a_probe": [
                1.9272107625937156, 1.827284653805231, 1.7273585450167463,
                1.627432436228262, 1.5275063274397773, 1.4275802186512927,
                1.327654109862808, 1.2277280010743237, 1.127801892285839,
                1.0278757834973544, 0.9279496747088698, 0.8280235659203854]},
    }

    def domain_gate_report(name, im_S, scale, k_a=1.0):
        m2 = fixture_max_abs_Phi_sq(scale)
        re_f = k_a * im_S                       # c_a^{(j)} = 0 in fixture F-A
        seal = C9_SEALED[name]
        return {
            "test_point": name,
            "D3_Re_f_a": {
                "value_all_factors": re_f,
                "form": ("Re f_a = Re(-i k_a S) = k_a Im S; the threshold term "
                         "(1/8pi^2) sum_j c_a^{(j)} ln eta^2(T_j) contributes 0 "
                         "at c_a^{(j)} = 0 (fixture F-A, U4 never a number)"),
                "n_factors_tested": N_NONABELIAN_FACTORS + N_ABELIAN_FACTORS,
                "row_ordering": THRESHOLD_FACTOR_ORDER,
                "label_A_AMB_7": ("k_a = 1 (FIXTURE). The SP-2 production level "
                                  "vector gives Re f_m = (159.16, 23.87, 533.17, "
                                  "41587.19, 1448.31, 3342.25, 79.58, 119.37) on "
                                  "the eight U(1)s. [ref]"),
                "pass": re_f > 0,
                "scope": "TREE LEVEL. One-loop thresholds are U4 and U21.",
            },
            "C9_c_a_row_order_probe": {
                "why_this_row_exists": (
                    "[ref] MF-1, BLOCKING FOR STAGE 5. At the fixture "
                    "c_a^{(j)} = 0 the 12-row ordering of the threshold array "
                    "is INVISIBLE -- it survived both blind builds, both "
                    "self-check suites, the three sealed points AND the "
                    "203-point battery, and the two twins in fact chose "
                    "OPPOSITE orders. This probe makes the pin TESTABLE "
                    "WITHOUT moving the physics fixture off c_a = 0."),
                "C_PROBE": C_PROBE,
                "C_PROBE_is_TEST_ONLY": (
                    "NOT a value of U4 and NOT physics. An integer pattern "
                    "chosen so that sum_j C_PROBE[a][j] = 9a + 6 is distinct "
                    "for every row, hence every Re f_a is distinct, hence ANY "
                    "permutation of the rows moves ALL TWELVE entries."),
                "k_a_for_the_probe": 1.0,
                "Lambda_j_definition": (
                    "Lambda_j = Re ln eta^2(T_j) = 2 ln|eta(T_j)|, with "
                    "eta(T) = q^{1/24} prod_{n>=1} (1 - q^n) and "
                    "q = exp(2 pi i T) -- the SAME q the Theta functions use. "
                    "NEW PIN introduced by the re-issue: the frozen contract "
                    "never needed an eta convention because c_a was 0 "
                    "everywhere. Reported separately from Re f_a so that an "
                    "eta-convention disagreement is diagnosed as such and not "
                    "misread as an ordering failure."),
                "Lambda_j": seal["Lambda_j"],
                "Re_f_a_probe": seal["Re_f_a_probe"],
                "acceptance": (
                    "gated at 1e-10 relative, entry by entry, in the binding "
                    "row order. Under the twins' own clash "
                    "([SU(4),SU(3)h,SU(3)c,SU(2)L, U(1)_1..8]) all twelve "
                    "entries move, the smallest by 4.0e-1 absolute -- nine "
                    "orders above the criterion."),
                "D3_still_satisfied_under_the_probe": all(
                    x > 0 for x in seal["Re_f_a_probe"]),
            },
            "D12_U12_arrangement": {
                "max_abs_Phi_sq_at_this_configuration": m2,
                "arrangements": {
                    k: {**v,
                        "configuration_inside_the_truncation": m2 < 1.0,
                        "ratio_to_the_best_D_flat_point": (
                            None if v["best_D_flat_max_abs_Phi_sq"] == 0
                            else m2 / v["best_D_flat_max_abs_Phi_sq"])}
                    for k, v in U12_ARRANGEMENTS.items()},
                "verdict": (
                    "FAVOURABLE UNDER BOTH ARRANGEMENTS: max |Phi_I|^2 = %.6g "
                    "is far inside the |Phi|^2 << 1 truncation that Z_I is "
                    "built from, so the quoted V_F is not sensitive to which "
                    "U12 arrangement holds." % m2),
                "the_caveat_that_must_travel_with_it": (
                    "this configuration is NOT on the D-flat locus (see "
                    "not_D_flat below), so the sp2 Sec.5.3 numbers are quoted "
                    "here as the SCALE a D-flat configuration would need, not "
                    "as a property of this point. If a Stage-5 configuration "
                    "IS required to be D-flat, the M_P^2 arrangement puts the "
                    "best available point at |Phi|^2 = 1.30e-2 -- ~50x larger "
                    "than P2 -- where the neglected O(|Phi|^4) enters at the "
                    "PERCENT level and the truncation is only marginally "
                    "self-consistent."),
            },
            "not_D_flat": (
                "the fixture gives non-zero VEVs to HIDDEN-CHARGED fields, so "
                "this point is NOT on the gauge-preserving patch and is NOT "
                "D-flat. Irrelevant for a V_F-only cross-check at s_ADS = 0 "
                "(and covered by the Sec.10.1 WARNING), but no implementer may "
                "read P2/P3 as physical. [ref]"),
        }

    domain_gate_reports = [
        domain_gate_report("P1_isotropic_origin", 1.989437, 0.0),
        domain_gate_report("P2_isotropic_matter", 1.989437, 0.01),
        domain_gate_report("P3_anisotropic_axions", 1.989437, 0.005),
    ]

    contract = {
        "patch": {
            "regime": "O (orbifold point)",
            "chiral_coordinates": ["S", "T_1", "T_2", "T_3"] + [
                "Phi_%d == F_%d" % (i, i) for i in (1, 2, 258)],
            "n_coordinates": 262,
            "ordering_binding": ("index 0 = S, 1..3 = T_1,T_2,T_3, 4..261 = "
                                 "F_1..F_258 in ascending numeric order. Both "
                                 "implementations MUST use this ordering so the "
                                 "262 x 262 metric can be compared entry by "
                                 "entry."),
            "no_xi": ("SP-1 Sec.7.1: a patch containing both {Phi_I} and {xi_A} "
                      "double-counts 60 directions and invents 21. FORBIDDEN."),
        },
        "K": {
            "form": ("K = -ln Y - sum_a ln y_a + sum_I Z_I |Phi_I|^2 + O(|Phi|^4)"),
            "Y": "Y = y_S + (1/8pi^2) sum_a delta_GS^a ln y_a",
            "y": "y_S = -i(S - Sbar) = 2 Im S;  y_a = -i(T_a - Tbar_a) = 2 Im T_a",
            "Z_I": "Z_I = prod_a (y_a)^{n_I^{(a)}}, branch (beta), n_I^{(a)} <= 0",
            "no_K_tw": ("K_tw is NOT a separate block in regime O. The twisted "
                        "blow-up directions ARE among the Phi_I (SP-1 Sec.4); "
                        "adding a K_tw over 81 xi would double-count. This also "
                        "disposes of correction [C4]."),
            "off_diagonal_matter": ("Z_{I Jbar} = delta_{I Jbar} Z_I EXACTLY at "
                                    "the orbifold point -- [ref] "
                                    "Sec.5.2, derived from gauge invariance + the "
                                    "space-group rule, checked field by field. "
                                    "The matter block of K_{I Jbar} is diagonal."),
            "blocks_that_exist": {
                "K_{S Sbar}": "1 / Y^2",
                "K_{S Tbar_b}": "delta_GS^b / (8 pi^2 y_b Y^2)",
                "K_{T_a Tbar_b}": (
                    "delta_ab / y_a^2 "
                    "+ delta_ab delta_GS^a / (8 pi^2 Y y_a^2) "
                    "+ delta_GS^a delta_GS^b / (64 pi^4 Y^2 y_a y_b) "
                    "+ sum_I |Phi_I|^2 Z_I [ n_I^{(a)} n_I^{(b)} / (y_a y_b) "
                    "- delta_ab n_I^{(a)} / y_a^2 ]"),
                "K_{T_a Phibar_I}": "Z_I n_I^{(a)} (-i / y_a) Phi_I   (NONZERO)",
                "K_{S Phibar_I}": "0",
                "K_{Phi_I Phibar_J}": "delta_IJ Z_I",
            },
            "blocks_that_are_zero": ["K_{S Phibar_I}",
                                     "K_{Phi_I Phibar_J} for I != J"],
            "gradient": {
                "K_S": "i / Y",
                "K_{T_a}": ("i / y_a + i delta_GS^a / (8 pi^2 Y y_a) "
                            "- i sum_I Z_I n_I^{(a)} |Phi_I|^2 / y_a"),
                "K_{Phi_I}": "Z_I Phibar_I",
            },
            "inversion_rule_binding": (
                "K^{I Jbar} is the EXACT numerical inverse of the full 262 x 262 "
                "Hermitian matrix K_{I Jbar} above. Do NOT expand in |Phi|^2 and "
                "do NOT block-diagonalise: the moduli-matter block K_{T_a Phibar_I} "
                "is O(Phi) and its effect on K^{I Jbar} is O(|Phi|^2), which is "
                "the same order as terms the two implementations must agree on."),
            "inversion_rule_is_a_REPRODUCIBILITY_CONVENTION_A14": (
                "Stated outright, because Sec.10.2 of the delivered document "
                "said the opposite. The retained O(|Phi|^2) effect of "
                "K_{T_a Phibar_I} on K^{I Jbar} is the SAME ORDER as the effect "
                "of the DISCARDED O(|Phi|^4) term in K (which shifts "
                "K_{Phi_I Phibar_J} at relative O(lambda |Phi|^2)). Keeping one "
                "EXACTLY while dropping the other is a REPRODUCIBILITY "
                "CONVENTION -- it pins what the two implementations must agree "
                "on -- and carries NO claim to physical accuracy at that order. "
                "Measured support: truncation_error_A6 below."),
            "truncation_error_A6": {
                "CORRECTS": ("the delivered Sec.10.2 sentence 'the neglected "
                             "O(|phi|^4) enters below 1e-7 relative', which is "
                             "WRONG BY TWO ORDERS OF MAGNITUDE"),
                "measured": {"P2": 4.6e-5, "P3": 1.7e-5},
                "how": ("the gate's independent evaluator added a quartic "
                        "lambda * sum_I Z_I^2 |Phi_I|^4 to K, with its induced "
                        "shifts in K_I and K_{Phi_I Phibar_J}, at lambda = 1 -- "
                        "lambda being U5(i), which sp2 Sec.2.9 records as having "
                        "NO PRIOR. P2: V_F 7.8496301926e-07 -> 7.8492702863e-07, "
                        "relative 4.59e-05. P3: 5.8470711904e-08 -> "
                        "5.8469709346e-08, relative 1.72e-05. Transcribed from "
                        "[ref]"),
                "honest_statement": "O(lambda * max|Phi|^2) ~ 5e-5 at P2",
                "what_it_does_and_does_not_bound": (
                    "It does NOT weaken the 1e-10 implementation-agreement "
                    "criterion -- both implementations drop the SAME term, so "
                    "the criterion is a reproducibility test and is unaffected. "
                    "It DOES bound the PHYSICS content of any V_F number quoted "
                    "at a Phi != 0 configuration. The distinction matters "
                    "because sp2 Sec.5.3's kappa_FI ~ M_P^2 arrangement puts "
                    "the best D-flat point at |Phi|^2 ~ 1.3e-2, where the same "
                    "term enters at the PERCENT level."),
            },
        },
        "W": {
            "form": "W = W_Y + s_ADS * W_ADS + [W_exc: ABSENT IN REGIME O, U23]",
            "W_Y": ("W_Y = sum_{t in 356} N_t * Y_t(T) * Phi_{I(t)} Phi_{J(t)} "
                    "Phi_{K(t)}, one term per row of `terms` whose "
                    "amplitude_status is NONZERO..., with Y_t(T) the "
                    "theta_product of that row. The 4 rows with "
                    "amplitude_status VANISHES_IDENTICALLY_eps_abc are OMITTED "
                    "(equivalently N_t := 0); they are NOT dropped silently -- "
                    "they are in the table with their reason."),
            "no_symmetry_factor": ("no trilinear has a repeated leg (checked: 0 "
                                   "of 360) and no triple appears twice, so each "
                                   "row contributes exactly once with no 1/2! or "
                                   "1/3! factor."),
            "derivatives": {
                "dW_Y/dPhi_L": "sum over rows containing L of N_t Y_t(T) * "
                               "(product of the other two legs)",
                "dW_Y/dT_a": "sum_t N_t (dY_t/dT_a) Phi Phi Phi, with "
                             "dTheta_c/dT = sum_lambda 2 pi i Q(lambda) "
                             "exp(2 pi i Q(lambda) T)",
                "dW_Y/dS": "0",
            },
            "s_ADS": ("EXISTENCE SWITCH, default 0. See ADS_term. It may be set "
                      "to 1 only together with the meson field-space extension "
                      "and a declared value for det Mcal; neither is available "
                      "in the frozen stack (U26, U27)."),
        },
        "V_F": {
            "formula": ("V_F = e^K ( K^{I Jbar} D_I W conj(D_J W) - 3 |W|^2 ), "
                        "D_I W = partial_I W + (partial_I K) W"),
            "presumes": "dbar W = 0 [ref] F1); run gate 1 and gate 6",
            "units": "reduced Planck units, M_s = 1 unless U12 is closed",
            "assembled_V": "V = V_F + V_D, with V_D from [ref] "
                           "Sec.3.2 over the SAME 258 Phi_I and the same Z_I",
            "V_D_nonabelian_convention_NA1_MIRRORED_HERE": {
                "REGISTER": ("[ref] -- NA-1 REGISTERED AS A SCOPED "
                             "CONVENTION, NOT DERIVED. Mirrored into this "
                             "contract's V_D clause as [ref] directs; the "
                             "primary addendum belongs to "
                             "[ref] and is "
                             "STILL OWED (that document is FROZEN and is not "
                             "edited by this re-issue)."),
                "statement": (
                    "In the 262-coordinate regime-O patch, a Basis-C "
                    "multiplet's single complex amplitude is placed in its "
                    "representation's HIGHEST-WEIGHT component, with "
                    "H_k = diag(1,...,1,-k,0,...)/sqrt(2k(k+1)) in the "
                    "Tr(T^a T^b) = (1/2) delta^{ab} normalisation, the "
                    "antifundamental at -w, and the SU(4) 6 at the rank-2 "
                    "representative e_1 ^ e_2. This is a TRUNCATION "
                    "CONVENTION -- it defines WHICH SUBMANIFOLD of the full "
                    "matter field space the 262-patch is -- and it is NOT "
                    "derivable from the frozen stack."),
                "caveat_that_travels_with_every_V_D_number": [
                    "FORCED, not chosen, for any configuration with at most "
                    "one VEV-carrying multiplet per non-abelian factor in a "
                    "fundamental or antifundamental.",
                    "A CHOICE for the SU(4) 6 (rank-2 vs rank-4: D_A != 0 vs "
                    "D_A == 0 identically) and for any configuration with >= 2 "
                    "VEV-carrying multiplets of the same factor (relative "
                    "alignment, worth a factor ~2: measured 0.5051).",
                    "GAUGE-RESTORATION CAVEAT: on the gauge-preserving patch "
                    "(VEVs on non-abelian singlets only) D_A^alpha == 0 under "
                    "EVERY candidate convention, measured 0.000e+00 exactly. "
                    "NOTHING GAUGE-PRESERVING DEPENDS ON THE RULING.",
                ],
                "marker": "V_D_NONABELIAN_CONVENTION_NA1_SCOPED",
                "marker_rule": ("emitted by both implementations at any "
                                "configuration where max_A ||D_A|| > 0, and "
                                "asserted by the test suite alongside the two "
                                "existing markers"),
                "stage_5_consequence": (
                    "Stage 5's DEFAULT SEARCH DOMAIN is the gauge-preserving "
                    "patch, where NA-1 is void. A Stage-5 result at a "
                    "non-gauge-preserving configuration is admissible only if "
                    "it carries the marker AND is re-reported under the rank-4 "
                    "sextet representative as a sensitivity."),
                "unchanged_by_the_re_issue": (
                    "NA-1 rests on the rep content of the 262-patch and touches "
                    "no modular weight. W4 does not move it."),
            },
        },
        "domain_gates": {
            "inherited_from_SP2": ["D1 Y > 0", "D2 Im T_a > 0",
                                   "D3 Re f_a > 0 for all 12 factors",
                                   "D4 |Phi_I|^2 << 1 (regime-O truncation)",
                                   "D5 regime G forbidden; isotropic ray outside "
                                   "the Kahler cone",
                                   "D6 delta_GS^a, c_a^{(j)} are U4 parameters, "
                                   "never numbers"],
            "added_by_SP3": {
                "D7": ("K_{I Jbar} must be positive definite; report min "
                       "eigenvalue TO 12 SIGNIFICANT FIGURES AND NEVER COMPARE "
                       "IT BIT-EXACTLY ([ref] MF-4). Root cause: at the "
                       "isotropic point the 262 x 262 metric has exactly 3 "
                       "distinct eigenvalues and the minimum carries "
                       "multiplicity 246 -- the bimodal Z_I collapse "
                       "[ref] written into the metric -- and "
                       "LAPACK's last digits on a degenerate cluster are "
                       "path-dependent. Measured twin-to-twin spread "
                       "2.43e-14, four orders inside the 1e-10 criterion. "
                       "The GATE is min eig > 0; the VALUE is reported, not "
                       "asserted bitwise. NOTE FOR CONTRACT v2: under W4 the "
                       "collapse acquires a THIRD partition ({N=1} | "
                       "{U + N=2}), so the degeneracy structure at the "
                       "isotropic point CHANGES -- the multiplicity-246 "
                       "diagnosis is a v1 measurement and must be re-measured "
                       "on the re-run, not carried over."),
                "D8": "the seven-gate battery of [ref] must run "
                      "on every emitted exponential of W, with gate 2 run as a "
                      "DISCRETE-periodicity test at the term's own period "
                      "(period 1 for |Theta|, period 3 for arg Theta_c) per the "
                      "[ref] scoping amendment",
                "D9": "no coordinate outside ADMITTED_COORDS may appear in any "
                      "exponent: W_Y wraps only T_a, W_ADS wraps S and (through "
                      "eta and det M) T_a, nothing wraps xi in regime O",
                "D10": "theta lattice cutoff must be reported and the result "
                       "shown stable: enumerate (m,n) in [-R,R]^2 and require "
                       "|V_F(R=40) - V_F(R=30)| below the stated tolerance",
                "D11": "F7 -- Im T = 4.31 may never enter q, eta, Z_I or a "
                       "threshold",
                "D12": "the U12 arrangement (kappa_FI ~ M_P^2 vs ~ M_s^2) must be "
                       "reported for any quoted configuration (sp2 Sec.5.3)",
            },
            "machine_readable_markers": {
                ADOPTED_WEIGHT_RULE_MARKER: (
                    "CONTRACT v2 ([ref] MF-5): the adopted modular-weight rule "
                    "is W4 ([ref]). Both implementations must "
                    "emit this marker and assert the adopted-rule tag against "
                    "assembly_contract.adopted_weight_rule.tag -- cross-check "
                    "C-10."),
                "V_D_NONABELIAN_CONVENTION_NA1_SCOPED": (
                    "[ref]: emitted at any configuration where "
                    "max_A ||D_A|| > 0, i.e. off the gauge-preserving patch, "
                    "where the non-abelian D-term carries the SCOPED and "
                    "NOT-DERIVED convention NA-1. See W.V_D_nonabelian_"
                    "convention_NA1_MIRRORED_HERE."),
                "W_EXC_ABSENT_IN_REGIME_O": (
                    "U23: the exceptional-curve channel exists, is potentially "
                    "leading, and has NO regime-O expression (see U23_wiring)"),
                "KAHLER_CONE_WALLS_NOT_TESTABLE_IN_REGIME_O": (
                    "D5, second half. The Kahler-cone walls of "
                    "[ref] -- (W1) u_P > sqrt2 "
                    "u_L, (W2) 3u_P < r + 2u_L, (W3) 6u_P < 2r + 5u_L, and the "
                    "finding that the isotropic BLOW-UP ray u_L = u_P is "
                    "outside the cone at every point -- are statements in the "
                    "regime-G coordinates (u_L, u_P). THEY ARE NOT THE "
                    "ISOTROPIC Im T_a OF TEST POINTS P1/P2, WHICH IS A "
                    "DIFFERENT 'ISOTROPIC' AND IS UNAFFECTED. Once Phi != 0 the "
                    "blow-up directions carry VEVs and the cone condition WOULD "
                    "bite -- but [ref] gives only "
                    "Im xi_A = c_A Z_A |phi_A|^2 (1 +...) with c_A UNKNOWN "
                    "(U5(ii)), so the walls CANNOT BE TESTED in regime O. "
                    "'Cannot be run, here is why' IS a gate result (charter "
                    "Sec.1.6). [ref]"),
            },
            "gate_reports_at_the_quoted_configurations": domain_gate_reports,
        },
        "required_cross_checks": [
            "C-1 no-scale -- THE CONTRACT IS C-1a, AND IT IS THE ONLY ROW WHOSE "
            "TOLERANCE IS BINDING. C-1a: form the 4 x 4 sub-block of K_{I Jbar} "
            "on the coordinates {S, T_1, T_2, T_3}, INVERT THAT 4 x 4 MATRIX, "
            "and contract it with (K_S, K_{T_a}). At Phi = 0 and delta_GS = 0 "
            "this is 4 EXACTLY [ref](a)/(a2), which computes "
            "its 4 on the moduli sub-block). C-1T: the same construction on the "
            "3 x 3 T sub-block alone, which is 3 exactly at Phi = 0. C-1c "
            "(DIAGNOSTIC, reported but not binding): contract the FULL 262 x 262 "
            "inverse over ALL 262 coordinates with the full gradient. All three "
            "COINCIDE at Phi = 0 and SEPARATE at Phi != 0; see "
            "assembly_contract.C1_rule_A1 for the pinned rule, the two readings "
            "that are NOT the contract, and the reference values",
            "C-2 holomorphy: numerical Cauchy-Riemann on W at h = 1e-5 and 1e-3, "
            "reported with the tolerance (F22), plus the gate-6 source scan",
            "C-3 axion periodicity -- RESTATED AT PERIOD 3 by [ref] "
            "SUPERSEDED WORDING, QUOTED IN PLACE [ref]: 'C-3 "
            "axion periodicity of |W_Y| at period 1 in each Re T_a.' STRUCK: it "
            "asserts INVARIANCE where the object satisfies COVARIANCE, and "
            "false-fires on a CORRECT implementation at up to 5.1e-1 relative "
            "against a 1e-10 criterion (100% of 120 probes exceeded it). It now "
            "reads in three clauses -- C-3a (per emitted plane factor, period "
            "1): |Theta| is invariant under Re T_a -> Re T_a + 1 for every "
            "emitted exponential; C-3b (the assembled W_Y, period 3): W_Y "
            "itself, NOT merely |W_Y|, is invariant under Re T_a -> Re T_a + 3, "
            "on each axis independently and on all three simultaneously; C-3c "
            "(minimality and covariance -- this clause carries the content): "
            "W_Y is NOT invariant under +1 or +2, so 3 is THE period and not "
            "merely A period, and the covariance law Y_t(T + e_a) = "
            "omega^{p_t^{(a)}} Y_t(T) with omega = e^{2 pi i/3} holds row by "
            "row, p_t being the row's leading-eps power, with W_Y(T+1) = "
            "sum_p omega^p W_Y^{(p)}(T). C-3a and C-3b gated at 1e-10 relative; "
            "C-3c gated as a strict inequality. MECHANISM, recorded once so it "
            "is not re-derived a fourth time: Q(lambda) in Z + 1/3 on the A_2 "
            "coset gives Theta_c(T+1) = omega Theta_c(T), while Q(lambda) in Z "
            "on the lattice gives Theta_0(T+1) = Theta_0(T). NOTE FOR "
            "CONTRACT v2: W4 STRENGTHENS this -- with the 450 class-B Theta_0 "
            "factors now constants, the omega-carrying Theta_c slots are a "
            "LARGER fraction of what remains, so the literal period-1 failure "
            "gets bigger, not smaller ([ref])",
            "C-4 <W> = 0 reproduction: on any point where D_i W = 0 in ALL 258 "
            "matter directions and W is purely trilinear, W must vanish "
            "[ref], Euler + K_matter >= 0)",
            "C-5 the graded identity: with grades d present, "
            "sum_d d W_d + sigma W = 0 with sigma = sum_I Z_I |Phi_I|^2; the "
            "single-grade corollary is C-4 [ref]",
            "C-6 U23 marker present and asserted by the test suite",
            "C-7 the eps-map: |Theta_c(T)| / (3 |q|^{1/3}) must equal "
            "1 + 2.16e-4 at Im T = 1.3433046675602163 [ref] "
            "Sec.N1/N4, recomputed there by direct lattice enumeration)",
            "C-8 the 262 x 262 K_{I Jbar} matrices of the two implementations "
            "must agree entry by entry to the stated tolerance BEFORE V_F is "
            "compared -- a V_F agreement with a disagreeing metric is an "
            "accidental cancellation, not a cross-check",
            "C-9 THE c_a^{(j)} ROW ORDER (NEW, contract v2, [ref] MF-1, "
            "BLOCKING FOR STAGE 5). Two clauses. C-9a (structural, load time, "
            "no physics): each implementation exposes its 12-row threshold "
            "array together with an explicit label vector and ASSERTS that it "
            "equals threshold_row_ordering.binding_order, entry by entry, "
            "BEFORE any evaluation. C-9b (numerical, TEST-ONLY injection): with "
            "k_a = 1 and c_a^{(j)} := C_PROBE, the implementation reports "
            "Lambda_j and all twelve Re f_a and matches the sealed values at "
            "1e-10 relative. The physics fixture STAYS AT c_a^{(j)} = 0; the "
            "probe exists precisely so that the ordering is testable there. See "
            "assembly_contract.threshold_row_ordering and the per-point "
            "C9_c_a_row_order_probe rows",
            "C-10 THE ADOPTED-RULE TAG (NEW, contract v2, [ref] MF-5). Each "
            "implementation's weight loader (i) takes the adopted rule as an "
            "EXPLICIT constructor/CLI switch -- not a hard-coded column name, "
            "(ii) locates the column in "
            "[ref] BY ITS HEADER TAG, never by "
            "position, (iii) asserts that the tag equals "
            "adopted_weight_rule.tag in this file, and (iv) REFUSES TO RUN if "
            "the two disagree. It must also emit the marker "
            "WEIGHT_RULE_W4_ADOPTED. Rationale, quoted from [ref] MF-5: 'a "
            "twin that cannot disagree about its input is not a twin' -- if an "
            "implementation is re-pointed by editing its loader in place, the "
            "twin silently stops being two independent readings of the input",
        ],
        "C1_rule_A1": {
            "why_this_block_exists": (
                "[ref] (BLOCKING) -- the ONE place two blind "
                "implementers provably disagreed. The delivered table published "
                "a row labelled 'C-1 full {S,T}' whose values were computed "
                "under reading (c), the FULL 262-coordinate contraction, while "
                "its companion 'C-1 T-block' row was computed under reading "
                "(a), the sub-block contraction -- two rows of the same table "
                "under different rules -- and the frozen source the check cites "
                "[ref](a)/(a2)) computes its 4 under reading "
                "(a). An implementer following the citation landed on (a) and "
                "reported a 6.5e-4 FAILURE against a 1e-10 acceptance "
                "criterion WITH A PERFECTLY CORRECT IMPLEMENTATION. At Phi = 0 "
                "all three readings coincide at 4, which is why P1 did not "
                "expose it."),
            "THE_PINNED_RULE": (
                "C-1a IS THE CONTRACT. Take the 4 x 4 sub-block of the "
                "Hermitian metric K_{I Jbar} on {S, T_1, T_2, T_3}; invert THAT "
                "4 x 4 matrix; contract with the corresponding 4 components of "
                "K_I. This is the faithful reading of [ref](a) "
                "and it is the one with the no-scale meaning. C-1T is the same "
                "construction on the 3 x 3 T sub-block. C-1c is published "
                "alongside as a strictly more informative DIAGNOSTIC and is "
                "reported, not gated."),
            "readings_named_so_that_none_is_guessed": {
                "(a) C-1a  [THE CONTRACT]":
                    "invert the 4 x 4 {S,T} sub-block, then contract",
                "(b) NOT THE CONTRACT":
                    "invert the full 262 x 262, then take its {S,T} part and "
                    "contract. This reading is NAMED ONLY TO BE EXCLUDED. Its "
                    "values are P2 4.00585521095936, P3 4.00218096143096",
                "(c) C-1c  [DIAGNOSTIC]":
                    "contract the full 262 x 262 inverse over ALL 262 "
                    "coordinates",
            },
            "acceptance": (
                "C-1a and C-1T are gated at the table tolerance (1e-10 "
                "relative). C-1c is REPORTED at the same precision and a "
                "mismatch on it is a diagnostic signal, not a failure of the "
                "contract. An implementation that reproduces C-1a and C-1T and "
                "reports C-1c has satisfied C-1 in full."),
            "provenance_of_the_republished_values": (
                "the C-1a and C-1c reference values are the independent blind "
                "evaluator's, reproduced at [ref] "
                "from the Sec.9 text alone. They are transcribed here, not "
                "recomputed by this script."),
        },
        "threshold_row_ordering": {
            "REGISTER": "[ref] MF-1 -- BLOCKING FOR STAGE 5. Closed here.",
            "binding_order": THRESHOLD_FACTOR_ORDER,
            "statement": (
                "THE 12-ROW ORDERING OF THE THRESHOLD ARRAY c_a^{(j)} IS "
                "[U(1)_1... U(1)_8, SU(4)_hid, SU(3)_hid, SU(3)_c, SU(2)_L], "
                "rows 0..11, and the SAME ordering governs the level vector "
                "k_a, the gauge couplings g_a^2 = 1/Re f_a and the reported "
                "Re f_a vector. It is [ref]'s recommendation (implementation "
                "A's), it matches Re_f's own concat(k_u1, k_na), and it is the "
                "order the D3 row is already printed in. BOTH implementations "
                "MUST assert it AT LOAD TIME (cross-check C-9a)."),
            "why_it_was_not_caught": (
                "the disagreement is EXACTLY ZERO at the fixture c_a^{(j)} = 0, "
                "so it survived both blind builds, both self-check suites, the "
                "three sealed test points and the 203-point battery. [ref] "
                "found it by READING BOTH TREES, not by running them. Measured "
                "with a non-zero asymmetric c_a: max|Re f_a(A) - Re f_a(B)| = "
                "1.686e-1 -- 8.43e-2 on every U(1) and 1.69e-1 on every "
                "non-abelian factor."),
            "nothing_frozen_moves": (
                "every existing number in the frozen stack is at c_a^{(j)} = 0, "
                "where the ordering is void. This pin changes which statement "
                "the suite asserts, not any value of V_F, V_D or K."),
            "the_probe": {
                "C_PROBE": C_PROBE,
                "status": "TEST-ONLY. Not a value of U4; never physics.",
                "construction": "C_PROBE[a][j] = 3a + j + 1, a = 0..11, j = 0..2",
                "why_it_discriminates": (
                    "sum_j C_PROBE[a][j] = 9a + 6 is distinct for all 12 rows, "
                    "so every Re f_a is distinct and ANY permutation of the "
                    "rows moves ALL TWELVE entries. Under the twins' own clash "
                    "the smallest entry-wise move is 4.0e-1 absolute, nine "
                    "orders above the 1e-10 criterion."),
                "sealed_values_live_at": (
                    "domain_gates.gate_reports_at_the_quoted_configurations"
                    "[*].C9_c_a_row_order_probe"),
            },
            "eta_convention_pinned_here_because_the_probe_needs_it": (
                "eta(T) = q^{1/24} prod_{n>=1} (1 - q^n), q = exp(2 pi i T) -- "
                "the SAME q the Theta functions use. The FROZEN contract never "
                "pinned it because c_a was 0 everywhere and eta never entered. "
                "This is a NEW PIN, introduced by the re-issue and flagged as "
                "such. Lambda_j = Re ln eta^2(T_j) = 2 ln|eta(T_j)| is reported "
                "SEPARATELY from Re f_a so that an eta disagreement is "
                "diagnosed as an eta disagreement, not as an ordering failure."),
            "scope": (
                "this pins the ORDER and the eta CONVENTION. It does NOT supply "
                "a value for c_a^{(j)}, which remains OPEN (U4 / U21) and is "
                "never a number. Stage 5 may not switch thresholds on until "
                "C-9 is green on both implementations."),
        },
        "adopted_weight_rule": {
            "REGISTER": "[ref] MF-5 -- BLOCKING FOR THE RE-RUN. Closed here.",
            "tag": ADOPTED_WEIGHT_RULE,
            "marker": ADOPTED_WEIGHT_RULE_MARKER,
            "column_header_in_the_weight_table":
                WEIGHT_COLUMN_HEADERS["adopted"],
            "source": ("[ref] [ref]; "
                       "[ref], FROZEN. W4 = "
                       "Ibanez-Lust eqs. (2.25)/(2.26)/(2.30), "
                       "arXiv:hep-th/9202046, clause for clause."),
            "rule": ("n_I^(a) = v_a - 1 if twisted in plane a (physical twist "
                     "v_a in (0,1)); = -1 if untwisted matter DESCENDING from "
                     "plane a; = 0 otherwise -- a BULK state of plane a, i.e. "
                     "untwisted matter descending from another plane OR a "
                     "twisted sector that leaves T^2_a FIXED."),
            "differs_from_the_superseded_W1_in_exactly_one_clause": (
                "W1 assigned n_a = -1 on a plane the sector leaves fixed "
                "(eta_a = 0); W4 assigns 0. That W1 clause does not appear in "
                "Ibanez-Lust at all."),
            "what_it_moved": {
                "rows_moved": 180,
                "of": 258,
                "labels": "the four populated N=2 labels: T(0,1) 33, T(0,2) 48, "
                          "T(1,2) 54, T(2,1) 45",
                "unchanged": "T(2,2) (63) and U (15), in every entry",
                "Z_I_at_2ImT_eq_4.010424": "0.062176 -> 0.249350 (a factor 4 in "
                                           "the matter block of K)",
                "bimodal_collapse": ("SURVIVES, with a THIRD partition: "
                                     "{N=1 sectors} | {U + N=2 sectors}, base "
                                     "(2 Im T)^{-1}. [ref]"),
            },
            "branch_is_UNTOUCHED": (
                "W4 is applied on the SAME branch-selected sector as W1, so U17 "
                "is neither reopened nor resolved. Branch (beta) stays adopted, "
                "now anchored three ways. For all six N=2 labels sum_a n = -1 "
                "under BOTH branches, so the 180-row mover set and its K_f are "
                "IMMUNE to U17; only T(2,2)'s K_f depends on beta."),
            "binding_on_both_implementations": (
                "cross-check C-10. Explicit adopted-rule switch; header-tag "
                "column lookup; tag assertion; refuse to run on mismatch; emit "
                "the marker. The frozen generator bound columns BY POSITION and "
                "would have rebound W4 -> 'n_beta' silently on the regenerated "
                "table; contract v2 binds by header tag and fails the build "
                "instead."),
        },
        "test_fixture_F_A": {
            "WARNING": ("every value below is an ARBITRARY TEST CONSTANT chosen "
                        "so that two implementations produce identical numbers. "
                        "NONE of them is physics. In particular N_t = 1 is not a "
                        "claim about N_IJK (P6/D1)."),
            "N_t": "1 + 0i for all 356 surviving rows; 0 for the 4 eps_abc rows",
            "THETA_B1_a": ("1  [CONTRACT v2. Superseded fixture value, quoted "
                           "in place: 'Theta_0(T_a)'. Under W4 all 540 class-B "
                           "slots require weight 0 => CONSTANT; the constant is "
                           "absorbed into N_IJK and the fixture carries 1. This "
                           "is the ONE fixture value that moves in the "
                           "re-issue, and it is why W changes at all.]"),
            "THETA_B0_a": "1  [unchanged]",
            "PHI_W2_a": ("1  [unchanged in VALUE; its STATUS changes from an "
                         "unjustified assignment to a DERIVED one -- U25 CLOSED "
                         "by W4, required weight is 0 and a constant is exactly "
                         "a weight-0 object]"),
            "delta_GS^a": "0 (a = 1,2,3)",
            "c_a^{(j)}": "0",
            "k_a": "1",
            "M_s": "1",
            "s_ADS": "0 (OFF)",
            "theta_cutoff": "(m,n) in [-30,30]^2; stability checked at R = 40",
            "Theta_c_coset_representative_A14": (
                "c = (1/3,1/3) and c = (2/3,2/3) are the SAME coset class and "
                "Theta_c = Theta_{-c} because Q(-lambda) = Q(lambda) -- but the "
                "TRUNCATION is a box in the integer labels (m,n), not in Q, so "
                "the two representatives truncate different tails. USE "
                "c = (1/3,1/3). Verified harmless: the difference is below "
                "machine precision at R = 30, and D10 reports exactly 0 between "
                "R = 30 and R = 40."),
            "index_placement_note": (
                "in K^{I Jbar} D_I W conj(D_J W) both transpose conventions give "
                "the SAME real number, because K_{I Jbar} is Hermitian and the "
                "form is Hermitian. Verified; harmless."),
            "units": "reduced Planck",
            "Phi_configuration": (
                "for F_i, i = 1..258 (zero-based j = i-1): "
                "Phi = r * exp(i * theta), r = scale * (1 + (j mod 7)/10), "
                "theta = 2 pi (j mod 11)/11. scale is per test point."),
        },
        "test_points_PROVENANCE_contract_v2": (
            "SEALED BY THE RE-ISSUE. Every `reference` block below was produced "
            "by an INDEPENDENT THROWAWAY EVALUATOR written for the re-issue from "
            "the Sec.9 contract text alone and deliberately NOT committed "
            "(charter Sec.2: the two Stage-4 implementations must be written "
            "from the documents alone). That evaluator was VALIDATED FIRST by "
            "reproducing all 33 FROZEN contract-v1 reference numbers to "
            "3.1e-15 relative before a single W4 number was emitted. The "
            "numbers are transcribed constants here, not recomputed by this "
            "script. `reference_v1_SUPERSEDED` carries the frozen value beside "
            "each moved row so the re-run's diffs are attributable "
            "[ref], [ref])."),
        "test_points": [
            {
                "name": "P1_isotropic_origin",
                "S": "0.0 + 1.989437 i", "Re_T": [0.0, 0.0, 0.0],
                "Im_T": [2.005212, 2.005212, 2.005212],
                "Phi_scale": 0.0,
                "moved_under_W4": False,
                "why_nothing_moves_here": (
                    "P1 sits at Phi = 0, where Z_I does not enter K at all "
                    "(K = -ln Y - sum_a ln y_a) and W_Y == 0 identically. The "
                    "180-field K_f shift is therefore INVISIBLE at P1 in every "
                    "row -- including min eig, because the isotropic metric's "
                    "minimum is 1/y_a^2 = 0.0621755189466276 and T(2,2)'s 63 "
                    "fields (which do NOT move under W4) still sit on it. "
                    "P1 IS BIT-IDENTICAL ACROSS THE RE-ISSUE, which makes it "
                    "the re-run's regression anchor."),
                "reference": {
                    "Y": 3.978874,
                    "K": -5.54768977886472,
                    "exp_K": 0.003896448511272,
                    "W": "0 + 0j",
                    "abs_W": 0.0,
                    "Kinv_DW_DWbar": 0.0,
                    "V_F": 0.0,
                    "min_eig_K_IJbar": 0.0621755189466276,
                    "max_abs_Phi_sq": 0.0,
                    "noscale_C1a_4x4_SandT_subblock": 4.0,
                    "noscale_C1T_3x3_T_subblock": 3.0,
                    "noscale_C1c_full_262_contraction": 4.0,
                    "V_F_at_constant_W_equals_1_C1c_based": 0.003896448511272,
                    "noscale_note": ("at Phi = 0 all three readings COINCIDE at "
                                     "4 (and the T sub-block at 3), exactly; "
                                     "this point does not discriminate them"),
                },
            },
            {
                "name": "P2_isotropic_matter",
                "S": "0.0 + 1.989437 i", "Re_T": [0.0, 0.0, 0.0],
                "Im_T": [2.005212, 2.005212, 2.005212],
                "Phi_scale": 0.01,
                "moved_under_W4": True,
                "reference": {
                    "Y": 3.978874,
                    "K": -5.53862099517556,
                    "exp_K": 0.00393194527292403,
                    "W": "2.09228596952687e-05 + 4.65510753295984e-06 j",
                    "abs_W": 2.14344601978057e-05,
                    "Kinv_DW_DWbar": 0.000103361123169169,
                    "V_F": 4.06404860216516e-07,
                    "min_eig_K_IJbar": 0.0604046099821850,
                    "max_abs_Phi_sq": 0.000256,
                    "noscale_C1a_4x4_SandT_subblock": 3.99868917182970,
                    "noscale_C1T_3x3_T_subblock": 2.99868917182970,
                    "noscale_C1c_full_262_contraction": 3.99935761944320,
                    "V_F_at_constant_W_equals_1_C1c_based": 0.00392941946773029,
                    "noscale_note": ("the three readings SEPARATE here. Reading "
                                     "(b), which is NOT the contract, is not "
                                     "republished for v2 -- it was named in v1 "
                                     "only to be excluded and remains excluded."),
                },
                "reference_v1_SUPERSEDED": {
                    "K": -5.54444774279117,
                    "exp_K": 0.00390910143744313,
                    "W": "2.09228282778306e-05 + 4.65556475395546e-06 j",
                    "abs_W": 2.143452883368e-05,
                    "Kinv_DW_DWbar": 0.000200805330790344,
                    "V_F": 7.84963019257505e-07,
                    "min_eig_K_IJbar": 0.0586458205941527,
                    "noscale_C1a_4x4_SandT_subblock": 3.99481468746561,
                    "noscale_C1T_3x3_T_subblock": 2.99481468746561,
                    "noscale_C1c_full_262_contraction": 3.99739828413056,
                    "V_F_at_constant_W_equals_1": 0.00389893106619807,
                },
                "relative_change_v1_to_v2": {
                    "Y": 0.0, "max_abs_Phi_sq": 0.0,
                    "K": 1.0509e-03, "exp_K": 5.8438e-03,
                    "abs_W": 3.2021e-06,
                    "Kinv_DW_DWbar": 4.8527e-01,
                    "V_F": 4.8226e-01,
                    "min_eig_K_IJbar": 2.9990e-02,
                    "noscale_C1a_4x4_SandT_subblock": 9.6988e-04,
                    "noscale_C1T_3x3_T_subblock": 1.2937e-03,
                    "noscale_C1c_full_262_contraction": 4.9015e-04,
                    "V_F_at_constant_W_equals_1_C1c_based": 7.8197e-03,
                },
            },
            {
                "name": "P3_anisotropic_axions",
                "S": "0.05 + 1.989437 i", "Re_T": [0.1, 0.2, 0.3],
                "Im_T": [2.005212, 1.674530, 1.343305],
                "Phi_scale": 0.005,
                "moved_under_W4": True,
                "reference": {
                    "Y": 3.978874,
                    "K": -4.96420169235697,
                    "exp_K": 0.00698352348458259,
                    "W": "2.63077248384533e-06 + 5.93638155239097e-07 j",
                    "abs_W": 2.69691863450001e-06,
                    "Kinv_DW_DWbar": 4.86149810610663e-06,
                    "V_F": 3.39502338129963e-08,
                    "min_eig_K_IJbar": 0.0622337322999138,
                    "max_abs_Phi_sq": 6.4e-05,
                    "noscale_C1a_4x4_SandT_subblock": 3.99950506146098,
                    "noscale_C1T_3x3_T_subblock": 2.99950506146098,
                    "noscale_C1c_full_262_contraction": 3.99975354395955,
                    "V_F_at_constant_W_equals_1_C1c_based": 0.00698180235303619,
                    "noscale_note": ("the three readings SEPARATE here. Reading "
                                     "(b), which is NOT the contract, is not "
                                     "republished for v2 -- it was named in v1 "
                                     "only to be excluded and remains excluded."),
                },
                "reference_v1_SUPERSEDED": {
                    "K": -4.96567364913622,
                    "exp_K": 0.00697325160158498,
                    "W": "2.62883105518989e-06 + 5.93025687987516e-07 j",
                    "abs_W": 2.69489001321832e-06,
                    "Kinv_DW_DWbar": 8.38502138935881e-06,
                    "V_F": 5.84707119043701e-08,
                    "min_eig_K_IJbar": 0.0621703785311996,
                    "noscale_C1a_4x4_SandT_subblock": 3.99800810472219,
                    "noscale_C1T_3x3_T_subblock": 2.99800810472219,
                    "noscale_C1c_full_262_contraction": 3.99900271146489,
                    "V_F_at_constant_W_equals_1": 0.00696629725771027,
                },
                "relative_change_v1_to_v2": {
                    "Y": 0.0, "max_abs_Phi_sq": 0.0,
                    "K": 2.9643e-04, "exp_K": 1.4730e-03,
                    "abs_W": 7.5277e-04,
                    "Kinv_DW_DWbar": 4.2022e-01,
                    "V_F": 4.1936e-01,
                    "min_eig_K_IJbar": 1.0190e-03,
                    "noscale_C1a_4x4_SandT_subblock": 3.7443e-04,
                    "noscale_C1T_3x3_T_subblock": 4.9932e-04,
                    "noscale_C1c_full_262_contraction": 1.8775e-04,
                    "V_F_at_constant_W_equals_1_C1c_based": 2.2257e-03,
                },
            },
        ],
        "what_moved_and_why_contract_v2": {
            "headline": (
                "P1 is BIT-IDENTICAL. P2 and P3 move, and V_F moves a LOT: "
                "-48.2% at P2 and -41.9% at P3. The mover is the METRIC, not "
                "the superpotential."),
            "two_independent_causes_measured_separately": {
                "(i) the 180-field K_f shift (W4 weights)": {
                    "what": ("Z_I: 0.062176 -> 0.249350 on 180 of 258 fields, a "
                             "factor 4.010424 = 2 Im T in the matter block of "
                             "K. K^{I Jbar} falls by the same factor in those "
                             "directions, so the contraction "
                             "K^{I Jbar} D_I W conj(D_J W) roughly HALVES."),
                    "V_F alone at P2": "7.849630192575e-07 -> 4.064323084452e-07"
                                       "   (-4.8223e-01)",
                    "V_F alone at P3": "5.847071190437e-08 -> 3.393160889012e-08"
                                       "   (-4.1968e-01)",
                },
                "(ii) the 450 class-B Theta_0 factors -> 1": {
                    "what": ("THETA_B1_a was Theta_0(T_a) in the v1 fixture and "
                             "is the constant 1 under W4. This is the ONLY "
                             "change to W, and it is small because Theta_0 = "
                             "1 + 6q +... is 1.00002 at Im T = 2.005212 and "
                             "1.0013 at Im T = 1.343305."),
                    "V_F alone at P2": "7.849630192575e-07 -> 7.849162341683e-07"
                                       "   (-5.9602e-05)",
                    "V_F alone at P3": "5.847071190437e-08 -> 5.849921078601e-08"
                                       "   (+4.8740e-04)",
                },
                "combined (contract v2)": {
                    "V_F at P2": "4.064048602165e-07  (-4.8226e-01)",
                    "V_F at P3": "3.395023381300e-08  (-4.1936e-01)",
                },
            },
            "rows_that_did_NOT_move_anywhere": [
                "Y (no Z_I, no Theta)",
                "max_abs_Phi_sq (a property of the fixture, not the contract)",
                "the theta reference values (Theta_0, Theta_c are unchanged "
                "objects; only WHERE they appear changed)",
                "the W_ADS fixture arithmetic (c_a = 0, S unchanged, s_ADS = 0)",
                "EVERY P1 row",
            ],
            "sanity_that_the_direction_is_right": (
                "e^K RISES (K's matter term sum_I Z_I |Phi_I|^2 grows with Z_I) "
                "while the inverse-metric contraction FALLS faster, so V_F "
                "falls. Both effects are the same factor 4.010424 acting with "
                "opposite signs, and the contraction wins because it carries "
                "the inverse. The C-1 no-scale rows move TOWARD 4 and 3 "
                "because the matter block's contribution to the {S,T} "
                "sub-block shrinks."),
            "what_this_is_NOT": (
                "NOT a physics result. These are fixture numbers at N_t = 1 and "
                "an arbitrary Phi configuration that is not D-flat. The "
                "[A6] truncation bound O(lambda max|Phi|^2) ~ 4.6e-5 at P2 "
                "still bounds the PHYSICS content of any V_F quoted at "
                "Phi != 0, and the 1e-10 twin criterion still says nothing "
                "about it. The two must not be blurred."),
        },
        "theta_reference_values": {
            "Theta_0(2.005212 i)": "1.00002024993231 + 0 j",
            "Theta_c(2.005212 i)": "0.04500010173727 + 0 j",
            "Theta_0(1.674530 i)": "1.00016172344317 + 0 j",
            "Theta_c(1.674530 i)": "0.0899511811807958 + 0 j",
            "Theta_0(1.343305 i)": "1.00129599735342 + 0 j",
            "Theta_c(1.343305 i)": "0.180038771360994 + 0 j",
            "Theta_0(0.3 + 1.343305 i)": "0.999599514860738 + 0.00123256663502579 j",
            "Theta_c(0.3 + 1.343305 i)": "0.145591497912565 + 0.105824108800343 j",
            "sanity": ("|Theta_c| / 3 = 0.01500003, 0.02998373, 0.06001292 at the "
                       "three Im T above -- i.e. the frozen eps-map targets "
                       "0.015 / 0.03 / 0.06 to 4, 3 and 4 significant figures, "
                       "the residual being the rounding of the printed Im T "
                       "literals, NOT a discrepancy"),
        },
        "W_ADS_fixture_arithmetic": {
            "note": ("evaluated with det Mcal supplied as an EXTERNAL symbol so "
                     "that the exponent arithmetic can still be cross-checked "
                     "while s_ADS = 0 in V_F"),
            "fixture": "mfrak = 1e-3, k_4 = 1, c_4^{(j)} = 0, C2 - N_f = 1, M_s = 1",
            "form": "W_ADS = (C2 - N_f) * M_s^3 * exp(2 pi i * 4 pi k_4 * S) * mfrak",
            "at_S_eq_1.989437i": "6.041921252134077e-72 + 0 j",
            "at_S_eq_0.05+1.989437i": ("-4.182280122791052e-72 "
                                       "- 4.360429496218952e-72 j "
                                       "(|W_ADS| unchanged: 6.041921252134077e-72)"),
            "what_it_checks": ("the lambda_S = 4 pi k_a exponent (NOT pi = 4 pi/C2, "
                               "which is the pure-SYM value the model cannot "
                               "reach), and gate-2 axion behaviour: |W_ADS| is "
                               "independent of Re S while the phase rotates"),
        },
    }

    # ---- emit ---------------------------------------------------------------
    all_pass = all(v.get("pass", False) for v in checks.values())

    payload = {
        "meta": {
            "item": "SP-3 -- the V_F assembly spec",
            "produced": "2026-08-03",
            "contract_version": CONTRACT_VERSION,
            "reissue": {
                "date": "2026-08-03",
                "version": CONTRACT_VERSION,
                "supersedes": ("contract v1 -- W1(beta), the FROZEN contract "
                               "[ref] gated (sp3_vf_terms.json "
                               "sha256(16) 0eec09df13672451)"),
                "authority": [
                    "[ref] A-6 (A-6.2's binding "
                    "key/value updates -- applied HERE by the generator, never "
                    "by hand-editing the JSON)",
                    "[ref] A-5 (post-[ref])",
                    "[ref] (FROZEN, [ref])",
                    "[ref], Sec.6 (MF-1, MF-5), "
                    "Sec.5.3 (C-3), Sec.4.4 (NA-1), Sec.7 (freeze mechanics)",
                ],
                "what_changed": [
                    "the ADOPTED weight rule: W1(beta) -> W4, bound BY HEADER "
                    "TAG (MF-5); 180 of 258 fields move, Z_I 0.062176 -> "
                    "0.249350",
                    "all 540 class-B plane factors -> the constant 1 "
                    "(THETA_B1_a was const*Theta_0(T_a) on 450 of them)",
                    "all 72 class-C plane factors -> the constant 1; U25 CLOSED",
                    "ADMITTED_COORDS per term -> the term's CLASS-A PLANES ONLY",
                    "MF-1 CLOSED: the 12-row c_a^{(j)} ordering pinned, with a "
                    "test-only asymmetric probe (C-9) and sealed reference "
                    "values, plus the eta convention the probe forces",
                    "MF-5 CLOSED: adopted-rule tag, header-tag column binding, "
                    "loader assertion (C-10) and the marker "
                    "WEIGHT_RULE_W4_ADOPTED",
                    "C-3 RESTATED at period 3 in three clauses ([ref])",
                    "MF-3: the V_F-at-constant-W=1 row RELABELLED "
                    "'..._C1c_based'",
                    "MF-4: D7's min-eig tolerance stated; never bit-compared",
                    "MF-2 / NA-1: carried here, with their sp2 addenda flagged "
                    "as STILL OWED",
                    "the 3 test points RE-SEALED; P1 bit-identical, P2/P3 move",
                ],
                "what_did_NOT_change": [
                    "the 360-term extraction and the 225/81/27/18/9 sector "
                    "census",
                    "the 468/540/72 dressing-class split (a localisation "
                    "statement, weight-rule independent)",
                    "the leading-eps census 162/126/36/36",
                    "the four eps_abc-vanishing trilinears -- unchanged, and "
                    "still the only place any residual weight gap lives",
                    "the 40 = 37 + 3 + 0 hidden mass operators; det N = 0",
                    "the ADS term, its existence switch and its default OFF; "
                    "the default W = W_Y alone",
                    "U23's wiring and its absence marker",
                    "N_IJK -- still OPEN (P6 / DEFERRED D1), still never a "
                    "number, so NO CLAIM THAT W IS COMPLETE may be made",
                    "the Theta reference values and the W_ADS fixture "
                    "arithmetic",
                    "every P1 reference value",
                ],
                "acceptance_test_that_follows": (
                    "the twins refresh SEPARATELY against this file (they are "
                    "NOT touched by the re-issue), then [ref]'s own battery "
                    "-- code/gate4/, seed 20260803, ~3 min -- is re-run as the "
                    "ACCEPTANCE TEST. Only then Stage 5."),
            },
            "freeze": ("FROZEN 2026-08-03 -- [ref]; 14 amendments "
                       "applied. Gate: [ref] (adversarial "
                       "pre-Stage-4 gate, charter Sec.1.9) -- verdict PASS with "
                       "14 amendments, 4 blocking: A1 (the C-1 rule pinned to "
                       "the 4x4 {S,T} sub-block contraction, C-1a/C-1T/C-1c all "
                       "published, reading (b) named and excluded), A2 (U24 "
                       "collapsed under [PF-1]: THETA_B1_a = const*Theta_0, "
                       "THETA_B0_a = const, U24 re-scoped into P6), A3 (U25 "
                       "restated as a CONTRADICTION between two frozen "
                       "documents; the branch fork struck from its escape "
                       "list), A4 (two wrong register labels in this JSON "
                       "fixed: U25 -> U26, U26 -> U27); non-blocking A5-A14. "
                       "Changes henceforth only by dated addendum after gate "
                       "review. This stamp is emitted from the generator so it "
                       "survives regeneration. RE-ISSUED 2026-08-03 as "
                       + CONTRACT_VERSION + " -- see meta.reissue. The freeze "
                       "is NOT broken by the re-issue: the JSON is regenerated "
                       "from its generator with A-6.2's binding key/value "
                       "updates, exactly as A-6.2 requires, and is NEVER "
                       "hand-edited."),
            "generated_by": "scripts/sp3_extract.py",
            "convention": "Convention M [ref], FROZEN)",
            "spec_document": "[ref]",
            "inputs": {
                "W_360": os.path.relpath(W_RAW, REPO).replace("\\", "/"),
                "weights": os.path.relpath(WEIGHTS_MD, REPO).replace("\\", "/"),
                "sp1_map": os.path.relpath(SP1_JSON, REPO).replace("\\", "/"),
            },
            "frozen_premises": [
                "[ref] (Sec.F.1, F.3 -- the "
                "theta-dressing form)",
                "[ref] (ONE ADS term)",
                "[ref] (Sec.0, Sec.3.4 C1-C5, addendum)",
                "[ref] (Sec.W-2, W-2a)",
                "[ref] (Sec.1.1, Sec.2.4 branch beta, Sec.5.2)",
                "[ref] (the 262-coordinate patch)",
                "[ref] (V_D, domain gates D1-D6)",
            ],
            "anti_claim": ("This file is a SPEC. It contains no amplitude, no VEV, "
                           "no stationary point, no scale in GeV, no N_IJK value, "
                           "no choice among C1-C5, and no claim that W is "
                           "complete."),
            "all_checks_pass": all_pass,
        },
        "invariant_checks": checks,
        "plane_factor_admissibility_criterion": ADMISSIBILITY_CRITERION,
        "W2_coupling_side_exclusion": {
            "headline": ("W2 requires a modular form of weight -1/3 on ALL 540 "
                         "class-B slots. A non-integral weight is not a form at "
                         "all. This is a DECISIVE coupling-side exclusion of "
                         "W2, independent of and stronger than [ref] "
                         "Sec.2.4's existing argument."),
            "census_W2": checks["I-21_W2_coupling_side_exclusion"]["census"],
            "and_W2_closes_the_45": (
                "under W2 the class-C census collapses to 60 at w = 0 -- i.e. "
                "the 45 U25 slots CLOSE -- with the residual 4 at w = 2 and 8 "
                "at w = -1 sitting entirely inside the four eps_abc-vanishing "
                "terms, hence moot."),
            "the_statement": (
                "NO MEMBER OF THE FROZEN {W1, W2} PAIR MAKES THE MODULAR "
                "BOOKKEEPING CLOSE ON ALL 1080 SLOTS."),
            "relevance": ("directly decision-relevant for U1, and it sharpens "
                          "the U1 work order that would settle U25. Recorded by "
                          "dated addendum on [ref] (U1), "
                          "2026-08-03 post-[ref]."),
            "scope": ("a COUPLING-SIDE statement. It does not settle U1's "
                      "equation-level Ibanez-Lust reading, and NO verdict on "
                      "U1 is declared here."),
            "source": "[ref]; check I-21.",
        },
        "dressing_class_census": dict(class_census),
        "coset_census": dict(Counter(
            (p["dressing_class"], p.get("coset_label"))
            for r in rows for p in r["planes"]
        ).most_common()) if False else {
            "%s|%s" % (k[0], k[1]): v for k, v in Counter(
                (p["dressing_class"], str(p.get("coset_label")))
                for r in rows for p in r["planes"]).items()},
        "leading_eps_power_census": dict(Counter(
            r["Y_dressing"]["leading_eps_power"] for r in rows)),
        "symbolic_parameters": {
            "N_IJK": {
                "count": len(rows),
                "status": "OPEN -- P6 / [ref] DEFERRED D1",
                "what_would_close_it": ("the DFMS / Hamidi-Vafa Gamma-function "
                                        "quantum normalization, evaluated for "
                                        "each twist configuration"),
                "rule": "NEVER a number. Two implementations must carry it as a "
                        "free complex parameter keyed by N_slot.",
            },
            "THETA_B1_a": {
                "count": sum(1 for r in rows for p in r["planes"]
                             if p.get("was_THETA_B1_slot_under_W1beta")),
                "count_note": ("the 450 class-B slots that required weight 1 "
                               "under the SUPERSEDED W1(beta). Under W4 they "
                               "require weight 0 and are indistinguishable from "
                               "the other 90; the count is retained so the "
                               "closure is auditable slot by slot."),
                "status": ("CLOSED -- U24 residue resolved by W4 (U1 CLOSED, "
                           "[ref]). All 540 class-B slots "
                           "require weight 0; a weight-0 holomorphic Gamma(3) "
                           "form IS a constant ([PF-1], dim M_0 = 1)."),
                "required_weight": 0,
                "value": 1,
                "value_note": "the constant, absorbed into N_IJK",
                "SUPERSEDED_quoted_in_place": {
                    "required_weight": 1,
                    "value": "THETA_B1_a = const * Theta_0(T_a)",
                    "under": "W1(beta), frozen contract v1",
                },
                "what_this_removes": (
                    "the residual T-dependence these 450 slots carried -- "
                    "O(q_a) = 6 eps_a^3, i.e. 2.0e-5 at eps = 0.015 and 1.3e-3 "
                    "at eps = 0.06 -- is now EXACTLY ZERO. This is the ONLY "
                    "change the re-issue makes to W, and it is why |W| moves at "
                    "3.2e-6 (P2) and 7.5e-4 (P3) while V_F moves at ~48% and "
                    "~42% for an entirely different reason (the metric)."),
                "leading_behaviour": "constant; no T-dependence at any order",
            },
            "THETA_B0_a": {
                "count": 90,
                "count_note": ("the 90 class-B slots that already required "
                               "weight 0 under W1(beta). Under W4 all 540 "
                               "class-B slots are in this state."),
                "status": ("CLOSED -- unchanged in substance. FIXED as a "
                           "constant under [PF-1]; the constant is P6."),
                "required_weight": 0,
                "value": 1,
                "why_it_is_forced": (
                    "dim M_0(Gamma(3)) = 1: a HOLOMORPHIC weight-0 form for "
                    "Gamma(3), holomorphic at all four cusps, is a constant. "
                    "[PF-1] applied uniformly -- which under W4 is satisfied BY "
                    "CONSTRUCTION across all 540 class-B slots, meeting Gate "
                    "SP-3 amendment A10's demand that could not be met on the "
                    "frozen rule."),
            },
            "PHI_W2_a": {
                "count_total_planes": sum(
                    1 for r in rows for p in r["planes"]
                    if p.get("was_PHI_W2_slot_under_W1beta")),
                "count_in_surviving_couplings": sum(
                    1 for r in rows for p in r["planes"]
                    if p.get("was_PHI_W2_slot_under_W1beta")
                    and not r["amplitude_status"].startswith("VANISHES")),
                "count_in_identically_vanishing_couplings": sum(
                    1 for r in rows for p in r["planes"]
                    if p.get("was_PHI_W2_slot_under_W1beta")
                    and r["amplitude_status"].startswith("VANISHES")),
                "affected_surviving_terms": 45,
                "status": ("CLOSED -- U25 resolved by W4 (U1 CLOSED, [ref] "
                           "PASS 2026-08-03). NOT a contradiction: required "
                           "weight is 0, not 2."),
                "required_weight": 0,
                "value": 1,
                "value_note": ("the constant [ref] "
                               "PREMISE.3(a) supplies, absorbed into N_IJK"),
                "SUPERSEDED_quoted_in_place": {
                    "required_weight": 2,
                    "status": ("OPEN -- U25. Restated by [ref] A3 as a "
                               "CONTRADICTION between [ref] "
                               "and [ref], and "
                               "'one of the two must move'."),
                    "candidate": "NONE admissible under the frozen premises",
                    "under": "W1(beta), frozen contract v1",
                },
                "how_it_closed": (
                    "NEITHER of the two frozen documents moved. "
                    "PREMISE.3(a) is CORRECT (S_cl == 0 on a class-C plane by "
                    "removable singularities, so the factor is a constant, "
                    "which is a WEIGHT-0 object) and Sec.4.5 is CORRECT "
                    "(w_a = -1 - sum_I n_I^(a) is an identity). The guilty "
                    "ingredient was an unexamined THIRD one: [ref] "
                    "Sec.2.4's W1 clause eta_a = 0 => n_a = -1, which Sec.4.5's "
                    "correct identity was being fed. A clean instance of "
                    "[ref]"),
                "and_the_45_SURVIVE": (
                    "so every consequence Sec.8.2 hung on their possible "
                    "vanishing is settled in the surviving direction: rank "
                    "M_{SU(3)_hid} stays 1 (not 0), N_f(SU(3)_hid) <= 12 (not "
                    "13), [ref]'s Lemma interval "
                    "N_f in [4,12] stands as written, U26 does not move, and "
                    "the SU(4) det M_h -- hence W_ADS -- is entirely "
                    "unaffected."),
                "residual_12_slots": ("4 @ w = 2 and 8 @ w = -1, lying ENTIRELY "
                                      "inside the four eps_abc-vanishing "
                                      "couplings. MOOT. 57 = 45 + 12."),
            },
            "c_a^{(j)}": {
                "status": "OPEN -- U4 / U21. NEVER a number.",
                "enters": "f_a, hence W_ADS and g_a^2 = 1/Re f_a",
                "row_ordering_PINNED_contract_v2": THRESHOLD_FACTOR_ORDER,
                "row_ordering_register": ("[ref] MF-1, BLOCKING FOR STAGE 5. "
                                          "See assembly_contract."
                                          "threshold_row_ordering and "
                                          "cross-check C-9."),
            },
            "delta_GS^{(j)}": {"status": "OPEN -- U4/U13", "enters": "Y, kappa_FI"},
            "M_s, k_a": {"status": "OPEN -- U12 (absolute scale, axion period)"},
            "<s>": {"status": "not a spec quantity -- singlet VEVs are P5"},
        },
        "assembly_contract": contract,
        "ADS_term": ads,
        "U23_wiring": u23,
        "unknowns_registered": {
            "U24": {
                "STATUS_contract_v2": (
                    "RESIDUE CLOSED by W4. All 540 class-B slots require weight "
                    "0, so [PF-1] fixes the FUNCTION outright (a constant) with "
                    "no rho_{T'}-component check needed -- that check survives "
                    "only as corroboration of the grade-0 coset reading. U24 "
                    "itself remains RE-SCOPED INTO P6 (the residual constant). "
                    "Everything below is the SUPERSEDED v1 text, quoted in "
                    "place [ref]"),
                "title": ("RE-SCOPED ([ref] A2): the rho_{T'}-component "
                          "identification for the class-B plane factor -- it "
                          "REDUCES TO P6 once made. It is NOT an independent "
                          "unknown about which function dresses class B."),
                "affects": "540 of the 1080 (term, plane) slots; 270 of the 360 "
                           "trilinears have at least one such plane",
                "what_is_fixed": ("the coset -- SP-1 check I-L shows the two "
                                  "localised labels COINCIDE in every such plane "
                                  "of MSSM61, so it is the c = 0 class; and the "
                                  "modular WEIGHT, which is 1 on 450 slots (the "
                                  "delocalised leg is a twisted fixed-torus state, "
                                  "n_a = -1) and 0 on 90 (the delocalised leg is "
                                  "untwisted with n_a = 0 on that plane)"),
                "what_is_now_also_fixed": (
                    "the FUNCTION, up to a multiplicative constant. Under "
                    "[PF-1] -- exactly the premises Sec.F.1 already assumes for "
                    "class A -- weight + q-grade fix it: THETA_B1_a = "
                    "const * Theta_0(T_a) and THETA_B0_a = const. Both "
                    "constants are absorbable into N_IJK, i.e. into P6."),
                "what_remains_open_and_it_is_all_that_remains": (
                    "the one check that buys the collapse: that the class-B leg "
                    "content transforms in the SAME rho_{T'} component that the "
                    "c = 0 coset label selects. Once made, U24 is P6."),
                "size_of_the_ignorance_CORRECTED": (
                    "The delivered version quoted 2.0e-5 (eps = 0.015) to 1.3e-3 "
                    "(eps = 0.06) while simultaneously asserting that ANY "
                    "weight-1 Gamma(3) form was admissible. [ref] A2: those "
                    "two statements are inconsistent. If the factor really were "
                    "'any weight-1 form' it could be Theta_c, whose magnitude is "
                    "3*eps = 0.045 to 0.18 -- a factor 10-70 SUPPRESSION on 450 "
                    "slots, not 1e-5. The quoted number is the Theta_0-vs-1 gap, "
                    "which PRESUPPOSES the identification. Under the collapse "
                    "adopted here the identification is made, and the "
                    "2.0e-5... 1.3e-3 figure is then the correct statement of "
                    "the residual T-dependence relative to a constant."),
                "severity_for_stage_4": (
                    "NOTHING leading-order hangs on it. The class-B factors are "
                    "1 + O(q) objects on every candidate, so at orbifold-point "
                    "moduli they shift |Y| by <= 1.3e-3 and shift NO leading-eps "
                    "power: the leading power is set entirely by the c != 0 "
                    "class-A planes, and the 162/126/36/36 census is "
                    "class-B-independent. V_F assembles with these symbolic. "
                    "What hung on the collapse was the HONESTY of any future "
                    "magnitude statement, and 274 of 360 rows (270 of the 356 "
                    "survivors, 76%) carry at least one symbolic plane factor."),
                "what_would_close_it": ("the rho_{T'}-component check above; and "
                                        "at equation level, the DFMS / "
                                        "Hamidi-Vafa classical sum for a "
                                        "correlator with two twist fields and "
                                        "one untwisted vertex operator"),
                "owner": "Stage 2B follow-on",
            },
            "U25": {
                "STATUS_contract_v2": (
                    "CLOSED by W4 -- and it closes WITHOUT the 45 couplings "
                    "vanishing. The required weight on the 45 was never 2; it "
                    "is 0, and a constant is exactly a weight-0 object. Neither "
                    "frozen document moved; the guilty ingredient was "
                    "[ref]'s W1 clause for eta_a = 0. "
                    "Sec.8.2's own ordering of the three resolutions was right "
                    "on the first horn ('rule W1 is wrong for eta_a = 0 legs "
                    "(U1) -- most likely'). Resolutions (2) and (3) are "
                    "EXCLUDED. Everything below is the SUPERSEDED v1 text, "
                    "quoted in place [ref]"),
                "title": ("45 surviving trilinears require a WEIGHT-2 dressing "
                          "factor on a plane where no leg is twisted -- and "
                          "Sec.F.1 supplies no such object"),
                "affects": ("the 27 U.T(1,2).T(2,1) couplings on plane 3 and the "
                            "18 U.T(0,1).T(0,2) couplings on plane 2; one plane "
                            "each, 45 couplings, 12.5% of the 360"),
                "why": ("on those planes all three legs carry n_a = -1 under "
                        "branch (beta), so sum_I n_I^{(a)} = -3 and modular "
                        "covariance (W -> J^{-1} W) demands a weight-2 factor. "
                        "But Liouville (Sec.PREMISE.3(a)) forbids an instanton "
                        "there, so the factor cannot be an instanton sum."),
                "RESTATED_as_a_contradiction_A3": (
                    "It is NOT a missing object. The class-C plane has no "
                    "twisted leg, so the monodromy is trivial at all three "
                    "punctures; a finite-action holomorphic map from CP^1 minus "
                    "3 points to T^2_a with trivial monodromy extends across "
                    "the punctures by removable singularities and is CONSTANT "
                    "(PREMISE.3(a)). S_cl == 0 identically, so the plane factor "
                    "is a constant -- a WEIGHT-0 object -- while covariance "
                    "demands weight 2. Under [PF-1] the grade-0 subspace of "
                    "M_2(Gamma(3)) is the single line Theta_0^2 = 1 + 12q + "
                    "36q^2 +..., which is NON-constant: it carries "
                    "q-corrections on precisely the plane where Liouville "
                    "forbids them. NO OBJECT ADMISSIBLE UNDER THE FROZEN "
                    "PREMISES CAN FILL THE SLOT. U25 is a LIVE INCONSISTENCY "
                    "between [ref]'s weight bookkeeping and "
                    "[ref], on 45 of the 356 "
                    "surviving trilinears, and ONE OF THE TWO MUST MOVE."),
                "branch_fork_does_NOT_move_it": (
                    "the delivered version listed 'branch (beta) / rule W1 is "
                    "wrong for untwisted legs' among the escapes. The (alpha) / "
                    "(beta) fork is REFUTED as an escape by this document's own "
                    "data: recomputed under branch (alpha) the class-C census "
                    "is IDENTICAL ({C: 15@0, 49@2, 8@-1}), because U-sector "
                    "weights are branch-independent by construction and "
                    "T(1,2)/T(2,1) carry n_3 = -1 in BOTH branches. Only a "
                    "change to RULE W1 ITSELF (the eta_a = 0 => n_a = -1 "
                    "assignment) can move U25. 'branch (beta)' is struck from "
                    "the escape list; 'rule W1 (U1)' stays. [ref] A3(i)."),
                "phase_32_relation_FAMILY_NOT_IDENTIFICATION": (
                    "U25's missing factor is NOT the 'geometrically "
                    "orphaned' eps^2-grade form. Same space M_2(Gamma(3)) "
                    "(dim 3, basis {Theta_0^2, Theta_0 Theta_c, Theta_c^2}), "
                    "DIFFERENT component: needs GRADE 2 (Theta_c^2, "
                    "leading 9 q^{2/3}) and fails because the A_2 norm form "
                    "realizes only Q = {0, 1/3} mod 1 on all three cosets, so "
                    "no string-allowed coupling can carry it; U25 needs GRADE 0 "
                    "(Theta_0^2, leading 1) and fails because the plane carries "
                    "no instanton at all and so can carry only a constant. Both "
                    "instance the same structural pattern -- weight-2 objects "
                    "exist in the form ring but have no geometric carrier on "
                    "T^6/(Z_3 x Z_3) -- and is the PRECEDENT that "
                    "makes 'the missing factor probably does not exist' the "
                    "more likely reading. CROSS-REFERENCE, NOT IDENTIFICATION "
                    "([ref]). Source: "
                    "[ref]."),
                "ordering_of_the_three_resolutions_as_a_PRIOR_not_a_ruling": (
                    "(1) rule W1 is wrong for eta_a = 0 legs (U1) -- most "
                    "likely, and note that the SUPERSEDED W2 fold closes all 45 "
                    "(check I-21); (2) the 45 couplings vanish; (3) a derived "
                    "non-instanton weight-2 carrier -- least likely, and "
                    "unprecedented on this orbifold."),
                "not_resolved_and_not_invented": (
                    "[ref] does list a weight-2 object (the A_4 "
                    "triplet Y_i of Gamma_3), and the untwisted leg on such a "
                    "plane is the matter partner of T_a itself, which is "
                    "suggestive -- but no premise memo derives either, and SP-3 "
                    "adopts neither. The slot is PHI_W2_a and it is symbolic."),
                "what_would_close_it": ("a premise memo for the U.T.T coupling on "
                                        "its fixed-torus plane: what object "
                                        "supplies the weight, whether RULE W1 is "
                                        "wrong for untwisted legs (U1), or "
                                        "whether these 45 couplings are "
                                        "identically zero"),
                "note_on_the_third_possibility": (
                    "if the resolution were that the couplings vanish, it would "
                    "remove 45 of the 356 surviving trilinears from W_Y -- and "
                    "among them ALL THREE SU(3)_hid mass operators (W3_014, "
                    "W3_020, W3_026), driving rank M_{SU(3)_hid} from 1 to 0 at "
                    "renormalizable order. The 37 SU(4) mass operators are NOT "
                    "affected (0 of 37 lie in the 45), so U26 would not move. "
                    "Computed, not assumed. NOT asserted in either direction; "
                    "this is exactly why the slot is symbolic rather than set to "
                    "1 -- setting it to 1 silently asserts the 45 survive, and a "
                    "frozen rank statement depends on that."),
                "also_computed": (
                    "in all 45 the untwisted leg's plane of descent IS the "
                    "class-C plane (27 x plane 3, 18 x plane 2), 45/45. Gate "
                    "SP-3 A12: this is a CONSEQUENCE of the weight census, not "
                    "an independent finding -- a class-C plane at w = 1 is "
                    "absent from the census, and w_a = -1 + (#legs descending "
                    "from plane a), so the U leg is forced to descend from the "
                    "gapped plane. It is what makes U25 systematic rather than "
                    "accidental, and any resolution must reproduce it."),
                "owner": "Stage 2B follow-on / Stage 1 (U1)",
            },
            "U26": {
                "title": ("the ADS existence switch: the ADS window needs "
                          "rank M_{SU(4)} = 10, and the frozen post-[ref] bound "
                          "is rank <= 9"),
                "why": ("[ref] tightened the bound to "
                        "<= 9 (F_1's 3 slots unliftable to all orders, F_5's 1 "
                        "slot unliftable at renormalizable order because its only "
                        "operator F_5 F_6 F_11 is one of the four eps_abc-zeros). "
                        "N_f = 13 - rank M, so rank <= 9 gives N_f >= 4 = N, "
                        "which is OUTSIDE the ADS window: N_f = 4 is the "
                        "quantum-deformed constraint and N_f = 5 is s-confining. "
                        "Addendum (iv) explicitly declines to draw the "
                        "consequence for C1-C5; SP-3 therefore cannot assemble "
                        "the ADS term unconditionally."),
                "consequence_for_stage_4": ("s_ADS defaults to 0. Setting it to 1 "
                                            "requires, AT MINIMUM, an n >= 4 "
                                            "operator lifting F_5 AND the sextet "
                                            "mass of C1 AND the meson field-space "
                                            "extension (U27) AND condition C4 -- "
                                            "all DEFERRED (D12, E-D1, E-D6)."),
                "why_C4_belongs_on_that_list_A11": (
                    "lifting F_5 raises the CEILING to 10; N_f = 3 requires the "
                    "REALIZED rank to SATURATE at exactly 10, against eight "
                    "U(1) D-flatness constraints, with [ref] "
                    "Sec.F.3 establishing that NO singlet operator is "
                    "U(1)-neutral. Rank 9 or 8 puts the theory in "
                    "[ref], BOTH of which "
                    "supply no moduli term. [ref]"),
                "owner": "Stage 2 [ref] evaluation)",
            },
            "U27": {
                "title": ("the composite-meson Kahler metric: W_ADS is a function "
                          "of det Mcal, and the mesons Mcal are not among the 262 "
                          "coordinates"),
                "why": ("ADS with 3 massless flavours introduces the composites "
                        "Mcal = Q_i Qbar_j as light degrees of freedom that "
                        "Stage 3 does not contain [ref] E-D6). On "
                        "the gauge-preserving patch every hidden-charged Phi has "
                        "zero VEV, so Mcal = 0 and W_ADS DIVERGES -- the frozen "
                        "'ADS with 3 massless flavours is a runaway' caveat. "
                        "There is therefore NO admissible test point for W_ADS "
                        "inside the regime-O patch as specified."),
                "consequence_for_stage_4": ("V_F may not be evaluated with "
                                            "s_ADS = 1 until the field space is "
                                            "extended by the meson directions and "
                                            "a Kahler metric for them is derived. "
                                            "The exponent arithmetic is still "
                                            "cross-checked, with det Mcal "
                                            "supplied as an external symbol "
                                            "(assembly_contract."
                                            "W_ADS_fixture_arithmetic)."),
                "owner": "Stage 3 / Stage 2 (E-D6)",
            },
            "U15_disposition": {
                "item": ("[ref] U15 -- 'modular-weight "
                         "saturation of Y_IJK on partially twisted planes... "
                         "verified on 90 of 360... THE HIGHEST-VALUE SINGLE "
                         "COMPUTATION LEFT IN THE STAGE-3 MATTER SECTOR'"),
                "disposition": (
                    "SUBSTANTIALLY DISCHARGED BY SP-3. This document has run "
                    "exactly that computation on the remaining 270, i.e. on all "
                    "1080 (term, plane) slots. Answer: saturation HOLDS on "
                    "class A (468/468 at w = 1); on class B it is DETERMINED "
                    "(450 at w = 1, 90 at w = 0) and, under [PF-1], now also "
                    "SUPPLIED up to the P6 constant; and it FAILS on 45 "
                    "class-C slots (U25). U15 predicted precisely this fork -- "
                    "'if they fail to saturate under (beta), either (beta) is "
                    "wrong or Sec.F.1's admitted form is incomplete on that "
                    "plane' -- and the second horn is where it lands, sharpened "
                    "by A3 into a contradiction between two frozen documents."),
                "recorded_because": ("register hygiene: the disposition must be "
                                     "recorded against the item that ORDERED "
                                     "the work. The delivered version never "
                                     "named U15. [ref]"),
                "owner_of_the_residue": "Stage 2B / Stage 1 (U1), via U25",
            },
            "register_uniqueness": ("[ref] "
                                    "before this document (U1-U13 [ref] "
                                    "Sec.8; U14 [ref]; U15-U17 "
                                    "[ref]; U18-U20 "
                                    "[ref]; U21-U22 "
                                    "[ref]; U23 "
                                    "[ref] post-Gate-SP addendum). "
                                    "Verified by grep before U24-U27 were "
                                    "written -- [ref] F-2 addendum."),
        },
        "terms": rows,
        "hidden_mass_operators": massops,
    }

    # The docstring says the invariant battery runs BEFORE anything is emitted.
    # The delivered version wrote the JSON first and returned 1 afterwards, so a
    # failing build still left a bad file on disk -- which is exactly what
    # happened when the frozen generator was run against the regenerated W4
    # table during this re-issue.  Contract v2 makes the claim true.
    if not all_pass:
        failed = [k for k, v in checks.items() if not v.get("pass")]
        print("SP-3 extraction: INVARIANT CHECKS FAILED -- nothing written.")
        for k in failed:
            print("   FAIL  %s" % k)
        return 1

    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, sort_keys=False)

    # ---- transcript ---------------------------------------------------------
    print("SP-3 extraction  [%s]" % CONTRACT_VERSION)
    print("  trilinears parsed         : %d" % len(rows))
    print("  sector signatures         : %s"
          % {"|".join(k): v for k, v in sorted(sig_census.items())})
    print("  plane dressing classes    : %s" % dict(class_census))
    print("  leading eps power census  : %s"
          % dict(sorted(Counter(r['Y_dressing']['leading_eps_power']
                                for r in rows).items())))
    print("  hidden mass operators     : %s (total %d)"
          % (n_mo, sum(n_mo.values())))
    print("  eps_abc-vanishing terms   : %s" % found)
    print("  --- invariant checks ---")
    for k, v in checks.items():
        print("   %-42s %s" % (k, "PASS" if v.get("pass") else "FAIL"))
    print("  ALL CHECKS PASS: %s" % all_pass)
    print("  written: %s" % OUT_JSON)
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
