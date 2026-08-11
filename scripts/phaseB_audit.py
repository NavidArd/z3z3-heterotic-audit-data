"""
/ Phase B — failing-leg audit for the three Phase A near-miss models
(MSSM27, MSSM49, MSSM45), independent of scripts/prefilter.py.

Task [ref] Phase B + orchestrator brief): for each
near-miss model, re-derive its FAILING filter leg(s) directly from the rawest
per-model data available, with freshly written enumeration code, to decide
whether the Phase A failure is real or an artifact of how prefilter.py read
the model (labeling conventions, CPT reduction, fixed-point resolution,
hypercharge embedding).

Failing legs audited (from [ref]:
  MSSM27 — fails only (c), on the d^c leg (the sole passing down-triple uses
           an UNTWISTED d^c; twisted d^c classes have orbits but appear in no
           passing triple).
  MSSM49 — fails (b_down) (no chiral (Q, d^c, H_d) trilinear) and therefore
           (d); the relaxed diagnostic finds (F_80, F_21, F_4) with the d^c
           leg F_21 classified vector-like.
  MSSM45 — fails (b_lep) (zero (L, e^c, H_d) trilinears even with chirality
           lifted) and (c) on the u^c leg (the sole up-triple uses the
           UNTWISTED u^c F_3).

What this script does, per model:
  1. LABEL VERIFICATION: parse the fresh orbifolder `print summary with
     labels` output (catalogue/near_miss_couplings/<model>/
     out_step1_labels.txt, generated 2026-07-11 with the same Docker image +
     model file as the 77-model scan) and verify that every label's
     (representation, U(1) charges) matches catalogue/inputs/
     parsed_spectrum.json exactly. This checks the parsed mirror against the
     orbifolder's own fresh output — the rawest available source.
  2. ALPHA-FREE QUARK-BLOCK ENUMERATION: every trilinear with observable
     structure (s3,2) x (-s3,1) x (1,2) over hidden-singlet left-chiral
     states, both color orientations s = +/-1, requiring point-group sum
     (0,0) mod 3 and exact U(1)^n invariance (all U(1)s). No hypercharge, no
     chirality cut. Each leg is then annotated with its hypercharge under the
     program-canonical alpha and its chirality status (independent maximum-
     matching computation). This is a superset of every possible filter
     (a)/(b_down) triple under ANY hypercharge embedding.
  3. LEPTON-BLOCK ENUMERATION: same for (1,2) x charged (1,1) x (1,2).
  4. CHIRALITY DOSSIER for named states (e.g. MSSM49 F_21): list the
     SM-conjugate anti-states, the point-group-allowed pairings, and whether
     the state is eaten in every maximum matching (with the matching sizes
     shown), so the vector-like verdict can be checked by hand.
  5. TRIPLICATION DOSSIER for the failing (c) roles: all twisted classes of
     the role shape, their fixed-point orbits, and whether any orbit class
     appears in any invariant trilinear of the right shape.

Validation: the same code run on MSSM61 must reproduce [ref]
[ref]: the only up-type
quark-block trilinear is the vector-like U-sector F_13 F_15 F_14, and the
down/lepton classes F_157/F_109/F_4 and F_111/F_158/F_4 appear.

Inputs:
  catalogue/inputs/parsed_spectrum.json
  catalogue/inputs/sm_identification.json
  u1_charges/superseded_fit/hypercharge_identification.json
  catalogue/near_miss_couplings/<model>/out_step1_labels.txt

Output:
  output/phaseB_audit_regenerated.json  (+ human-readable stdout report)

Usage:  python scripts/phaseB_audit.py    (from F:\\physics)
"""

import json
import re
from collections import defaultdict
from fractions import Fraction

import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from _pkg import load_json as _ldj, data_path as _dp, dir_path as _dirp, out_path as _op
SPECTRUM_FILE = _dp("parsed_spectrum.json.gz")
SM_FILE = _dp("sm_identification.json")
HY_FILE = _dp("hypercharge_identification.json")
ORBI_DIR = _dirp("catalogue/near_miss_couplings")
OUT_JSON = _op("phaseB_audit_regenerated.json")

MODELS = ["MSSM27", "MSSM49", "MSSM45", "MSSM61"]  # MSSM61 = validation case
U1_TOL = 1e-6
Y_TOL = 0.02


# --------------------------------------------------------------------------
# state extraction (fresh code; no import from prefilter.py)
# --------------------------------------------------------------------------

class St(object):
    __slots__ = ("label", "sector", "fp", "rep", "q")

    def __init__(self, label, e):
        self.label = label
        self.sector = tuple(e["sector"])
        self.fp = tuple(e["fixed_point"])
        self.rep = tuple(e["representation"])
        self.q = tuple(float(c) for c in e["u1_charges"])

    def ckey(self):
        return (self.rep, tuple(round(c, 6) for c in self.q), self.sector)


def left_states(model_data):
    out = []
    for label, entries in model_data["field_label_map"].items():
        for e in entries:
            if e["chirality"] == "l":
                out.append(St(label, e))
    return out


# --------------------------------------------------------------------------
# 1. label verification against fresh orbifolder output
# --------------------------------------------------------------------------

SUMMARY_RE = re.compile(
    r"^\s*(\d+)\s+\(([^)]+)\)_([lr])\s+U\(1\)\s*:\s*\(([^)]+)\)\s+((?:F_\d+\s*|-\s*)+)$")


def expand_labels(labels_s):
    """Expand orbifolder label lists with ranges: 'F_205 - F_207 F_223'
    -> [F_205, F_206, F_207, F_223]."""
    toks = labels_s.split()
    out = []
    i = 0
    while i < len(toks):
        if toks[i] == "-":
            lo = int(out[-1].split("_")[1])
            hi = int(toks[i + 1].split("_")[1])
            out.extend("F_%d" % n for n in range(lo + 1, hi + 1))
            i += 2
        else:
            out.append(toks[i])
            i += 1
    return out


def parse_frac(tok):
    tok = tok.strip()
    if "/" in tok:
        return float(Fraction(tok))
    return float(tok)


def verify_labels(model, model_data):
    """Compare fresh `print summary with labels` output against
    parsed_spectrum.json per label: rep tuple and all U(1) charges (both to
    1e-9). Only `_l` rows are compared (parsed `_l` entries are the physical
    left-chiral superfields; `_r` rows are the CPT mirror). Returns dict."""
    path = "%s/%s/out_step1_labels.txt" % (ORBI_DIR, model)
    fresh = {}
    n_lines = 0
    for line in open(path, encoding="utf-8", errors="replace"):
        m = SUMMARY_RE.match(line)
        if not m:
            continue
        mult, rep_s, chir, q_s, labels_s = m.groups()
        if chir != "l":
            continue
        n_lines += 1
        rep = tuple(int(x) for x in rep_s.split(","))
        q = tuple(parse_frac(x) for x in q_s.split(","))
        for lab in expand_labels(labels_s):
            fresh[lab] = (rep, q)
    parsed = {}
    for label, entries in model_data["field_label_map"].items():
        for e in entries:
            if e["chirality"] == "l":
                parsed[label] = (tuple(e["representation"]),
                                 tuple(float(c) for c in e["u1_charges"]))
    mism = []
    for lab, (rep, q) in fresh.items():
        if lab not in parsed:
            mism.append((lab, "missing in parsed_spectrum"))
            continue
        prep, pq = parsed[lab]
        if prep != rep or len(pq) != len(q) or \
                any(abs(a - b) > 1e-9 for a, b in zip(pq, q)):
            mism.append((lab, "rep/charge mismatch fresh=%s parsed=%s"
                         % ((rep, q), (prep, pq))))
    missing_fresh = sorted(set(parsed) - set(fresh),
                           key=lambda s: int(s.split("_")[1]))
    return {"n_fresh_l_labels": len(fresh), "n_parsed_l_labels": len(parsed),
            "n_summary_l_lines": n_lines,
            "n_mismatch": len(mism), "mismatches": mism[:10],
            "labels_missing_in_fresh": missing_fresh[:10],
            "pass": len(mism) == 0 and not missing_fresh}


# --------------------------------------------------------------------------
# invariance checks
# --------------------------------------------------------------------------

def pg3(a, b, c):
    return ((a.sector[0] + b.sector[0] + c.sector[0]) % 3 == 0 and
            (a.sector[1] + b.sector[1] + c.sector[1]) % 3 == 0)


def u13(a, b, c):
    return all(abs(x + y + z) < U1_TOL for x, y, z in zip(a.q, b.q, c.q))


def pg2(a, b):
    return ((a.sector[0] + b.sector[0]) % 3 == 0 and
            (a.sector[1] + b.sector[1]) % 3 == 0)


# --------------------------------------------------------------------------
# independent maximum matching (augmenting path, fresh implementation)
# --------------------------------------------------------------------------

def max_match(nA, nB, edges, banned_b=None):
    """Max bipartite matching size on A(0..nA-1) x B(0..nB-1); edges = list of
    (a, b); banned_b = B vertex excluded (to test forced-matched status)."""
    adj = defaultdict(list)
    for a, b in edges:
        if b != banned_b:
            adj[a].append(b)
    matchB = {}

    def aug(a, vis):
        for b in adj[a]:
            if b in vis:
                continue
            vis.add(b)
            if b not in matchB or aug(matchB[b], vis):
                matchB[b] = a
                return True
        return False

    n = 0
    for a in range(nA):
        if aug(a, set()):
            n += 1
    return n


def chirality_split(cands, antis):
    """Return (set of chiral candidate indices, matching diagnostics).
    A candidate is VECTOR-LIKE iff it is matched in EVERY maximum matching of
    the PG-allowed pairing graph (candidates x antis), i.e. removing it drops
    the maximum matching size. Mirrors the generous necessary-condition
    semantics of Phase A (untwisted-singlet-dressed bilinears only), but with
    an independent implementation."""
    edges = [(i, j) for j, c in enumerate(cands)
             for i, a in enumerate(antis) if pg2(c, a)]
    edges = [(a, b) for (a, b) in [(i, j) for (i, j) in edges]]
    nu = max_match(len(antis), len(cands), edges)
    chiral = set()
    for j in range(len(cands)):
        if max_match(len(antis), len(cands), edges, banned_b=j) == nu:
            chiral.add(j)
    return chiral, nu


# --------------------------------------------------------------------------
# role machinery (alpha-dependent, fresh code)
# --------------------------------------------------------------------------

def hid_singlet(s, su3, su2):
    return all(abs(d) == 1 for i, d in enumerate(s.rep) if i not in (su3, su2))


def Y_of(s, alpha):
    return sum(a * c for a, c in zip(alpha, s.q))


def match_states(states, su3, su2, alpha, c3w, c2w, yw):
    out = []
    for s in states:
        if not hid_singlet(s, su3, su2):
            continue
        if abs(s.rep[su2]) != c2w:
            continue
        c3 = s.rep[su3]
        if c3w == 1 and abs(c3) != 1:
            continue
        if c3w != 1 and c3 != c3w:
            continue
        if abs(Y_of(s, alpha) - yw) < Y_TOL:
            out.append(s)
    return out


def class_reps(states):
    """One representative per (rep, charges, sector) class + class size."""
    g = {}
    for s in states:
        g.setdefault(s.ckey(), []).append(s)
    return [(v[0], len(v)) for v in g.values()]


# --------------------------------------------------------------------------
# 2+3. alpha-free block enumerations
# --------------------------------------------------------------------------

def quark_block(states, su3, su2, alpha):
    """All class-level (s3,2) x (-s3,1) x (1,2) hidden-singlet trilinears
    passing PG + U(1)^n, both orientations; annotated with Y under alpha."""
    res = []
    singl = [s for s in states if hid_singlet(s, su3, su2)]
    doublets = [s for s in singl if abs(s.rep[su3]) == 1 and abs(s.rep[su2]) == 2]
    for sgn in (+1, -1):
        Qs = [s for s in singl if s.rep[su3] == sgn * 3 and abs(s.rep[su2]) == 2]
        Us = [s for s in singl if s.rep[su3] == -sgn * 3 and abs(s.rep[su2]) == 1]
        for q, _ in class_reps(Qs):
            for u, _ in class_reps(Us):
                for h, _ in class_reps(doublets):
                    if pg3(q, u, h) and u13(q, u, h):
                        res.append({
                            "orientation": sgn,
                            "labels": [q.label, u.label, h.label],
                            "sectors": [list(q.sector), list(u.sector),
                                        list(h.sector)],
                            "Y": [round(Y_of(x, alpha), 4) for x in (q, u, h)],
                        })
    return res


def lepton_block(states, su3, su2, alpha):
    """All class-level (1,2) x charged (1,1) x (1,2) hidden-singlet trilinears
    passing PG + U(1)^n (distinct doublet classes not required — flagged);
    annotated with Y."""
    res = []
    singl = [s for s in states if hid_singlet(s, su3, su2)]
    doublets = [s for s in singl if abs(s.rep[su3]) == 1 and abs(s.rep[su2]) == 2]
    su2sing = [s for s in singl if abs(s.rep[su3]) == 1 and abs(s.rep[su2]) == 1
               and any(abs(c) > 1e-9 for c in s.q)]
    dreps = class_reps(doublets)
    sreps = class_reps(su2sing)
    for i, (d1, _) in enumerate(dreps):
        for e, _ in sreps:
            for j, (d2, _) in enumerate(dreps):
                if j < i:
                    continue  # unordered doublet pair
                if pg3(d1, e, d2) and u13(d1, e, d2):
                    res.append({
                        "labels": [d1.label, e.label, d2.label],
                        "sectors": [list(d1.sector), list(e.sector),
                                    list(d2.sector)],
                        "Y": [round(Y_of(x, alpha), 4) for x in (d1, e, d2)],
                        "same_class": i == j,
                    })
    return res


# --------------------------------------------------------------------------
# 4. chirality dossier
# --------------------------------------------------------------------------

def dossier(states, su3, su2, alpha, c3w, c2w, yw, focus_label):
    """Chirality dossier for the role (c3w, c2w, yw): candidates, antis,
    PG-pairing structure, and forced-eaten status of every candidate class,
    with focus on focus_label."""
    cands = match_states(states, su3, su2, alpha, c3w, c2w, yw)
    a_c3 = -c3w if abs(c3w) == 3 else 1
    antis = match_states(states, su3, su2, alpha, a_c3, c2w, -yw)
    chiral_idx, nu = chirality_split(cands, antis)
    rows = []
    for j, c in enumerate(cands):
        partners = [a.label for a in antis if pg2(c, a)]
        rows.append({"label": c.label, "sector": list(c.sector),
                     "chiral": j in chiral_idx,
                     "pg_allowed_anti_partners": partners})
    return {"role": {"c3": c3w, "c2": c2w, "Y": yw},
            "n_candidates": len(cands), "n_antis": len(antis),
            "max_matching_size": nu,
            "anti_states": [{"label": a.label, "sector": list(a.sector)}
                            for a in antis],
            "candidates": rows,
            "focus": next((r for r in rows if r["label"] == focus_label), None)}


# --------------------------------------------------------------------------
# 5. triplication dossier
# --------------------------------------------------------------------------

def orbit3(fps):
    """True iff >=3 fixed-point tuples equal in all but one coordinate which
    takes 3 values."""
    fps = sorted(set(fps))
    if len(fps) < 3:
        return False
    n = len(fps[0])
    for i in range(n):
        g = defaultdict(set)
        for fp in fps:
            g[fp[:i] + fp[i + 1:]].add(fp[i])
        if any(len(v) >= 3 for v in g.values()):
            return True
    return False


def triplication_dossier(states, su3, su2, alpha, c3w, c2w, yw):
    """All twisted classes of the role shape: members, fixed-point orbit flag."""
    cands = match_states(states, su3, su2, alpha, c3w, c2w, yw)
    by_cls = defaultdict(list)
    for s in cands:
        if s.sector != (0, 0):
            by_cls[s.ckey()[:2] + (s.sector,)].append(s)
    out = []
    for key, members in sorted(by_cls.items(), key=lambda kv: kv[0][2]):
        out.append({"sector": list(key[2]),
                    "labels": sorted(m.label for m in members),
                    "n": len(members),
                    "has_orbit": orbit3([m.fp for m in members])})
    n_untwisted = sum(1 for s in cands if s.sector == (0, 0))
    return {"twisted_classes": out, "n_untwisted_candidates": n_untwisted}


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main():
    spectra = _ldj(SPECTRUM_FILE)
    sm = json.load(open(SM_FILE, encoding="utf-8", errors="replace"))
    hy = json.load(open(HY_FILE, encoding="utf-8", errors="replace"))
    report = {}

    for model in MODELS:
        md = spectra[model]
        su3, su2 = sm[model]["su3_pos"], sm[model]["su2_pos"]
        alpha = hy[model]["alpha"]
        states = left_states(md)
        rep = {"model": model, "su3_pos": su3, "su2_pos": su2,
               "n_left_chiral": len(states)}

        # 1. label verification (fresh orbifolder output; MSSM61 uses the
        #    output already on disk)
        if model == "MSSM61":
            rep["label_verification"] = {
                "note": "verification [ref] S2) "
                        "— already verified on disk; not re-run"}
        else:
            rep["label_verification"] = verify_labels(model, md)

        # 2+3. block enumerations
        rep["quark_block"] = quark_block(states, su3, su2, alpha)
        rep["lepton_block"] = lepton_block(states, su3, su2, alpha)

        report[model] = rep

    # ---- per-model failing-leg dossiers -----------------------------------
    # sigma conventions from prefilter_table.json: MSSM27 +1, MSSM49 +1,
    # MSSM45 -1, MSSM61 +1 (re-derived independently below where needed).

    # MSSM49: b_down leg. d^c role (sigma=+1): (-3,1)_{+1/3}; focus F_21.
    st49 = left_states(spectra["MSSM49"])
    a49 = hy["MSSM49"]["alpha"]
    report["MSSM49"]["dossier_dc"] = dossier(
        st49, 0, 1, a49, -3, 1, 1.0 / 3.0, "F_21")
    report["MSSM49"]["dossier_Q"] = dossier(
        st49, 0, 1, a49, 3, 2, 1.0 / 6.0, "F_80")

    # MSSM27: c leg on d^c. d^c role (sigma=+1): (-3,1)_{+1/3}.
    st27 = left_states(spectra["MSSM27"])
    a27 = hy["MSSM27"]["alpha"]
    report["MSSM27"]["dossier_dc"] = dossier(
        st27, 0, 1, a27, -3, 1, 1.0 / 3.0, "F_18")
    report["MSSM27"]["triplication_dc"] = triplication_dossier(
        st27, 0, 1, a27, -3, 1, 1.0 / 3.0)

    # MSSM45: b_lep leg (sigma=-1: L=(1,2)_{+1/2}, e^c=(1,1)_{-1}) and c leg
    # on u^c (u^c = (+3,1)_{+2/3} in sigma=-1 orientation).
    st45 = left_states(spectra["MSSM45"])
    a45 = hy["MSSM45"]["alpha"]
    report["MSSM45"]["dossier_ec"] = dossier(
        st45, 2, 3, a45, 1, 1, -1.0, None)
    report["MSSM45"]["triplication_uc"] = triplication_dossier(
        st45, 2, 3, a45, 3, 1, 2.0 / 3.0)
    report["MSSM45"]["dossier_uc"] = dossier(
        st45, 2, 3, a45, 3, 1, 2.0 / 3.0, "F_3")

    # ---- MSSM61 validation -------------------------------------------------
    # Up-type in the program-canonical orientation (sigma=+1 for MSSM61 per
    # prefilter_table.json): Y pattern (+1/6, -2/3, +1/2). Mirror-orientation
    # (sigma=-1) quark-block triples involving the vector-like anti-states
    # (F_2, F_3,...) are enumerated too but are not filter-(a) shapes.
    qb61 = report["MSSM61"]["quark_block"]
    up61 = [t for t in qb61 if t["orientation"] == 1
            and abs(t["Y"][1] + 2.0 / 3.0) < Y_TOL]
    v_ok = (len(up61) == 1 and set(up61[0]["labels"]) == {"F_13", "F_15", "F_14"})
    down61 = [t for t in qb61
              if set(t["labels"]) == {"F_157", "F_109", "F_4"}]
    lep61 = [t for t in report["MSSM61"]["lepton_block"]
             if set(t["labels"]) >= {"F_111", "F_158"}]
    report["MSSM61"]["validation"] = {
        "single_up_type_triple_is_U_sector": v_ok,
        "phase30_down_class_found": len(down61) > 0,
        "phase30_lepton_class_found": len(lep61) > 0,
    }
    assert v_ok, "VALIDATION FAIL: MSSM61 up-type quark-block != {F_13,F_15,F_14}"
    assert down61, "VALIDATION FAIL: MSSM61 down class F_157/F_109/F_4 not found"
    assert lep61, "VALIDATION FAIL: MSSM61 lepton class F_111/F_158 not found"

    json.dump(report, open(OUT_JSON, "w"), indent=1)

    # ---- stdout summary ----------------------------------------------------
    for model in MODELS:
        r = report[model]
        print("=" * 70)
        print(model, "  n_left_chiral =", r["n_left_chiral"])
        lv = r["label_verification"]
        print("  label check:", lv.get("pass", lv.get("note")),
              "" if "n_mismatch" not in lv else
              "(%d fresh labels, %d mismatches, missing_in_fresh=%s)"
              % (lv["n_fresh_l_labels"], lv["n_mismatch"],
                 lv["labels_missing_in_fresh"]))
        print("  quark-block trilinears (alpha-free, class level): %d"
              % len(r["quark_block"]))
        for t in r["quark_block"]:
            print("    s=%+d %s sect %s Y=%s" % (
                t["orientation"], t["labels"], t["sectors"], t["Y"]))
        print("  lepton-block trilinears: %d" % len(r["lepton_block"]))
        for t in r["lepton_block"][:12]:
            print("    %s sect %s Y=%s same_class=%s" % (
                t["labels"], t["sectors"], t["Y"], t["same_class"]))
    print("=" * 70)
    print("MSSM61 validation:", report["MSSM61"]["validation"])
    print("Saved:", OUT_JSON)


if __name__ == "__main__":
    main()
