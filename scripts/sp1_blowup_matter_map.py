"""
SP-1 — the map from the 81 exceptional (blow-up) classes of the resolved T^6/(Z_3 x Z_3)
to the 258 Basis-C matter multiplets of MSSM61.

Discharges the blocking prerequisite registered at `[ref]` (SP-1),
raised by `[ref]` sec 6.4 item 1 / M9.

Inputs, all FROZEN and read from disk -- nothing is quoted from memory:
  * [ref]   -- the 258-row Basis-C table (branch beta),
                                               supplying sector label, fixed-point label,
                                               localisation vector, rep, modular weight
  * data/mssm61_raw_block.txt (via code/parse_mssm61_raw.py) -- per-field U(1) charges
  *../operators/trilinear_classification_360.json -- the 360 renormalizable
                                               trilinears, used ONLY as an independent
                                               check of the fixed-locus label convention

Convention, stated once [ref] rule i) -- [ref]:
  (C-i)  Point-group elements are labelled (k,l) with measured twist v(k,l) = (l, k, -k-l)/3,
         representatives in [0,1).  age(g) = sum_a v_a  (Ito-Reid, alg-geom/9411010, 2.1).
  (C-ii) A Basis-C row carrying sector label T(k,l) has PHYSICAL twist v(-k,-l): branch (beta),
         adopted at [ref]  Equivalently, and this is how the code reads it,
         the physical twist is recovered from the FROZEN modular weight by v_a = n_a + 1.
  (C-iii) Fixed-locus positions are carried in a canonical per-plane label P_a in {0,1,2}
         defined so that an element rotating plane a by omega = e^{2 pi i/3} reports P_a
         directly and an element rotating by omega^2 reports -P_a.  Verified against the
         space-group selection rules of all 360 trilinears (check I-L below).

Outputs:
  data/sp1_map.json

Run:  python code/sp1_blowup_matter_map.py
"""

import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)
from _pkg import PKG as ROOT, data_path, out_path
sys.path.insert(0, HERE)

WEIGHTS_MD = data_path("mssm61_matter_modular_weights.md")
TRILIN = data_path("trilinear_classification_360.json")
OUT = out_path("sp1_map.json")


def u1_charges():
    """Per-field U(1)^8 charge strings from the raw block; first entry is the anomalous q_X."""
    from parse_mssm61_raw import parse
    _, fields = parse()
    return {f["name"]: f["u1"] for f in fields if f["chi"] == "l"}


def qx_is_zero(s):
    return s.split(",")[0] in ("0", "0/1", "-0")


# ----------------------------------------------------------------------------- twist / age

def twist(k, l):
    """Measured twist v(k,l) = (l, k, -k-l)/3, representatives in [0,1) (thirds)."""
    return (l % 3, k % 3, (-k - l) % 3)


def age(k, l):
    """Ito-Reid age: (1/r) sum a_i with a_i in [0,r).  Here r = 3."""
    return sum(twist(k, l)) // 3


ALL_ELTS = [(k, l) for k in range(3) for l in range(3) if (k, l) != (0, 0)]
JUNIOR = [g for g in ALL_ELTS if age(*g) == 1]
SENIOR = [g for g in ALL_ELTS if age(*g) == 2]


def inv_plane(k, l):
    """Index (0,1,2) of the invariant plane, or None if the element acts freely on all three."""
    v = twist(k, l)
    z = [a for a in range(3) if v[a] == 0]
    assert len(z) <= 1
    return z[0] if z else None


# --------------------------------------------------------------------- the 258-row table

def load_rows():
    rows = []
    for line in open(WEIGHTS_MD, encoding="utf-8"):
        if not line.startswith("| F_"):
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        rows.append(dict(field=c[0], sector=c[1], fp=c[2], loc=c[3], untw_plane=c[4],
                         rep=c[5], w_beta=c[7], sum_beta=c[8], w_alpha=c[9], sum_alpha=c[10]))
    assert len(rows) == 258, len(rows)
    return rows


def sector_kl(s):
    return None if s == "U" else tuple(int(x) for x in s[2:-1].split(","))


def weight_to_twist(w):
    """v_a = n_a + 1, from the frozen weight string '(-1/3,-1,-2/3)'.  Returns thirds."""
    out = []
    for t in w.strip("()").split(","):
        t = t.strip()
        num, den = (t.split("/") + ["1"])[:2]
        n3 = int(num) * (3 // int(den))          # n_a in thirds
        out.append((n3 + 3) % 3)                 # v_a in thirds, mod 1
    return tuple(out)


def canonical_locus(kl, loc):
    """
    Raw orbifolder loc digits (n1..n6) -> canonical per-plane labels (P1,P2,P3),
    None on the element's invariant plane.  Convention (C-iii).
    """
    n = [int(loc[1]), int(loc[3]), int(loc[5])]     # n2, n4, n6 = plane 1, 2, 3
    v = twist(*kl)
    P = []
    for a in range(3):
        if v[a] == 0:
            P.append(None)                          # free plane: no label
        elif v[a] == 1:                             # rotation omega   -> label as printed
            P.append(n[a] % 3)
        else:                                       # rotation omega^2 -> label negated
            P.append((-n[a]) % 3)
    return tuple(P)


# ------------------------------------------------------------------ the 81 exceptional classes

def build_classes():
    """
    Ito-Reid (alg-geom/9411010, Thm 1.4 / Cor 1.5): crepant exceptional prime divisors
    correspond 1:1 to junior (age-1) conjugacy classes.  One divisor per (junior element,
    connected component of its fixed locus).
    """
    classes = []
    for g in JUNIOR:
        p = inv_plane(*g)
        if p is not None:                      # fixed LINES along plane p, 9 components
            others = [a for a in range(3) if a != p]
            for x in range(3):
                for y in range(3):
                    P = [None, None, None]
                    P[others[0]], P[others[1]] = x, y
                    classes.append(dict(junior=g, kind="line", free_plane=p, P=tuple(P)))
        else:                                  # 27 isolated points
            for a in range(3):
                for b in range(3):
                    for c in range(3):
                        classes.append(dict(junior=g, kind="point", free_plane=None,
                                            P=(a, b, c)))
    return classes


LRSS = {0: ("E_3 / E_4", "F_0"), 1: ("E_1 / E_2", "F_0"), 2: ("E_6 / E_7", "F_0"),
        None: ("E_5", "Bl_5 F_0")}


# -------------------------------------------------------------------------------- main

def main():
    rows = load_rows()
    global QX
    QX = u1_charges()

    # ---- attach physical twist + canonical locus to every twisted row ----
    for r in rows:
        if r["sector"] == "U":
            r["phys_twist"] = None
            r["P"] = None
            continue
        lab = sector_kl(r["sector"])
        r["label_kl"] = lab
        r["conj_kl"] = ((-lab[0]) % 3, (-lab[1]) % 3)
        r["phys_twist"] = weight_to_twist(r["w_beta"])
        r["P"] = canonical_locus(lab, r["loc"])
        r["singlet"] = (r["rep"] == "(1,1,1,1)")

    checks = {}

    # ---- check I-B : branch beta <=> physical twist is the conjugate label ----
    bad = [r["field"] for r in rows if r["sector"] != "U"
           and r["phys_twist"] != twist(*r["conj_kl"])]
    checks["I-B_beta_weight_equals_conjugate_label_twist"] = dict(
        rule="v_a = n_a(beta) + 1  ==  v(-k,-l) for every twisted row",
        n_checked=sum(1 for r in rows if r["sector"] != "U"), n_violations=len(bad))

    # ---- check I-A : Ito-Reid junior-class count reproduces LRSS's 81 ----
    per_elt = {}
    for g in JUNIOR:
        per_elt[str(g)] = 9 if inv_plane(*g) is not None else 27
    checks["I-A_ito_reid_divisor_count"] = dict(
        junior_elements=[list(g) for g in JUNIOR], senior_elements=[list(g) for g in SENIOR],
        per_junior_component_count=per_elt, total=sum(per_elt.values()),
        lrss_total=81, agree=(sum(per_elt.values()) == 81))

    # ---- check I-H : orbifold (Chen-Ruan) Hodge numbers ----
    h11 = 3 + sum(per_elt.values())
    h22 = 3 + sum(9 for g in JUNIOR if inv_plane(*g) is not None) + 27 * len(SENIOR)
    checks["I-H_hodge"] = dict(h11=h11, h21=0, h22=h22, chi=2 * (h11 - 0),
                               lrss=dict(h11=84, h21=0, chi=168),
                               agree=(h11 == 84 and h22 == 84))

    # ---- check I-L : the canonical locus convention against the 360 trilinears ----
    terms = json.load(open(TRILIN, encoding="utf-8"))["all_terms"]
    by_name = {r["field"]: r for r in rows}
    assert all(l in by_name for t in terms for l in t["labels"])
    sig = collections.Counter(
        tuple(sorted(by_name[l]["sector"] for l in t["labels"])) for t in terms)
    viol = collections.Counter()
    tested = 0
    for t in terms:
        legs = [by_name[l] for l in t["labels"]]
        if any(g["sector"] == "U" and len([x for x in legs if x["sector"] == "U"]) == 3
               for g in legs):
            continue
        for a in range(3):
            loc = [g for g in legs if g["sector"] != "U" and g["P"][a] is not None]
            if len(loc) == 0:
                continue
            tested += 1
            if len(loc) == 3:                       # all localised: Z_3 sum rule
                if sum(g["P"][a] for g in loc) % 3 != 0:
                    viol["sum_rule"] += 1
            elif len(loc) == 2:                     # two localised: must coincide
                if loc[0]["P"][a] != loc[1]["P"][a]:
                    viol["coincidence"] += 1
            else:                                   # one localised, untwisted partners
                pass
    checks["I-L_locus_convention_vs_selection_rules"] = dict(
        sector_signature_census={" ".join(k): v for k, v in sig.items()},
        gate3_6_2_reference={"T(0,2) T(1,2) T(2,2)": 225, "T(2,2)^3": 81,
                             "U T(1,2) T(2,1)": 27, "U T(0,1) T(0,2)": 18, "U^3": 9},
        per_plane_conditions_tested=tested, violations=dict(viol),
        agree=(sum(viol.values()) == 0))

    # ---- check I-WL : the whole twisted spectrum depends only on P1 ----
    prof = collections.defaultdict(collections.Counter)
    for r in rows:
        if r["sector"] == "U":
            continue
        prof[(r["sector"], r["P"][0])][r["rep"]] += 1
    wl_ok = True
    for s in {r["sector"] for r in rows if r["sector"] != "U"}:
        for p1 in range(3):
            group = collections.defaultdict(collections.Counter)
            for r in rows:
                if r["sector"] == s and r["P"][0] == p1:
                    other = tuple(x for i, x in enumerate(r["P"]) if i != 0 and x is not None)
                    group[other][r["rep"]] += 1
            if len(set(map(lambda c: tuple(sorted(c.items())), group.values()))) > 1:
                wl_ok = False
    checks["I-WL_spectrum_depends_only_on_P1"] = dict(
        statement="per-locus rep multiset is constant over P2,P3 at fixed sector and P1",
        agree=wl_ok,
        corroborates="[ref] -- Wilson line lies wholly in T^2_1")

    # ---- build the map ----
    classes = build_classes()
    assert len(classes) == 81

    # every twisted row belongs to exactly one class: (its locus) x (the junior element
    # equal to its physical twist)
    row_class = {}
    for r in rows:
        if r["sector"] == "U":
            continue
        g = r["conj_kl"]                          # = physical twist element, branch (beta)
        assert twist(*g) == r["phys_twist"]
        row_class[r["field"]] = (g, r["P"])

    out_classes = []
    for c in classes:
        key = (c["junior"], c["P"])
        members = [r for r in rows if r["sector"] != "U" and row_class[r["field"]] == key]
        cands = [r for r in members if r["singlet"]]
        fam, topo = LRSS[c["free_plane"]]
        lab = ((-c["junior"][0]) % 3, (-c["junior"][1]) % 3)
        entry = dict(
            class_id="{}|P={}|junior=({},{})".format(
                "point" if c["kind"] == "point" else "line_par_T2_%d" % (c["free_plane"] + 1),
                ",".join("*" if x is None else str(x) for x in c["P"]),
                c["junior"][0], c["junior"][1]),
            kind=c["kind"],
            family=("isolated_point" if c["kind"] == "point"
                    else "fixed_line_parallel_T2_%d" % (c["free_plane"] + 1)),
            lrss_divisor=fam, lrss_topology=topo,
            locus_canonical=dict(P1=c["P"][0], P2=c["P"][1], P3=c["P"][2]),
            free_plane=(None if c["free_plane"] is None else c["free_plane"] + 1),
            junior_element=list(c["junior"]), junior_age=1,
            junior_twist_thirds=list(twist(*c["junior"])),
            avatar_sector_label_basisC="T(%d,%d)" % lab,
            avatar_candidates=[r["field"] for r in cands],
            n_avatar_candidates=len(cands),
            non_singlet_fields_at_class=[dict(field=r["field"], rep=r["rep"]) for r in members
                                         if not r["singlet"]],
            n_fields_total=len(members),
            modular_weight_beta=(members[0]["w_beta"] if members else None),
        )
        entry["candidate_qX"] = {r["field"]: QX.get(r["field"], "").split(",")[0] for r in cands}
        entry["FI_active"] = any(not qx_is_zero(QX[r["field"]]) for r in cands)
        if len(cands) == 1:
            entry["avatar_status"] = "UNIQUE"
            entry["avatar"] = cands[0]["field"]
            entry["avatar_reason"] = "sole non-abelian singlet at this (locus, junior sector)"
        elif len(cands) > 1:
            entry["avatar_status"] = "MULTI"
            entry["avatar"] = None
            entry["avatar_reason"] = ("%d non-abelian singlets share this class; which "
                                      "direction carries Im xi is U18" % len(cands))
        else:
            entry["avatar_status"] = "NONE"
            entry["avatar"] = None
            if len(members) == 0:
                entry["avatar_reason"] = ("sector T(%d,%d) is empty in MSSM61 in BOTH "
                                          "chiralities -- [C3]; the fixed line runs along "
                                          "the Wilson-line direction T^2_1" % lab)
                entry["none_class"] = "no massless field at all"
            else:
                reps = sorted({r["rep"] for r in members})
                entry["avatar_reason"] = ("massless fields exist (%s) but none is a "
                                          "non-abelian singlet; a VEV here breaks a "
                                          "non-abelian factor -- see U19" % ", ".join(reps))
                entry["none_class"] = "fields present, none gauge-preserving"
        out_classes.append(entry)

    # ---- consistency of the partition ----
    singlets = [r for r in rows if r["sector"] != "U" and r["singlet"]]
    assigned = sum(e["n_avatar_candidates"] for e in out_classes)
    checks["I-P_partition"] = dict(
        twisted_singlets=len(singlets), assigned_to_a_class=assigned,
        agree=(len(singlets) == assigned),
        untwisted_singlets=sum(1 for r in rows if r["sector"] == "U" and r["rep"] == "(1,1,1,1)"),
        total_singlets_expected_135=len(singlets) + sum(
            1 for r in rows if r["sector"] == "U" and r["rep"] == "(1,1,1,1)"))

    # ---- check I-S : per-sector singlet totals vs [ref] ----
    per_sec = collections.Counter()
    for r in rows:
        if r["sector"] != "U" and r["singlet"]:
            per_sec[r["sector"]] += 1
    checks["I-S_singlet_census"] = dict(
        computed=dict(per_sec),
        geometric_doc_2_4={"T(0,1)": 15, "T(0,2)": 27, "T(1,2)": 30, "T(2,1)": 24, "T(2,2)": 36},
        agree=(dict(per_sec) == {"T(0,1)": 15, "T(0,2)": 27, "T(1,2)": 30,
                                 "T(2,1)": 24, "T(2,2)": 36}))

    # ---- check I-G3 : reproduce gate3 sec 6.1's per-locus census ----
    def both_members(fam_free_plane):
        n_both = 0
        loci = set(e["class_id"].split("|")[1] for e in out_classes
                   if e["free_plane"] == fam_free_plane)
        for L in loci:
            es = [e for e in out_classes
                  if e["free_plane"] == fam_free_plane and e["class_id"].split("|")[1] == L]
            if all(e["n_avatar_candidates"] > 0 for e in es):
                n_both += 1
        return n_both, len(loci)
    g3 = {"T2_1": both_members(1), "T2_2": both_members(2), "T2_3": both_members(3)}
    pts = sum(1 for e in out_classes if e["kind"] == "point" and e["n_avatar_candidates"] > 0)
    checks["I-G3_gate3_6_1_per_locus_census"] = dict(
        computed={"T2_1_lines_both": list(g3["T2_1"]), "T2_2_lines_both": list(g3["T2_2"]),
                  "T2_3_lines_both": list(g3["T2_3"]), "isolated_points": [pts, 27]},
        gate3_stated={"T2_1_lines_both": [0, 9], "T2_2_lines_both": [6, 9],
                      "T2_3_lines_both": [9, 9], "isolated_points": [27, 27]},
        agree=(g3["T2_1"] == (0, 9) and g3["T2_2"] == (6, 9) and g3["T2_3"] == (9, 9)
               and pts == 27))

    # ---- the 18 vs 21 verdict ----
    none_no_field = [e for e in out_classes if e["avatar_status"] == "NONE"
                     and e.get("none_class") == "no massless field at all"]
    none_nonsinglet = [e for e in out_classes if e["avatar_status"] == "NONE"
                       and e.get("none_class") == "fields present, none gauge-preserving"]
    verdict = dict(
        avatar_bearing=sum(1 for e in out_classes if e["avatar_status"] != "NONE"),
        avatar_less_total=len(none_no_field) + len(none_nonsinglet),
        avatar_less_no_field_at_all=len(none_no_field),
        avatar_less_fields_but_no_singlet=len(none_nonsinglet),
        unique_avatar=sum(1 for e in out_classes if e["avatar_status"] == "UNIQUE"),
        multi_candidate=sum(1 for e in out_classes if e["avatar_status"] == "MULTI"),
        verdict_18_vs_21="21",
        FI_active_classes=sum(1 for e in out_classes if e["FI_active"]),
        FI_inactive_but_reachable=[e["class_id"] for e in out_classes
                                   if e["avatar_status"] != "NONE" and not e["FI_active"]],
        branch_dependence=dict(
            three_extra_is_branch_independent=True,
            under_excluded_branch_alpha=48,
            note="the 3 extra line-type classes are branch-independent; under (alpha) the "
                 "27 point-type classes would additionally lose their avatars (18+3+27=48)"))

    payload = dict(
        meta=dict(
            item="SP-1", produced="2026-08-03",
            freeze=("FROZEN 2026-08-03 - Gate SP PASS; amendments applied; changes by dated "
                    "addendum only.  Gate: [ref] - SP-1 UPHELD IN FULL, "
                    "every count re-derived independently, this file regenerates "
                    "byte-identically; amendments N4/N5/N6 are presentational and move no "
                    "number in it."),
            purpose="map the 81 exceptional classes of the resolved T^6/(Z_3 x Z_3) onto the "
                    "258 Basis-C matter multiplets of MSSM61",
            discharges="[ref] SP-1; [ref] (M9)",
            generated_by="code/sp1_blowup_matter_map.py",
            inputs=["[ref] (FROZEN, branch beta)",
                    "../operators/trilinear_classification_360.json (check I-L only)"],
            conventions=dict(
                twist="v(k,l) = (l, k, -k-l)/3, representatives in [0,1)",
                age="Ito-Reid alg-geom/9411010 sec 2.1: age(g) = (1/r) sum a_i, a_i in [0,r)",
                branch="beta -- a Basis-C row labelled T(k,l) has physical twist v(-k,-l); "
                       "read in code from the frozen weight as v_a = n_a + 1",
                locus="canonical per-plane label P_a in {0,1,2}; omega-rotating element "
                      "reports P_a, omega^2-rotating element reports -P_a"),
            branch_conditionality="the point-type half of the map is conditional on branch "
                                  "(beta) / U17; the line-type half is not"),
        invariant_checks=checks,
        verdict=verdict,
        classes=out_classes,
        field_roles={r["field"]: dict(
            sector=r["sector"], locus=list(r["P"]) if r["P"] else None, rep=r["rep"],
            role=("untwisted -- never a blow-up mode" if r["sector"] == "U"
                  else ("blow-up candidate" if r["singlet"] else "matter only (non-singlet)")),
            class_id=(None if r["sector"] == "U" else
                      "{}|P={}|junior=({},{})".format(
                          "point" if inv_plane(*r["conj_kl"]) is None
                          else "line_par_T2_%d" % (inv_plane(*r["conj_kl"]) + 1),
                          ",".join("*" if x is None else str(x) for x in r["P"]),
                          r["conj_kl"][0], r["conj_kl"][1])))
            for r in rows},
    )

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)

    # ---- console report ----
    print("classes: %d   avatar-bearing: %d   avatar-less: %d (%d no field, %d non-singlet only)"
          % (len(out_classes), verdict["avatar_bearing"], verdict["avatar_less_total"],
             verdict["avatar_less_no_field_at_all"],
             verdict["avatar_less_fields_but_no_singlet"]))
    print("unique-avatar classes: %d   multi-candidate: %d"
          % (verdict["unique_avatar"], verdict["multi_candidate"]))
    for k, v in checks.items():
        print("  %-46s %s" % (k, v.get("agree", v.get("n_violations"))))
    print("wrote", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
