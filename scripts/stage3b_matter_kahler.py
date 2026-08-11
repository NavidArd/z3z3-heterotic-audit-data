"""
Stage 3B (this project) -- matter Kaehler sector: per-field modular weights for MSSM61.

Parses the frozen raw orbifolder block (data/mssm61_raw_block.txt) into a
per-field record carrying:

    field name, sector (k,l), orbifolder fixed-point label T#, the 6-integer
    space-group localisation vector, gauge rep, chirality tag, right-mover
    weights (shifted, q+v), oscillator number N, and the local gamma_i phases.

From that it computes, under the STANDARD weight rule W1 (Ibaenez-Lued,
NPB 382 (1992) 305, n_a = eta_a - 1) evaluated on the CPT representative
[ref] amendment A10 + [ref] addendum), the per-plane
modular weights n_I^(a) and Z_I = prod_a (2 Im T_a)^{n_I^(a)} in Convention M.

The W2 legacy fold (n_a = -fold(eta_a)) is computed alongside as the superseded
alternative.

Conventions consumed (frozen, not re-derived here):
  - twist v(k,l) = (l, k, -k-l)/3               [ref]
  - invariant plane 1 <=> l=0; 2 <=> k=0; 3 <=> k+l=0 (mod 3)      ibid.
  - Convention M: Z_I = prod_a [-i(T_a - Tbar_a)]^{n_I^(a)} = prod_a (2 Im T_a)^{n}
                                                  [ref]
  - isotropic modular-canonical Im T = 2.005212  [ref] (F7)

No downstream/derived file is read as input.
"""

import os
import re
import json
from collections import defaultdict, Counter
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)
from _pkg import data_path, out_path
RAW = data_path("mssm61_raw_block.txt")

SECTOR_RE = re.compile(
    r"^\s*\((\d+),\s*(\d+)\)\s+twisted Sector\s+\((\d+),\s*(\d+)\)\s*\((.*?)\)"
)
UNTW_RE = re.compile(r"^\s*untwisted Sector")
LABEL_RE = re.compile(r"^\s*label:\s*(\S+)")
FIELD_RE = re.compile(
    r"^\s*(\d+)\s*\(\s*(-?\d+),\s*(-?\d+),\s*(-?\d+),\s*(-?\d+)\)_(l|r)\s+"
    r"U\(1\)\s*:\s*\((.*?)\)\s+(F_\d+)\s*$"
)
RM_RE = re.compile(r"^\s*right-mover:\s*N = ([0-9.]+),\s*#\(weights\) = (\d+)")
WEIGHT_RE = re.compile(r"^\s*\(([-0-9/,\s]+)\)\s*$")
GAMMA_RE = re.compile(r"^\s*gamma_(\d+)\s*=\s*(-?[0-9.]+)")


def _frac(tok):
    tok = tok.strip()
    return Fraction(tok) if tok else Fraction(0)


def parse_blocks():
    """Parse the raw block into one record per printed field entry."""
    lines = open(RAW, encoding="utf-8", errors="replace").read().splitlines()
    # skip the summary listing: start at the first "=====" divider
    start = next(i for i, L in enumerate(lines)
                 if L.startswith("/MSSM61/spectrum> ====="))
    blocks = []
    cur = None
    mode = None          # None | 'rm'
    rm_left = 0
    for L in lines[start:]:
        if UNTW_RE.search(L) or SECTOR_RE.search(L):
            m = SECTOR_RE.search(L)
            cur = {
                "sector": (int(m.group(1)), int(m.group(2))) if m else (0, 0),
                "loc": tuple(int(x) for x in m.group(5).split(",")) if m else None,
                "label": None, "fields": [], "rm": [], "N": None, "gamma": {},
            }
            blocks.append(cur)
            mode = None
            continue
        if cur is None:
            continue
        ml = LABEL_RE.match(L)
        if ml:
            cur["label"] = ml.group(1)
            continue
        mf = FIELD_RE.match(L)
        if mf:
            cur["fields"].append({
                "mult": int(mf.group(1)),
                "rep": [int(mf.group(k)) for k in (2, 3, 4, 5)],
                "chi": mf.group(6),
                "u1": mf.group(7).replace(" ", ""),
                "name": mf.group(8),
            })
            mode = None
            continue
        mr = RM_RE.match(L)
        if mr:
            cur["N"] = float(mr.group(1))
            rm_left = int(mr.group(2))
            mode = "rm"
            continue
        mg = GAMMA_RE.match(L)
        if mg:
            cur["gamma"][int(mg.group(1))] = float(mg.group(2))
            mode = None
            continue
        if mode == "rm" and rm_left > 0:
            mw = WEIGHT_RE.match(L)
            if mw and "," in mw.group(1):
                cur["rm"].append(tuple(_frac(t) for t in mw.group(1).split(",")))
                rm_left -= 1
                continue
            mode = None
    return blocks


# ---------------------------------------------------------------- twist data
def twist(k, l):
    """v(k,l) = (l, k, -k-l)/3, representatives in [0,1)."""
    return tuple(Fraction((c % 3), 3) for c in (l, k, -k - l))


def inv_planes(k, l):
    """planes with eta_a = 0."""
    return [a for a, e in enumerate(twist(k, l)) if e == 0]


# --------------------------------------------------------------- branch (M5a)
# [ref] [ref], FINDING B3-1, blocking; sec 5.3) removed
# the lexicographic tie-break that used to live here.  The retired code was:
#
#     def cpt_rep(k, l):
#...
#         sa, sb = sum(twist(*a)), sum(twist(*b))
#         if sa == sb:                   # both 1 -> either works, take canonical
#             return min(a, b)           # <-- NO PHYSICS CONTENT
#         return a if sa < sb else b
#
# `min(a, b)` fired on all three N=2 pairs -- {T(0,1),T(0,2)}, {T(1,2),T(2,1)},
# {T(1,0),T(2,0)} -- because both members of each have sum_a eta_a = 1.  It handed
# T(0,2) the weight vector of T(0,1), T(2,1) that of T(1,2), and T(2,0) that of
# T(1,0), i.e. it assigned ONE weight vector to TWO sectors hosting different
# physical fields, and the emitted data file recorded that lexicographic choice as
# physics on 93 of 258 rows.  It is replaced by an explicit branch parameter.
#
# The open question (U17, restated) is the map from orbifolder's `_l` sector label
# to the CFT twist that fixes the weight.  Two self-consistent readings exist:
#
#   branch "alpha"  -- the weight follows the sector's OWN label.
#                      EXCLUDED: the populated label T(2,2) then gets
#                      n = (-1/3,-1/3,-1/3), sum = -1, failing checks I3 and I4.
#   branch "beta"   -- the weight follows the CONJUGATE label (-k,-l).
#                      ADOPTED ([ref] sec 5.3): every POPULATED Basis-C label then
#                      returns sum_a n_a = -2, T(2,2) included.  The only label for
#                      which beta returns -1 is T(1,1), which has zero `_l` entries.
#
# [ref] explicitly does NOT rule that beta is settled (sec 9, first bullet): U1
# (the equation-level Ibanez-Lust reading) remains open, and a third possibility --
# that the `_l` label is physical and the T(2,2) case is resolved some other way --
# is not excluded.  What is ruled is that the tie-break may not stand.  Both branch
# vectors are therefore emitted per field, with the adopted branch tagged.
BRANCH_DEFAULT = "beta"


def conj_sector(k, l):
    """The CPT-conjugate sector label (-k, -l) mod 3."""
    return ((-k) % 3, (-l) % 3)


def weight_sector(k, l, branch=BRANCH_DEFAULT):
    """The sector whose twist fixes the modular weight of a field that orbifolder
    lists under label (k, l), under the named branch.  No tie-break, no fall-through."""
    if (k, l) == (0, 0):
        return (0, 0)
    if branch == "beta":
        return conj_sector(k, l)
    if branch == "alpha":
        return (k, l)
    raise ValueError(f"unknown branch {branch!r}: expected 'alpha' or 'beta'")


def w1_weights(k, l, branch=BRANCH_DEFAULT):
    """W1 (Ibaenez-Luest): n_a = eta_a - 1, per plane, on the branch-selected sector."""
    kk, ll = weight_sector(k, l, branch)
    return tuple(e - 1 for e in twist(kk, ll))


# ------------------------------------------------------- W4 (U1 RESOLVED, 2026-08-03)
# [ref] [ref], PASS) closed U1.  The adopted rule is W4,
# derived in [ref] and published at equation level as
# Ibanez-Lust NPB 382 (1992) 305 = arXiv:hep-th/9202046, eqs. (2.25)/(2.26)/(2.30):
#
#     n^i = -(1 - theta^i)  for theta^i != 0        (IL 2.26, first line)
#     n^i =  0              for theta^i  = 0        (IL 2.26, second line)   <-- the fix
#     untwisted: n^i = -delta^i_j                   (IL 2.25)
#
# W4 differs from W1 in EXACTLY ONE CLAUSE: W1 assigned n_a = -1 on a plane the
# sector leaves fixed (eta_a = 0).  That clause DOES NOT APPEAR IN IBANEZ-LUST.
# The branch question (U17, alpha vs beta) is untouched -- W4 is applied on the
# same branch-selected sector as W1, and both branch vectors are emitted.
def w4_weights(k, l, branch=BRANCH_DEFAULT):
    """W4 (adopted, U1 CLOSED): n_a = eta_a - 1 on a TWISTED plane, 0 on a plane the
    sector leaves FIXED, per plane, on the branch-selected sector."""
    kk, ll = weight_sector(k, l, branch)
    return tuple((e - 1) if e != 0 else Fraction(0) for e in twist(kk, ll))


def _fold(x):
    return min(x, 1 - x)


def w2_weights(k, l):
    """W2 (legacy fold): n_a = -fold(eta_a), fold(x) = min(x, 1-x)."""
    return tuple(-_fold(e) for e in twist(k, l))


def untwisted_w1(plane):
    """Untwisted matter: n_a = -1 in the plane of descent, 0 elsewhere.
    [ref](3); [ref]"""
    return tuple(Fraction(-1) if a == plane else Fraction(0) for a in range(3))


def untwisted_plane_from_rm(rm):
    """Plane of descent of an untwisted matter multiplet, read from the printed
    right-mover weights.

    SLOT ORDER (established below by an invariant check, not assumed): orbifolder
    prints q_sh = (q_4d; q_1, q_2, q_3), i.e. the 4d helicity FIRST and the three
    complex planes in slots 1,2,3.  Check: T(0,1)'s printed boson weight
    (0, -2/3, 0, -1/3) minus the untwisted reference (0,0,0,-1) is
    (0, -2/3, 0, +2/3) == (0, 1/3, 0, -1/3) mod 1, whose plane part (1/3, 0, -1/3)
    is exactly the frozen v(0,1) = (1,0,-1)/3 of stage1 sec 6.1.  Reading the slots
    the other way round does not reproduce it.

    The integral weight in each block is the boson; it carries +-1 in exactly one
    plane slot for untwisted matter (the internal polarisation A_a)."""
    for w in rm:
        if any(x.denominator != 1 for x in w):
            continue                                    # spinor (fermion) weight
        nz = [a for a in (1, 2, 3) if w[a] != 0]
        if len(nz) == 1 and abs(w[nz[0]]) == 1:
            return nz[0] - 1                            # -> plane index 0,1,2
    return None


T_R = {1: Fraction(0), 3: Fraction(1, 2), 4: Fraction(1, 2), 6: Fraction(1), 2: Fraction(1, 2)}


def main():
    blocks = parse_blocks()
    print(f"blocks parsed: {len(blocks)}")
    nfield = sum(len(b["fields"]) for b in blocks)
    chi = Counter(f["chi"] for b in blocks for f in b["fields"])
    print(f"field entries: {nfield}   chirality: {dict(chi)}")
    osc = Counter(b["N"] for b in blocks)
    print(f"oscillator numbers across blocks: {dict(osc)}")

    # sector census (left-chiral only = Basis C)
    sec = Counter()
    for b in blocks:
        for f in b["fields"]:
            if f["chi"] == "l":
                sec[b["sector"]] += f["mult"]
    print("Basis-C multiplet count per sector:",
          {str(k): v for k, v in sorted(sec.items())})
    print("total Basis-C multiplets:", sum(sec.values()))

    # untwisted plane-of-descent
    print("\n--- untwisted blocks: right-mover weights and plane of descent ---")
    ud = Counter()
    for b in blocks:
        if b["sector"] != (0, 0):
            continue
        p = untwisted_plane_from_rm(b["rm"])
        names = [f["name"] for f in b["fields"] if f["chi"] == "l"]
        ud[p] += len(names)
        print(f"  {str(b['rm']):70s} plane={p}  fields={names}")
    print("untwisted plane histogram (left-chiral):", dict(ud))

    # weight table per sector
    print("\n--- W1 / W2 weights per sector ---")
    for (k, l) in [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]:
        if (k, l) == (0, 0):
            continue
        e = twist(k, l)
        print(f"  T({k},{l})  eta={tuple(str(x) for x in e)}  "
              f"inv={inv_planes(k,l)}  wsec(beta)={weight_sector(k,l,'beta')}  "
              f"W1 n={tuple(str(x) for x in w1_weights(k,l))} (sum {sum(w1_weights(k,l))})  "
              f"W2 n={tuple(str(x) for x in w2_weights(k,l))} (sum {sum(w2_weights(k,l))})")

    # fixed-point localisation: how many distinct loci per sector, and the
    # gamma-phase spread (the Wilson-line question, U11)
    print("\n--- fixed-point loci and gamma phases per sector (U11 input) ---")
    for s in sorted({b["sector"] for b in blocks}):
        bl = [b for b in blocks if b["sector"] == s]
        loci = sorted({b["loc"] for b in bl if b["loc"] is not None})
        labels = sorted({b["label"] for b in bl})
        gam = sorted({tuple(sorted(b["gamma"].items())) for b in bl})
        print(f"  sector {s}: {len(labels)} labels, {len(loci)} distinct loc vectors, "
              f"{len(gam)} distinct gamma tuples")

    # ---- U11: how the Wilson line partitions the fixed points of each sector.
    # ---- Two fields are in one "generation orbit" iff they carry identical
    # ---- gauge quantum numbers (4 non-abelian reps + all 8 U(1) charges) and
    # ---- sit in the same twisted sector at DIFFERENT fixed points.
    print("\n--- U11: fixed-point orbit structure per sector ---")
    for s in sorted({b["sector"] for b in blocks}):
        if s == (0, 0):
            continue
        bl = [b for b in blocks if b["sector"] == s]
        loci = sorted({b["loc"] for b in bl})
        print(f"  sector {s}: {len(loci)} fixed loci; loc vectors: {loci}")
        orb = defaultdict(list)
        for b in bl:
            for f in b["fields"]:
                orb[(tuple(f["rep"]), f["u1"])].append((b["label"], b["loc"]))
        sizes = Counter(len(v) for v in orb.values())
        print(f"    {len(orb)} distinct gauge-charge types; orbit-size histogram: {dict(sizes)}")
        shown = 0
        for k, v in sorted(orb.items(), key=lambda kv: (-len(kv[1]), str(kv[0]))):
            if shown < 3:
                print(f"      rep {k[0]} -> {len(v)} copies at "
                      f"{[x[0] for x in v]}  loci {[x[1] for x in v]}")
                shown += 1
        nloc = len({loc for _, loc in sum(orb.values(), [])})
        print(f"    fixed loci actually populated: {nloc}")

    # ---- multiplicity / degeneracy structure: which fields share ALL gauge
    # ---- quantum numbers, and are they at the same fixed point?
    print("\n--- degeneracy structure (off-diagonal-Z input) ---")
    same_locus = Counter()    # (sector, loc, rep, u1) -> n fields
    same_sector = Counter()   # (sector, rep, u1)      -> n fields
    recs = []
    for b in blocks:
        for f in b["fields"]:
            r = dict(f)
            r["sector"] = b["sector"]
            r["label"] = b["label"]
            r["loc"] = b["loc"]
            r["N"] = b["N"]
            r["rm"] = b["rm"]
            recs.append(r)
            key = (b["sector"], b["loc"], tuple(f["rep"]), f["u1"])
            same_locus[key] += f["mult"]
            same_sector[(b["sector"], tuple(f["rep"]), f["u1"])] += f["mult"]
    print("  fields (entries):", len(recs),
          " total multiplicity:", sum(r["mult"] for r in recs))
    dl = Counter(v for v in same_locus.values())
    ds = Counter(v for v in same_sector.values())
    print("  same (sector, fixed point, rep, all 8 U(1)) multiplet-count histogram:", dict(dl))
    print("  same (sector, rep, all 8 U(1)) i.e. ignoring fixed point       :", dict(ds))
    print("  -> off-diagonal-permitted pairs (same locus, identical charges):",
          sum(n * (n - 1) // 2 for n in same_locus.values()))
    for k, v in sorted(same_locus.items(), key=lambda kv: -kv[1])[:12]:
        if v > 1:
            print(f"     sector {k[0]} loc {k[1]} rep {k[2]}  n={v}")

    return blocks, recs


# ------------------------------------------------------------------ invariants
def invariant_checks(blocks):
    """Known-invariant checks BEFORE any weight is used [ref](i))."""
    ok = []

    # I1 -- slot order of the printed right-mover weight.  Recover v(k,l) from
    #       the printed integral weight of every twisted block and compare with
    #       the frozen v(k,l) = (l, k, -k-l)/3.
    ref = (Fraction(0), Fraction(0), Fraction(0), Fraction(-1))   # untwisted boson
    bad = []
    seen = set()
    for b in blocks:
        if b["sector"] == (0, 0):
            continue
        k, l = b["sector"]
        got = None
        for w in b["rm"]:
            d = tuple((w[i] - ref[i]) % 1 for i in range(4))
            cand = (d[1], d[2], d[3])
            if cand == twist(k, l):
                got = cand
                break
        seen.add((k, l))
        if got is None:
            bad.append((b["sector"], b["label"], b["rm"]))
    ok.append(("I1 slot order (q_4d; q_1,q_2,q_3) reproduces v(k,l)=(l,k,-k-l)/3 "
               f"in every twisted block, {len(seen)} sectors", not bad))
    if bad:
        print("   I1 failures:", bad[:3])

    # I2 -- oscillator numbers: leading weight assignment applies uniformly
    ok.append(("I2 every block has right-mover N = 0 (no oscillator shift)",
               all(b["N"] == 0.0 for b in blocks)))

    # I3 -- W1 returns -2/3 per plane for the fully twisted Z3 sector (the T^2/Z3
    #       ground-state weight verified by against
    #       Baur-Nilles-Ramos-Sanchez-Trautner-Vaudrevange).
    #
    #       RESTATED at [ref] (M5).  The check must be run on the label that is
    #       POPULATED in Basis C.  Orbifolder puts all 63 `_l` entries of the
    #       {T(1,1), T(2,2)} pair under T(2,2) and all 63 `_r` under T(1,1)
    #       (stage1 amendment A8), so T(2,2) is the physical label and the check
    #       belongs on it.  This is exactly the discriminator between the branches:
    #       beta passes it, alpha fails it.
    ok.append(("I3 W1(2,2) = (-2/3,-2/3,-2/3) on the populated Basis-C label",
               w1_weights(2, 2) == (Fraction(-2, 3),) * 3))
    ok.append(("I3b alpha EXCLUDED by I3: W1(2,2) under branch alpha has Sum n = -1",
               sum(w1_weights(2, 2, "alpha")) == -1))

    # I4 -- sum rule: Sum_a n_a = -2 for every POPULATED twisted label, -1 for
    #       untwisted [ref] W1 row as amended by A10).
    #       RESTATED at [ref] (M5): quantified over the labels that carry `_l`
    #       fields, not over all 8 formal sector labels.  Under beta the only label
    #       returning -1 is T(1,1), which has zero `_l` entries; under alpha it is
    #       T(2,2), which has 63.
    populated = sorted({b["sector"] for b in blocks
                        if b["sector"] != (0, 0) and b["fields"]})
    tw = all(sum(w1_weights(k, l)) == -2 for (k, l) in populated)
    ok.append((f"I4 Sum_a n_a = -2 for every populated twisted label under W1/beta "
               f"({len(populated)} labels: {populated})", tw))
    ok.append(("I4c branch alpha fails I4 on the populated labels (EXCLUDED)",
               not all(sum(w1_weights(k, l, "alpha")) == -2 for (k, l) in populated)))
    # I4d -- [ref] M5(d): the branch correction moves NO isotropic number.  Checked
    #        with teeth, against the RETIRED tie-break rule re-implemented here as a
    #        reference only: Sum_a n_a must be identical field by field.  (Z_I at
    #        isotropic Im T depends on the weight vector only through Sum_a n_a.)
    def _retired_tiebreak_weights(k, l):
        a, b = (k, l), conj_sector(k, l)
        sa, sb = sum(twist(*a)), sum(twist(*b))
        rep = min(a, b) if sa == sb else (a if sa < sb else b)
        return tuple(e - 1 for e in twist(*rep))

    ok.append(("I4d no isotropic number moves: Sum_a n_a identical under branch beta "
               "and under the retired min(a,b) tie-break, on every populated label",
               all(sum(w1_weights(k, l)) == sum(_retired_tiebreak_weights(k, l))
                   for (k, l) in populated)))
    # I4e -- and the per-plane vectors DO move, on exactly the labels [ref] names.
    moved = [(k, l) for (k, l) in populated
             if w1_weights(k, l) != _retired_tiebreak_weights(k, l)]
    ok.append((f"I4e per-plane vectors move on exactly T(0,1) and T(1,2) "
               f"(got {moved})", sorted(moved) == [(0, 1), (1, 2)]))
    ok.append(("I4b Sum_a n_a = -1 for untwisted (any plane of descent)",
               all(sum(untwisted_w1(p)) == -1 for p in range(3))))

    # I5 -- reproduce the frozen Stage-1b K_f table at Im T = 2.005212
    #      RESTATED at [ref] (M5): quantified over the POPULATED labels, as I4 is.
    ImT = 2.005212
    kf = {(k, l): (2 * ImT) ** float(sum(w1_weights(k, l))) for (k, l) in populated}
    kfU = (2 * ImT) ** float(sum(untwisted_w1(0)))
    ok.append(("I5 K_f(twisted, W1) = 0.062176 and K_f(U) = 0.249350 "
               "[ref]",
               all(abs(v - 0.062176) < 1e-6 for v in kf.values())
               and abs(kfU - 0.249350) < 1e-6))

    # I6 -- Basis-C multiplet count and per-sector census vs frozen Stage 1
    frozen = {(0, 0): 15, (0, 1): 33, (0, 2): 48, (1, 2): 54, (2, 1): 45, (2, 2): 63}
    sec = Counter()
    for b in blocks:
        for f in b["fields"]:
            sec[b["sector"]] += f["mult"]
    ok.append(("I6 per-sector Basis-C census matches stage1 sec 6.3 (33/48/54/45/63 + U=15)",
               dict(sec) == frozen))

    # ---------------- ADDENDUM 2026-08-03 (post-[ref]): the W4 checks ----------------
    # I7 -- W4 leaves the N=1 sector alone.  T(2,2) has no fixed plane, so no clause fires.
    ok.append(("I7 W4(2,2) = (-2/3,-2/3,-2/3), Sum n = -2 -- the N=1 sector is UNTOUCHED "
               "by W4 (no fixed plane, so the corrected clause never fires)",
               w4_weights(2, 2) == w1_weights(2, 2)
               and sum(w4_weights(2, 2)) == -2))
    # I8 -- the restated I4 = IL (2.30), run over the POPULATED labels.
    #      Sum_a n = -2 for an N=1 sector, -1 for an N=2 sector, -1 for untwisted.
    #      This is the invariant the OLD I4 got wrong by assuming the disputed clause.
    n1_labels = [(k, l) for (k, l) in populated if not inv_planes(k, l)]
    n2_labels = [(k, l) for (k, l) in populated if inv_planes(k, l)]
    ok.append((f"I8 restated I4 = Ibanez-Lust eq. (2.30) under W4/beta: Sum_a n = -2 for the "
               f"N=1 label(s) {n1_labels}, -1 for the N=2 labels {n2_labels}, -1 untwisted",
               all(sum(w4_weights(k, l)) == -2 for (k, l) in n1_labels)
               and all(sum(w4_weights(k, l)) == -1 for (k, l) in n2_labels)
               and all(sum(untwisted_w1(p)) == -1 for p in range(3))))
    # I9 -- W4 is branch-INDEPENDENT on the N=2 labels at the level of Sum_a n.
    #      (The 180-mover set and its K_f are therefore immune to U17; only T(2,2) is not.)
    ok.append(("I9 W4 robustness: Sum_a n is branch-independent on EVERY N=2 label "
               "(alpha and beta permute the per-plane entries, not their sum); only the "
               "N=1 pair {T(1,1), T(2,2)} is branch-sensitive",
               all(sum(w4_weights(k, l, "alpha")) == sum(w4_weights(k, l, "beta"))
                   for (k, l) in n2_labels)
               and sum(w4_weights(2, 2, "alpha")) != sum(w4_weights(2, 2, "beta"))))
    # I10 -- the K_f values the addendum quotes, at the modular-canonical isotropic point.
    kf4 = {(k, l): (2 * ImT) ** float(sum(w4_weights(k, l))) for (k, l) in populated}
    ok.append(("I10 K_f under W4 at 2 Im T = 4.010424: the four populated N=2 labels read "
               "0.249350 (moved from 0.062176); T(2,2) reads 0.062176; U reads 0.249350",
               all(abs(kf4[kl] - 0.249350) < 1e-6 for kl in n2_labels)
               and all(abs(kf4[kl] - 0.062176) < 1e-6 for kl in n1_labels)
               and abs(kfU - 0.249350) < 1e-6))

    print("\n--- invariant checks ---")
    for name, res in ok:
        print(f"  [{'PASS' if res else 'FAIL'}] {name}")
    return all(r for _, r in ok)


PREAMBLE = """<!-- generated by code/stage3b_matter_kahler.py -- do not hand-edit -->

# MSSM61 per-field modular weights (Basis C, 258 multiplets)

> **FROZEN 2026-08-03 -- [ref](two rounds); M1-M9 + F-1/F-2 applied. Changes henceforth only
> by dated addendum after gate review.**
> **ADDENDUM 2026-08-03 -- [ref]; `U1` CLOSED; addendum A-4 applied (M3-corrected). The
> ADOPTED column is now `W4`; `W1 (beta)` is SUPERSEDED and kept printed. See the post-[ref]
> section below before consuming ANY column.**
> *(This file is machine-generated; the stamp is emitted from `PREAMBLE` in the generating script so
> that it survives regeneration. Regenerating must reproduce this file byte for byte.)*

**Regenerated 2026-08-03 under the [ref] M5 correction, and under F-2 (`U14` -> `U17`). Read this
header before consuming a per-plane vector.**

## The branch flag, and the tie-break this file no longer records as physics

An earlier version of this file carried **one** definite W1 vector per field with no branch flag.
On 93 of its 258 rows that vector was set by a **lexicographic tie-break** inside
`code/stage3b_matter_kahler.py::cpt_rep`:

```python
    if sa == sb:                       # both 1 -> either works, take canonical
        return min(a, b)
```

`min(a, b)` has **no physics content**. It fired on all three N=2 pairs -- `{T(0,1), T(0,2)}`,
`{T(1,2), T(2,1)}`, `{T(1,0), T(2,0)}` -- because both members of each satisfy `Sum_a eta_a = 1`,
and it therefore assigned **one** weight vector to **two** sectors hosting **different** physical
fields. `[ref]` sec 5.2 (FINDING B3-1, blocking) ruled that the tie-break may not
stand. It has been removed from the code and replaced by an explicit `branch` parameter, and this
file now emits **both** candidate vectors per field.

The open question, restated (**U17**): the map from orbifolder's `_l` sector label to the CFT twist
that fixes the weight.

| branch | rule | verdict |
|---|---|---|
| **alpha** | the weight follows the sector's **own** label | **EXCLUDED** -- the populated label `T(2,2)` then gets `n = (-1/3,-1/3,-1/3)`, `Sum n = -1`, failing invariant checks I3 and I4 |
| **beta** | the weight follows the **conjugate** label `(-k,-l)` | **ADOPTED** (`[ref]` sec 5.3) -- every **populated** Basis-C label returns `Sum_a n_a = -2`, `T(2,2)` included. The only label for which beta returns `-1` is `T(1,1)`, which has **zero** `_l` entries |

`[ref]` sec 9 does **not** rule that beta is settled: U1 (the equation-level Ibanez-Lust
reading) is open, and a third possibility -- that the `_l` label is physical and the `T(2,2)` case is
resolved some other way -- is not excluded. What is ruled is that the tie-break may not stand.

**Adopted branch for the `W1 (beta)` column: beta.** The `W1 (alpha)` column is carried alongside so
no consumer inherits a silent choice.

## No isotropic number moves

`Sum_a n_I^(a)` is **identical** field by field under beta and under the retired tie-break -- checked
with teeth (invariant check **I4d**, which re-implements the retired rule as a reference). Since
`Z_I` at isotropic `Im T_a` depends on the weight vector **only** through `Sum_a n_a`, the frozen
Stage-1b `K_f` table, the bimodal-collapse arithmetic and the K-dressing MC are **untouched** by this
correction. What moves is the **per-plane** split on 87 rows -- `T(0,1)`'s 33 and `T(1,2)`'s 54
(invariant check **I4e**) -- i.e. every **anisotropic** `Z_I` in those two sectors.

## Column key

`W1 (beta)` = adopted; `W1 (alpha)` = the excluded alternative, carried for audit;
`W2` = the legacy fold `n_a = -fold(eta_a)`, superseded, carried for traceability only
(`[ref]` sec 2.2). Untwisted rows are branch-independent by construction.

---

# ADDENDUM 2026-08-03 (post-[ref]) -- **`W4` is the ADOPTED rule; `U1` CLOSED**

**Regenerated 2026-08-03 under addendum A-4 of `[ref]`, applied with the
amended text of `[ref]` sec 9 after [ref](M1-M4 applied).** Dated and
append-only per `[ref]` sec 8.6; every superseded column and sentence above is kept in place.

## The adopted rule is now `W4`, not `W1 (beta)`

```
    n_I^(a)  =  v_a - 1     if the field is twisted in plane a, physical twist v_a in (0,1)
             =  -1          if it is untwisted matter DESCENDING from plane a
             =   0          otherwise -- a BULK state of plane a: untwisted matter descending
                             from another plane, OR a twisted sector that leaves T^2_a FIXED
```

`W4` differs from `W1` in **exactly one clause**: `W1` assigned `n_a = -1` on a plane the sector
leaves fixed (`eta_a = 0`); `W4` assigns **`0`**. **That `W1` clause does not appear in
Ibanez-Lust at all.** `W4` is **IL eq. (2.26) clause for clause**, with the untwisted line **IL
(2.25)** and the overall-weight invariant **IL (2.30)** -- `arXiv:hep-th/9202046`, NPB 382 (1992)
305, sec 2, read in the body at equation level by [ref]. `U1`'s work order ("settle at equation
level from the Ibanez-Lust body") is **DISCHARGED as literally written**.

## The branch question is UNTOUCHED -- and beta is now anchored three ways

`W4` is applied on the **same branch-selected sector** as `W1`, so `U17` is neither reopened nor
resolved by this column. Branch **beta** stays adopted, on three mutually independent legs:
(1) frozen invariant check **I3** on the populated label `T(2,2)`; (2) the **ansatz-free** closure
solve, which pins `T(2,2) = (-2/3,-2/3,-2/3)` from the 1068 surviving-slot equations **alone** --
alpha would give `-1/3`, so alpha is excluded with no ansatz whatsoever; (3) **IL's own convention**
`Sum_i theta^i = 1` on the physical twist, which forbids the populated label `T(2,2)`
(`Sum_a eta_a = 2`) from being IL's `theta`, forcing the conjugate `(1/3,1/3,1/3)` = beta.

**Robustness:** for all six N=2 labels `Sum_a n = -1` under **both** branches -- the branches permute
the per-plane entries but not their sum. Only the N=1 pair `{T(1,1), T(2,2)}` is branch-sensitive.
So the 180-row mover set below and its `K_f` are **immune to `U17`**; only `T(2,2)`'s `K_f` depends
on beta.

## ISOTROPIC NUMBERS DO MOVE -- 180 of 258. Do NOT conflate this with the [ref] M5(d) statement

**180 rows change `Sum_a n`** (`-2 -> -1`, the four populated N=2 labels `T(0,1)` 33, `T(0,2)` 48,
`T(1,2)` 54, `T(2,1)` 45). **The same 180 rows are the only rows in which any per-plane entry
changes** -- each N=2 sector changes exactly one entry, its fixed plane, `-1 -> 0`. **`T(2,2)` (63)
and `U` (15) are unchanged in every entry.**

*(The prescribed addendum text said "180 rows change `Sum_a n`, **243** change at least one per-plane
entry". **That was wrong and is corrected to 180** -- [ref] **M3**. `243 = 258 - 15` counts the
non-untwisted rows, which is not the quantity described. The per-plane mover set EQUALS the
`Sum_a n` mover set. Both counts are asserted by invariant checks **I7a/I7b** in the generator, which
fail the build if either is not 180.)*

The **"No isotropic number moves"** heading above is [ref] **M5(d)**, and it was **true of that
correction** -- the retired `min(a,b)` tie-break moved 87 per-plane vectors and no isotropic number.
**It is NOT true of `W4`.** The two are independent changes to the same table.

`K_f` at the modular-canonical isotropic point `2 Im T = 4.010424`: the 180 movers go
**`0.062176 -> 0.249350`**; `T(2,2)`'s 63 stay at `0.062176`; the 15 untwisted stay at `0.249350`.
The bimodal collapse **survives** with a **third** partition, `{N=1 sectors} | {U + N=2 sectors}`,
base `(2 Im T)^{-1}`.

## Column key, updated

`W4` = **ADOPTED** (branch beta), the rule every consumer must use.
`W1 (beta)` = **SUPERSEDED**, kept printed so the change is auditable row by row.
`W1 (alpha)` = the branch-excluded alternative under the superseded rule, carried for audit.
`W2` = the legacy fold, superseded, traceability only.
Untwisted rows are branch-independent and `W4`-identical to `W1` by construction.

"""


def emit_table(blocks, path):
    """Full 258-row Basis-C per-field modular-weight table.

    Emits BOTH branch vectors per field plus an explicit branch tag ([ref] M5(a)):
    no consumer of this file can inherit a silent branch choice."""
    def _retired(k, l):
        """The retired min(a,b) tie-break, re-implemented as an audit reference only."""
        a, b_ = (k, l), conj_sector(k, l)
        sa, sb = sum(twist(*a)), sum(twist(*b_))
        rep = min(a, b_) if sa == sb else (a if sa < sb else b_)
        return tuple(e - 1 for e in twist(*rep))

    rows, nchanged = [], 0
    for b in blocks:
        if not b["fields"]:
            continue
        if b["sector"] == (0, 0):
            p = untwisted_plane_from_rm(b["rm"])
            nb = untwisted_w1(p)
            na = nb                      # untwisted: branch-independent
            n2 = nb                      # both weight rules agree on the untwisted sector
            n4 = nb                      # W4's untwisted line = IL (2.25) = W1's: -1 on descent
            loc = "-"
            plane = f"P{p+1}"
            tag = "n/a"
        else:
            nb = w1_weights(*b["sector"], branch="beta")
            na = w1_weights(*b["sector"], branch="alpha")
            n2 = w2_weights(*b["sector"])
            n4 = w4_weights(*b["sector"], branch="beta")
            loc = "".join(str(x) for x in b["loc"])
            plane = "-"
            tag = "beta" if nb != na else "beta=alpha"
            if nb != _retired(*b["sector"]):
                nchanged += sum(f["mult"] for f in b["fields"])
        for f in b["fields"]:
            rows.append((
                f["name"], f"T({b['sector'][0]},{b['sector'][1]})" if b["sector"] != (0, 0) else "U",
                b["label"], loc, plane,
                "(" + ",".join(str(x) for x in f["rep"]) + ")",
                tag,
                "(" + ",".join(str(x) for x in n4) + ")", str(sum(n4)),
                "(" + ",".join(str(x) for x in nb) + ")", str(sum(nb)),
                "(" + ",".join(str(x) for x in na) + ")", str(sum(na)),
                "(" + ",".join(str(x) for x in n2) + ")", str(sum(n2)),
            ))
    rows.sort(key=lambda r: int(r[0].split("_")[1]))
    hdr = ("| field | sector | fp label | loc (n1..n6) | untw. plane | rep "
           "(SU4,SU3h,SU3c,SU2) | branch | **W4 (ADOPTED) n_I^(a)** | Sum | "
           "W1 (beta) SUPERSEDED n_I^(a) | Sum | "
           "W1 (alpha) n_I^(a) | Sum | W2 n_I^(a) | Sum |")
    ncol = 15
    # --- A-4 / M3 mover counts, asserted before emission ([ref] M3) ---------
    n_perplane_movers = sum(1 for r in rows if r[7] != r[9])     # W4 vector != W1(beta) vector
    n_sum_movers = sum(1 for r in rows if r[8] != r[10])         # Sum W4     != Sum W1(beta)
    assert n_perplane_movers == 180, (
        f"I7a FAILED: per-plane movers = {n_perplane_movers}, expected 180")
    assert n_sum_movers == 180, (
        f"I7b FAILED: Sum_a n movers = {n_sum_movers}, expected 180")
    assert n_perplane_movers == n_sum_movers, "I7c FAILED: mover sets differ"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(PREAMBLE)
        fh.write(hdr + "\n|" + "---|" * ncol + "\n")
        for r in rows:
            fh.write("| " + " | ".join(r) + " |\n")
        fh.write(f"\nrows: {len(rows)}\n")
        nsens = sum(1 for r in rows if r[9] != r[11])
        fh.write(f"\nbranch-sensitive rows (W1 beta != W1 alpha): {nsens} "
                 f"-- all 243 twisted rows; the 15 untwisted are branch-independent\n")
        fh.write(f"rows whose adopted W1 vector CHANGED against the retired "
                 f"min(a,b) tie-break: {nchanged} (T(0,1): 33, T(1,2): 54)\n")
        fh.write("rows whose Sum_a n_I^(a) changed under the [ref] M5 correction: 0 "
                 "-- no isotropic number moved THERE\n")
        fh.write(f"\n-- ADDENDUM 2026-08-03 (post-[ref]), rule W4 vs the superseded W1 (beta) --\n")
        fh.write(f"rows whose Sum_a n_I^(a) changes under W4: {n_sum_movers} "
                 f"-- I7b PASS (the four populated N=2 labels: T(0,1) 33, T(0,2) 48, "
                 f"T(1,2) 54, T(2,1) 45)\n")
        fh.write(f"rows in which ANY per-plane entry changes under W4: {n_perplane_movers} "
                 f"-- I7a PASS; IDENTICAL to the Sum_a n mover set (I7c PASS). "
                 f"T(2,2) (63) and U (15) unchanged in every entry.\n")
        fh.write("[ref] M3: the prescribed header count 243 was WRONG; it is 180.\n")
        fh.write("K_f at 2 Im T = 4.010424: the 180 movers go 0.062176 -> 0.249350; "
                 "T(2,2) stays 0.062176; U stays 0.249350.\n")
    print(f"\nwrote {len(rows)} rows to {path}  "
          f"({nsens} branch-sensitive; {nchanged} changed vs the retired tie-break; "
          f"{n_sum_movers} W4 isotropic movers)")
    return rows


if __name__ == "__main__":
    blocks, recs = main()
    all_ok = invariant_checks(blocks)
    print("\nALL INVARIANT CHECKS PASS" if all_ok else "\n*** INVARIANT CHECK FAILURE ***")
    emit_table(blocks, out_path("mssm61_matter_modular_weights.md"))
