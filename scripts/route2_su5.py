"""
ROUTE 2 (independent cross-check) of the hypercharge re-extraction.

Reproduces, offline and over exact rationals, the construction that
`CAnalyseModel::SM_GetHypercharges` (orbifolder-1.2.1,
src/orbifolder/canalysemodel.cpp lines 2754-2975) performs internally, for
EVERY model of the 77-model catalogue.  This is the per-model generalisation of
scripts/su5_hypercharge.py, which was written for MSSM61
only.

What the tool does, read from its source (quoted in
[ref] S6):
  * the unbroken non-abelian gauge algebra is the set of E8 x E8 roots
    annihilated by all the U(1) generators t_m;
  * hypercharge completes the observable SU(3)_c x SU(2)_L simple roots to an
    SU(5) by a fourth simple root a4 with  a4. alpha_SU(2) = -1,
    a4. alpha_SU(3) in {(-1,0), (0,-1)}, and a4 orthogonal to every simple root
    of every other factor;
  * t_Y is the unique direction in the SU(5) Cartan orthogonal to the SU(3)_c
    and SU(2)_L simple roots, rescaled to  t_Y. t_Y = 5/6  (line 2924), i.e.
    k_Y = 5/3;
  * a candidate is REJECTED unless it is orthogonal to the anomalous U(1)
    (line 2963) -- Green-Schwarz orthogonality is the catalogue's own criterion.

INDEPENDENCE.  This route never reads the tool's printed `Hypercharge
generator`.  It does not even presuppose WHICH factor is colour: every ordered
pair (rank-2 component of 6 roots, rank-1 component of 2 roots) is tried, the
component-to-rep-position dictionary is built from the weight lattice (which
component moves the weights of which field), and the surviving candidates are
reported.  The comparison against route 1 is made afterwards, by
route_compare.py.

Inputs: orbifolder/data/orbifolder_raw_output.txt (weights, reps, U(1) charges)
        data/orbifolder_output/<MODEL>/out_hyper.txt (the printed t_m ONLY --
        the U(1) BASIS in which the catalogue's charges q_m are expressed; the
        basis is independently re-verified here against the weight lattice,
        check B0 below, so a mis-print would be caught).

Usage:  python scripts/route2_su5.py [MODEL...]
Writes: data/route2_hypercharge.json
"""

import itertools
import json
import os
import sys
from fractions import Fraction as F

from exact_linalg import dot, solve_affine
from parse_catalog import parse_catalog, dim
from route1_extract import parse_out

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _pkg import PKG as ROOT, dir_path, out_path
OUTDIR = dir_path("catalogue/orbifolder_output")
OUTJSON = out_path("route2_hypercharge.json")


def e8_roots():
    R = []
    for i in range(8):
        for j in range(i + 1, 8):
            for si in (1, -1):
                for sj in (1, -1):
                    v = [F(0)] * 8
                    v[i], v[j] = F(si), F(sj)
                    R.append(v)
    for signs in itertools.product((1, -1), repeat=8):
        if signs.count(-1) % 2 == 0:
            R.append([F(s, 2) for s in signs])
    assert len(R) == 240
    return R


def e8xe8_roots():
    z = [F(0)] * 8
    e8 = e8_roots()
    return [r + z for r in e8] + [z + r for r in e8]


ROOTS = e8xe8_roots()


def components(roots):
    """Irreducible components of a root system (non-orthogonality graph)."""
    n = len(roots)
    seen, comps = set(), []
    for i in range(n):
        if i in seen:
            continue
        stack, comp = [i], []
        seen.add(i)
        while stack:
            a = stack.pop()
            comp.append(a)
            for b in range(n):
                if b not in seen and dot(roots[a], roots[b]) != 0:
                    seen.add(b)
                    stack.append(b)
        comps.append([roots[i] for i in comp])
    return comps


def simple_roots(comp):
    """Simple roots: positive roots that are not sums of two positive roots."""
    w = [F(1000003) ** 0 for _ in range(16)]           # placeholder, replaced below
    # deterministic generic linear form: strictly increasing weights, perturbed
    for shift in range(200):
        w = [F(7 ** (i + 1) + shift * (i + 1) + 1) for i in range(16)]
        if all(dot(w, r) != 0 for r in comp):
            break
    pos = [r for r in comp if dot(w, r) > 0]
    posset = {tuple(r) for r in pos}
    simple = []
    for r in pos:
        if not any(tuple(a - b for a, b in zip(r, p)) in posset
                   for p in pos if p is not r):
            simple.append(r)
    return simple


def acts_on(comp, weights):
    """Does any root of `comp` map a weight of the multiplet to another weight?"""
    wset = {tuple(p) for p in weights}
    for p in weights:
        for r in comp:
            if tuple(a + b for a, b in zip(p, r)) in wset:
                return True
    return False


def derive_generators(cat_rec):
    """Solve  p. t_m = q_m  exactly from the weight lattice.

    Returns (gens, kernel_dim) where `gens` is a particular exact solution -- the
    unique one orthogonal to the span-complement is not needed here, only the
    fact that a solution exists and that it reproduces every charge.  Used as an
    independent check (B0) on the printed generators.
    """
    qof = {f["label"]: f["q"] for f in cat_rec["fields"]}
    rows, rhs = [], []
    for lab, ws in cat_rec["weights"].items():
        if lab in qof:
            for p in ws:
                rows.append(p)
                rhs.append(qof[lab])
    n_u1 = cat_rec["n_u1"]
    gens, kerdim = [], None
    for m in range(n_u1):
        ok, part, ker = solve_affine(rows, [r[m] for r in rhs], n=16)
        if not ok:
            return None, None
        gens.append(part)
        kerdim = len(ker)
    return gens, kerdim


def su5_candidates(gens, cat_rec, verbose=False):
    """All SU(5)-normalised hypercharge candidates, over every (SU(3), SU(2)) pair."""
    gauge = [r for r in ROOTS if all(dot(r, g) == 0 for g in gens)]
    comps = components(gauge)
    sr = [simple_roots(c) for c in comps]
    ranks = [len(s) for s in sr]

    # component -> rep-vector position, from the weight lattice: a component is
    # the i-th gauge factor iff its roots move the weights of fields whose only
    # non-trivial rep entry is the i-th.
    pos_of = {}
    labrep = {f["label"]: f["rep"] for f in cat_rec["fields"]}
    for ci, c in enumerate(comps):
        hits = set()
        for lab, ws in cat_rec["weights"].items():
            rep = labrep.get(lab)
            if rep is None:
                continue
            nontrivial = [i for i, d in enumerate(rep) if abs(d) != 1]
            if len(nontrivial) != 1:
                continue
            if acts_on(c, ws):
                hits.add(nontrivial[0])
        if len(hits) == 1:
            pos_of[ci] = hits.pop()

    su3s = [i for i, c in enumerate(comps) if ranks[i] == 2 and len(c) == 6]
    su2s = [i for i, c in enumerate(comps) if ranks[i] == 1 and len(c) == 2]

    summary = [s for s in cat_rec["summary"] if s["chir"] == "l"]
    n_u1 = cat_rec["n_u1"]
    trQ = [sum(F(s["mult"] * dim(s["rep"])) * s["q"][m] for s in summary)
           for m in range(n_u1)]
    anom = [m for m in range(n_u1) if trQ[m] != 0]

    out = []
    for i3 in su3s:
        for i2 in su2s:
            if i3 == i2 or i3 not in pos_of or i2 not in pos_of:
                continue
            p3, p2 = pos_of[i3], pos_of[i2]
            if p3 == p2:
                continue
            sr3, sr2 = sr[i3], sr[i2]
            sr_other = [s for k in range(len(comps)) if k not in (i3, i2)
                        for s in sr[k]]
            # the quark-doublet rows of THIS pair, taken from the SUMMARY block
            # (which is entirely left-chiral; the DETAIL block mixes a field with
            # its CPT partner and would make the global sign undecidable).
            qrows = [s for s in summary
                     if abs(s["rep"][p3]) == 3 and abs(s["rep"][p2]) == 2
                     and all(abs(d) == 1 for k, d in enumerate(s["rep"])
                             if k not in (p3, p2))]
            if not qrows:
                continue
            for a4 in ROOTS:
                # a4 must complete SU(3) x SU(2) to an A4 (SU(5)) Dynkin chain:
                # orthogonal to every other factor, attached to the SU(2) node
                # and to exactly ONE end of the SU(3) chain.  The conditions are
                # taken modulo the sign of each simple root, because the simple
                # systems of the two factors are chosen independently here while
                # the tool chooses them together; t_Y depends only on
                # span(sr3 u sr2 u {a4}) and on orthogonality to sr3, sr2, all of
                # which are sign-blind.
                if any(dot(a4, s) != 0 for s in sr_other):
                    continue
                if abs(dot(a4, sr2[0])) != 1:
                    continue
                d = [abs(dot(a4, s)) for s in sr3]
                if sorted(d) != [0, 1]:
                    continue
                basis = sr3 + sr2 + [a4]
                n = len(basis)
                M = [[dot(basis[k], s) for k in range(n)] for s in sr3 + sr2]
                ok, part, ker = solve_affine(M, [F(0)] * len(M), n=n)
                if not ok or len(ker) != 1:
                    continue
                cvec = ker[0]
                t = [sum(cvec[k] * basis[k][j] for k in range(n)) for j in range(16)]
                sq = dot(t, t)
                if sq == 0:
                    continue
                ratio = F(5, 6) / sq
                rn = round(ratio.numerator ** 0.5)
                rd = round(ratio.denominator ** 0.5)
                if rn * rn != ratio.numerator or rd * rd != ratio.denominator:
                    continue
                tY0 = [F(rn, rd) * x for x in t]
                assert dot(tY0, tY0) == F(5, 6)
                for sgn in (1, -1):
                    tY = [sgn * x for x in tY0]
                    # must be an unbroken U(1): in span{t_m}
                    A = [[dot(gens[m], gens[p]) for m in range(n_u1)]
                         for p in range(n_u1)]
                    b = [dot(tY, gens[p]) for p in range(n_u1)]
                    ok2, al, _ = solve_affine(A, b, n=n_u1)
                    if not ok2:
                        continue
                    if [sum(al[m] * gens[m][j] for m in range(n_u1))
                            for j in range(16)] != tY:
                        continue
                    # a colour doublet must be a genuine quark doublet,
                    # |Y| = 1/6 (canalysemodel.cpp:3023).  BOTH global
                    # orientations are kept -- Y -> -Y together with 3 <-> 3bar
                    # is a relabelling, not a different embedding (referee-5 S5)
                    # -- and the pair is collapsed by `sign_class` below.
                    ys = {dot(al, s["q"]) for s in qrows}
                    if not ({F(1, 6), F(-1, 6)} & ys):
                        continue
                    trY = sum(F(s["mult"] * dim(s["rep"])) * dot(al, s["q"])
                              for s in summary)
                    rec = dict(t_Y=[str(x) for x in tY],
                               alpha=[str(x) for x in al],
                               colour_component=i3, weak_component=i2,
                               rep_pos=(p3, p2), Tr_Y=str(trY),
                               gs_orthogonal=all(dot(tY, gens[m]) == 0
                                                 for m in anom))
                    if rec not in out:
                        out.append(rec)
    return out, dict(n_gauge_roots=len(gauge), ranks=ranks,
                     n_components=len(comps),
                     pos_of={str(k): v for k, v in pos_of.items()},
                     su3_components=su3s, su2_components=su2s,
                     anomalous_u1_indices=[m + 1 for m in anom])


def main(models=None):
    cat = parse_catalog()
    if models is None:
        models = [m for m in sorted(os.listdir(OUTDIR), key=lambda s: (len(s), s))
                  if os.path.exists(os.path.join(OUTDIR, m, "out_hyper.txt"))
                  and os.path.getsize(os.path.join(OUTDIR, m, "out_hyper.txt")) > 0]
    prev = {}
    if os.path.exists(OUTJSON):
        prev = json.load(open(OUTJSON, encoding="utf-8", errors="replace"))
    for M in models:
        if M in prev and prev[M].get("status") not in (None, "ERROR"):
            print("SKIP %s (done)" % M)
            continue
        tool = parse_out(os.path.join(OUTDIR, M, "out_hyper.txt"))
        c = cat[M]
        rec = {"model": M, "status": None, "notes": []}
        gens_printed = tool["gens"]
        if len(gens_printed) != c["n_u1"]:
            rec["status"] = "ERROR_generator_count"
            rec["notes"].append("printed %d generators for %d U(1)s"
                                % (len(gens_printed), c["n_u1"]))
            prev[M] = rec
            continue
        # B0 : the printed generators reproduce every catalogue charge exactly
        qof = {f["label"]: f["q"] for f in c["fields"]}
        bad = 0
        tot = 0
        for lab, ws in c["weights"].items():
            if lab not in qof:
                continue
            for p in ws:
                tot += 1
                if [dot(p, g) for g in gens_printed] != list(qof[lab]):
                    bad += 1
        rec["B0_printed_generators_reproduce_charges"] = (bad == 0 and tot > 0)
        rec["B0_counts"] = [tot, bad]
        cands, diag = su5_candidates(gens_printed, c)
        rec["diagnostics"] = diag
        rec["candidates"] = cands
        rec["n_candidates"] = len(cands)
        gs = [k for k in cands if k["gs_orthogonal"]]
        rec["n_gs_orthogonal"] = len(gs)
        rec["gs_orthogonal"] = gs
        # distinct GS-orthogonal embeddings modulo the global sign Y -> -Y
        classes = set()
        for g in gs:
            a = [F(x) for x in g["alpha"]]
            lead = next((x for x in a if x != 0), F(1))
            if lead < 0:
                a = [-x for x in a]
            classes.add(tuple(str(x) for x in a))
        rec["n_gs_orthogonal_up_to_sign"] = len(classes)
        rec["status"] = "OK" if gs else ("NO_GS_CANDIDATE" if cands
                                         else "NO_SU5_CANDIDATE")
        print("%-9s cands=%d gs=%d (%d up to sign) %s" % (M, len(cands), len(gs), rec["n_gs_orthogonal_up_to_sign"], rec["status"]))
        prev[M] = rec
        json.dump(prev, open(OUTJSON, "w"), indent=1, sort_keys=True)
    json.dump(prev, open(OUTJSON, "w"), indent=1, sort_keys=True)
    print("written:", OUTJSON)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
