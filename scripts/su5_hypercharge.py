"""
Reconstruct the hypercharge that the orbifolder itself assigns to MSSM61, by
re-running its construction (orbifolder-1.2.1/src/orbifolder/canalysemodel.cpp,
CAnalyseModel::SM_GetHypercharges, lines 2754-2975) offline over exact rationals.

What the tool does, read from the source:
  * it takes the simple roots of the observable SU(3)_c and SU(2)_L and looks for
    a fourth simple root among the 480 roots of E8 x E8 that completes them to an
    SU(5) -- the candidate must satisfy alpha4.alpha_SU2 = -1, alpha4.alpha_SU3 in
    {(-1,0),(0,-1)}, and be orthogonal to every simple root of the other factors;
  * hypercharge is then the unique direction orthogonal to the SU(3)_c and
    SU(2)_L simple roots, to all other factors' simple roots, and to the seven
    U(1)s orthogonal to that SU(5);
  * it is rescaled to  t_Y. t_Y = 5/6   (line 2924:
        TestHypercharge * sqrt((5.0/6.0)/(TestHypercharge.GetSqrTo(16))) ),
    the SU(5) normalisation, i.e. level k_Y = 2 t_Y.t_Y = 5/3;
  * and -- this is the point at issue in an external referee -- a candidate is
    REJECTED unless it is orthogonal to the anomalous U(1) direction (line 2963:
        if (orthogonal && AnomalousU1 && (fabs(U1DirectionA * Test) > prec))
            orthogonal = false; ).
    Green-Schwarz orthogonality is thus part of the catalogue's own selection
    criterion, not an extra condition imposed after the fact.

Here the gauge root system is rebuilt from the E8 x E8 root lattice by keeping
the roots annihilated by all eight U(1) generators t_m, the observable SU(3)_c
and SU(2)_L are identified by their action on the weights of a (1,1,3,2) field
read from the raw block, and the construction above is carried out exactly.

Run from this directory.
"""

import itertools
import re
from fractions import Fraction as F

from mssm61_parse import parse_raw, load_generators, load_alpha, dot, RAW, dim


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
    return [r + z for r in e8_roots()] + [z + r for r in e8_roots()]


WLINE = re.compile(
    r"^\s*\(([^)]*)\),\s*\(([^)]*)\),\s*\(\s*(-?\d+),\s*(-?\d+),\s*(-?\d+),"
    r"\s*(-?\d+)\)_([lr])\s+(b?F_\d+)\s*$")


def parse_weights():
    """label -> list of 16-component shifted left-moving weights."""
    out = {}
    for line in open(RAW, encoding="utf-8", errors="replace"):
        m = WLINE.match(line)
        if not m:
            continue
        p = [F(x.strip()) for x in m.group(1).split(",")] + \
            [F(x.strip()) for x in m.group(2).split(",")]
        assert len(p) == 16
        out.setdefault(m.group(8), []).append(p)
    return out


def components(roots):
    """Split a root system into irreducible components (non-orthogonality graph)."""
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
    """Pick a set of simple roots: positive roots w.r.t. a generic linear form."""
    import random
    random.seed(7)
    while True:
        w = [F(random.randint(1, 10 ** 6)) for _ in range(16)]
        if all(dot(w, r) != 0 for r in comp):
            break
    pos = [r for r in comp if dot(w, r) > 0]
    simple = []
    for r in pos:
        if not any(all(x == 0 for x in [a - b for a, b in zip(r, s)]) for s in simple):
            decomposable = any(
                all(c in [x for x in comp] for c in [])  # placeholder
                for _ in [0])
        # r is simple iff it is not the sum of two positive roots
        if not any([a - b for a, b in zip(r, p)] in pos for p in pos
                   if p != r):
            simple.append(r)
    return simple


def solve_in_span(t, gens):
    """Express t in the basis t_m (Gram diagonal) or return None."""
    tdt = [dot(g, g) for g in gens]
    beta = [dot(t, gens[m]) / tdt[m] for m in range(8)]
    rec = [sum(beta[m] * gens[m][i] for m in range(8)) for i in range(16)]
    return beta if rec == list(t) else None


def main():
    summary, detail = parse_raw()
    gens, tdt, k = load_generators()
    alpha, _ = load_alpha(k)
    L = [r for r in detail if r["chir"] == "l"]
    by = {r["label"]: r for r in L}
    W = parse_weights()
    print("weight lines parsed for %d labels" % len(W))

    roots = e8xe8_roots()
    gauge = [r for r in roots if all(dot(r, g) == 0 for g in gens)]
    print("E8xE8 roots: %d; roots annihilated by all eight t_m: %d"
          % (len(roots), len(gauge)))
    comps = components(gauge)
    print("irreducible components (rank, #roots):",
          [(len(simple_roots(c)), len(c)) for c in comps])

    # identify the colour SU(3) and the weak SU(2) by their action on F_13,
    # which the raw block lists as (1,1,3,2)
    wq = [tuple(p) for p in W["F_13"]]
    print("F_13 has %d weights (expect 3x2 = 6)" % len(wq))
    wset = set(wq)
    acting = []
    for idx, c in enumerate(comps):
        moves = any(tuple(a + b for a, b in zip(p, r)) in wset
                    for p in wq for r in c)
        acting.append(moves)
        print("  component %d (%d roots) acts on F_13 : %s" % (idx, len(c), moves))

    act = [comps[i] for i, m in enumerate(acting) if m]
    if len(act) != 2:
        print("  could not isolate SU(3)_c x SU(2)_L uniquely; abort")
        return
    su3c = max(act, key=len)
    su2l = min(act, key=len)
    sr3 = simple_roots(su3c)
    sr2 = simple_roots(su2l)
    print("  SU(3)_c: %d roots, %d simple; SU(2)_L: %d roots, %d simple"
          % (len(su3c), len(sr3), len(su2l), len(sr2)))
    other = [c for c in comps if c is not su3c and c is not su2l]
    sr_other = [s for c in other for s in simple_roots(c)]
    print("  hidden simple roots: %d" % len(sr_other))

    # fourth SU(5) simple root
    cands = []
    for a4 in roots:
        if any(dot(a4, s) != 0 for s in sr_other):
            continue
        if dot(a4, sr2[0]) != -1:
            continue
        d = [dot(a4, s) for s in sr3]
        if not ((d[0] == -1 and d[1] == 0) or (d[0] == 0 and d[1] == -1)):
            continue
        cands.append(a4)
    print("fourth-simple-root candidates: %d" % len(cands))

    found = []
    for a4 in cands:
        basis = sr3 + sr2 + [a4]
        # t_Y: in span(basis), orthogonal to sr3 + sr2
        # solve sum c_i basis_i with (sum c_i basis_i).s = 0 for s in sr3+sr2
        import fractions
        n = len(basis)
        M = [[dot(basis[i], s) for i in range(n)] for s in sr3 + sr2]
        from kernel_solve import solve_affine
        ok, part, ker = solve_affine(M, [F(0)] * len(M), n=n)
        if not ok or len(ker) != 1:
            continue
        c = ker[0]
        t = [sum(c[i] * basis[i][j] for i in range(n)) for j in range(16)]
        sq = dot(t, t)
        # rescale to t.t = 5/6 : requires (5/6)/sq to be a rational square
        ratio = F(5, 6) / sq
        num, den = ratio.numerator, ratio.denominator
        rn, rd = round(num ** 0.5), round(den ** 0.5)
        if rn * rn != num or rd * rd != den:
            continue
        s = F(rn, rd)
        tY = [s * x for x in t]
        assert dot(tY, tY) == F(5, 6)
        for sgn in (1, -1):
            tt = [sgn * x for x in tY]
            beta = solve_in_span(tt, gens)
            if beta is None:
                continue
            ys = {dot(by[l]["q"], beta) for l in ["F_13", "F_157", "F_172", "F_187"]}
            if ys != {F(1, 6)}:
                continue
            if beta not in [f[0] for f in found]:
                found.append((beta, tt, a4))
    print("\nSU(5)-normalised hypercharges that are gauge U(1)s and give"
          " Y(Q) = 1/6 : %d" % len(found))
    for beta, tt, a4 in found:
        print("\n  beta  =", [str(x) for x in beta])
        print("  t_Y   =", [str(x) for x in tt])
        print("  t_Y.t_Y = %s   k_Y = %s" % (dot(tt, tt), 2 * dot(tt, tt)))
        print("  t_Y.t_m =", [str(dot(tt, g)) for g in gens])
        trY = sum(dim(r["rep"]) * dot(r["q"], beta) for r in L)
        print("  Tr Y (dim-weighted, 258) =", trY,
              "  -> GS-orthogonal" if trY == 0 else "  -> ANOMALOUS")
        from collections import defaultdict
        st = defaultdict(set)
        for r in L:
            st[r["rep"]].add(dot(r["q"], beta))
        for rep in sorted(st, key=lambda x: (x[0] != 1 or x[1] != 1,)):
            print("     %-16s %s" % (str(rep),
                                     sorted(str(v) for v in st[rep])))


if __name__ == "__main__":
    main()
