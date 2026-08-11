"""
Tier-B search: the Standard Model singlets are left FREE.

Paper 13 v3 Appendix C asserts that the structure (1,1,1,1) carries only
Y in {-1, 0, +1}.  That is a property of the printed alpha, not a requirement on
a hypercharge embedding: a heterotic orbifold model may perfectly well contain
Standard Model singlets of exotic hypercharge, provided they are vectorlike.
Tier A (assignment_search.py) imposed the appendix list on the singlets too and
found 16 admissible embeddings, of which exactly one sign pair is Green-Schwarz
orthogonal.  This script drops the singlet condition and constrains only the
structures whose Standard Model hypercharge is forced by the non-Abelian
quantum numbers:

    (1,1, 3,2), (1,1,-3,2)   Y in {+1/6, -1/6}
    (1,1, 3,1), (1,1,-3,1)   Y in {+2/3, -2/3, +1/3, -1/3}
    (1,1, 1,2)               Y in {+1/2, -1/2}

Every resulting embedding is then scored on

  * Green-Schwarz orthogonality  (beta_1 = 0, i.e. t_Y. t_1 = 0, Tr Y = 0);
  * the full anomaly set Tr Y, Tr Y^3, Tr Y T(G)^2 for the four non-Abelian
    factors;
  * the net chiral spectrum, INCLUDING net e^c, which is the condition an
    orbifolder MSSM search imposes and which Tier A could not vary;
  * the hypercharges that then appear on the SM singlets and on the
    hidden-charged states (i.e. what the exotics look like).

Run from this directory.
"""

from collections import defaultdict
from fractions import Fraction as F

from mssm61_parse import parse_raw, load_generators, load_alpha, dot, dim, t_of
from assignment_search import search
import assignment_search as A
from verify_beta_prime import conj, FACTOR_T
from candidate_census import net_table, traces, ROLES

TIER_B = {
    (1, 1, 3, 2): [F(1, 6), F(-1, 6)],
    (1, 1, -3, 2): [F(1, 6), F(-1, 6)],
    (1, 1, 3, 1): [F(2, 3), F(-2, 3), F(1, 3), F(-1, 3)],
    (1, 1, -3, 1): [F(2, 3), F(-2, 3), F(1, 3), F(-1, 3)],
    (1, 1, 1, 2): [F(1, 2), F(-1, 2)],
}


def main():
    summary, detail = parse_raw()
    gens, tdt, k = load_generators()
    alpha, n = load_alpha(k)
    L = [r for r in detail if r["chir"] == "l"]

    A.ALLOWED = TIER_B          # the search module reads the table by name
    sm = [r for r in L if r["rep"] in TIER_B]
    sm.sort(key=lambda r: (len(TIER_B[r["rep"]]), int(r["label"][2:])))
    print("Tier-B constrained fields (coloured + weak doublets) : %d" % len(sm))

    full_id = [[F(1) if i == j else F(0) for i in range(8)] for j in range(8)]
    sols, nodes = search(sm, [F(0)] * 8, full_id)
    cands = []
    for p, kk in sols:
        assert not kk
        if list(p) not in cands:
            cands.append(list(p))
    print("admissible embeddings : %d   [%d nodes]\n" % (len(cands), nodes))

    hdr = "%-3s %-8s %-6s %-7s %-30s %-6s %-6s %s"
    print(hdr % ("#", "t_Y.t_1", "Tr Y", "k_Y", "net (Q,u^c,d^c,L/H_d,e^c)",
                 "3-gen", "GS", "note"))
    print("-" * 100)
    good = []
    for i, b in enumerate(cands, 1):
        nt = net_table(b, L)
        if nt["Q"] < 0:
            continue                      # keep one member of each sign pair
        tY = t_of(b, gens)
        trY, trY3, mixed = traces(b, L)
        vec = (nt["Q"], nt["u^c"], nt["d^c"], nt["L/H_d"], nt["e^c"])
        three = vec == (3, 3, 3, 3, 3)
        gs = dot(tY, gens[0]) == 0
        note = "PRINTED alpha" if b == alpha or [-x for x in b] == alpha else ""
        print(hdr % (i, str(dot(tY, gens[0])), str(trY), str(2 * dot(tY, tY)),
                     str(vec), "YES" if three else "no", "YES" if gs else "no",
                     note))
        if three or gs:
            good.append((i, b, three, gs, trY, trY3, mixed, nt))
    print("-" * 100)

    print("\nDetail on every candidate that is 3-generation and/or GS-orthogonal:")
    for i, b, three, gs, trY, trY3, mixed, nt in good:
        print("\n  candidate %d   beta = %s" % (i, [str(x) for x in b]))
        print("    n' = beta_m k_m      : %s" % [str(b[m] * k[m]) for m in range(8)])
        print("    t_Y                  : %s" % [str(x) for x in t_of(b, gens)])
        print("    t_Y. t_m            : %s"
              % [str(dot(t_of(b, gens), gens[m])) for m in range(8)])
        print("    k_Y = 2 t_Y^2        : %s" % (2 * dot(t_of(b, gens), t_of(b, gens))))
        print("    Tr Y, Tr Y^3         : %s, %s" % (trY, trY3))
        print("    Tr Y T(G)^2          : %s" % [str(x) for x in mixed])
        print("    net spectrum         : %s" % {kk: vv for kk, vv in nt.items()})
        ys = defaultdict(set)
        for r in L:
            ys[r["rep"]].add(dot(r["q"], b))
        print("    Y on SM singlets (1,1,1,1) : %s"
              % sorted(str(x) for x in ys[(1, 1, 1, 1)]))
        for rep in sorted(ys):
            if rep[0] != 1 or rep[1] != 1:
                print("    Y on %-14s        : %s"
                      % (str(rep), sorted(str(x) for x in ys[rep])))
        # chirality of the exotic singlets
        cnt = defaultdict(int)
        for r in L:
            if r["rep"] == (1, 1, 1, 1):
                cnt[dot(r["q"], b)] += 1
        print("    singlet Y multiset   : %s"
              % {str(y): c for y, c in sorted(cnt.items())})


if __name__ == "__main__":
    main()
