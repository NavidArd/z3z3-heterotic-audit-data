"""
Census of every structure-level-admissible hypercharge embedding of MSSM61.

assignment_search.py enumerates, exhaustively and over exact rationals, all beta
for which every Standard Model gauge structure of the 258 left-chiral multiplets
carries a Standard Model hypercharge (the loosest reading of Paper 13 v3
Appendix C, both global orientations included).  There are 16, in 8 sign pairs.

This script scores each of them on the two conditions that actually matter:

  (A) MASSLESS after Green-Schwarz: beta_1 = 0, equivalently t_Y. t_1 = 0,
      equivalently the dimension-weighted Tr Y = 0.  Also reported: Tr Y^3 and
      the four mixed traces Tr Y T(G)^2, which a massless U(1) must annihilate.

  (B) MSSM-LIKE: the net chiral spectrum (particles minus conjugates over the
      258 left-chiral multiplets) is three generations,
          net Q = net u^c = net d^c = net (1,2)_{-1/2} = net e^c = 3,
      with everything else vectorlike.

The sign convention is fixed per candidate by requiring net Q >= 0, so that the
two members of a sign pair are not double-counted.

Run from this directory.
"""

from collections import defaultdict
from fractions import Fraction as F

from mssm61_parse import parse_raw, load_generators, load_alpha, dot, dim, t_of
from assignment_search import ALLOWED, search
from kernel_solve import solve_affine
from verify_beta_prime import conj, FACTOR_T

ROLES = [("Q", (1, 1, 3, 2), F(1, 6)),
         ("u^c", (1, 1, -3, 1), F(-2, 3)),
         ("d^c", (1, 1, -3, 1), F(1, 3)),
         ("L/H_d", (1, 1, 1, 2), F(-1, 2)),
         ("e^c", (1, 1, 1, 1), F(1)),
         ("X", (1, 1, -3, 2), F(-1, 6))]


def net_table(beta, L):
    have = defaultdict(int)
    for r in L:
        have[(r["rep"], dot(r["q"], beta))] += 1
    out = {}
    for nm, rep, y in ROLES:
        out[nm] = have.get((rep, y), 0) - have.get((conj(rep), -y), 0)
    return out


def traces(beta, L):
    ys = {id(r): dot(r["q"], beta) for r in L}
    trY = sum(dim(r["rep"]) * ys[id(r)] for r in L)
    trY3 = sum(dim(r["rep"]) * ys[id(r)] ** 3 for r in L)
    mixed = []
    for i in range(4):
        tot = F(0)
        for r in L:
            T = FACTOR_T[i][r["rep"][i]]
            if T == 0:
                continue
            spect = 1
            for j, x in enumerate(r["rep"]):
                if j != i:
                    spect *= abs(x)
            tot += T * spect * ys[id(r)]
        mixed.append(tot)
    return trY, trY3, mixed


def main():
    summary, detail = parse_raw()
    gens, tdt, k = load_generators()
    alpha, n = load_alpha(k)
    L = [r for r in detail if r["chir"] == "l"]

    sm = [r for r in L if r["rep"] in ALLOWED]
    sm.sort(key=lambda r: (len(ALLOWED[r["rep"]]), int(r["label"][2:])))
    full_id = [[F(1) if i == j else F(0) for i in range(8)] for j in range(8)]
    sols, _ = search(sm, [F(0)] * 8, full_id)

    # collapse sign pairs, orienting so that net Q >= 0
    cands = []
    for p, kk in sols:
        assert not kk, "unexpected residual freedom"
        b = list(p)
        if net_table(b, L)["Q"] < 0:
            b = [-x for x in b]
        if b not in cands:
            cands.append(b)
    print("structure-level-admissible embeddings : %d  (%d up to Y -> -Y)"
          % (len(sols), len(cands)))

    print("\n%-3s %-9s %-6s %-7s %-40s %-7s %-7s" %
          ("#", "t_Y.t_1", "Tr Y", "k_Y", "net (Q, u^c, d^c, L, e^c, X)",
           "3-gen?", "note"))
    print("-" * 104)
    winners = []
    for i, b in enumerate(cands, 1):
        tY = t_of(b, gens)
        trY, trY3, mixed = traces(b, L)
        nt = net_table(b, L)
        vec = tuple(nt[nm] for nm, _, _ in ROLES)
        three = (nt["Q"] == 3 and nt["u^c"] == 3 and nt["d^c"] == 3
                 and nt["L/H_d"] == 3 and nt["e^c"] == 3)
        note = []
        if b == alpha or [-x for x in b] == alpha:
            note.append("PRINTED alpha")
        if dot(tY, gens[0]) == 0:
            note.append("GS-orthogonal")
        print("%-3d %-9s %-6s %-7s %-40s %-7s %s"
              % (i, str(dot(tY, gens[0])), str(trY), str(2 * dot(tY, tY)),
                 str(vec), "YES" if three else "no", ", ".join(note)))
        if three:
            winners.append(b)
        if dot(tY, gens[0]) == 0:
            print("      full anomaly set: Tr Y = %s, Tr Y^3 = %s, "
                  "Tr Y T(G)^2 = %s" % (trY, trY3, [str(x) for x in mixed]))
            print("      beta = %s" % [str(x) for x in b])
    print("-" * 104)
    print("candidates with three net generations of every species : %d" % len(winners))

    print("\nnet colour-triplet content is embedding-independent:")
    n_3bar = sum(1 for r in L if r["rep"] == (1, 1, -3, 1))
    n_3 = sum(1 for r in L if r["rep"] == (1, 1, 3, 1))
    n_Q = sum(1 for r in L if r["rep"] == (1, 1, 3, 2))
    n_Qb = sum(1 for r in L if r["rep"] == (1, 1, -3, 2))
    print("   (1,1,-3,1): %d   (1,1,3,1): %d   net antitriplet singlets = %d"
          % (n_3bar, n_3, n_3bar - n_3))
    print("   (1,1, 3,2): %d   (1,1,-3,2): %d  net quark doublets       = %d"
          % (n_Q, n_Qb, n_Q - n_Qb))
    print("   so any embedding must split %d net antitriplets into u^c + d^c;"
          % (n_3bar - n_3))
    print("   3 + 3 is arithmetically available, and the split is decided by Y.")


if __name__ == "__main__":
    main()
