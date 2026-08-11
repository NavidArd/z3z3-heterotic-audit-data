"""
Full verification of the hypercharge that orbifolder's own construction selects
for MSSM61 (su5_hypercharge.py), and the diagnosis of what went wrong with the
embedding printed in Paper 13 v3 Appendix C.

  beta_Y = (0, -1/6, 0, 0, 1/28, -1/84, 1/20, 1/30)
  t_Y    = (0,0,0,0,0,0,0,0 | -1/3, 1/2, 1/2, 1/3, -1/6, -1/6, 1/6, 1/6)

Checks: SU(5) normalisation, Green-Schwarz orthogonality, the full anomaly set,
the net chiral spectrum against orbifolder's own SM_CheckVectorlikeness targets
(Y_Q = 1/6, Y_ubar = -2/3, Y_dbar = 1/3, Y_L = -1/2, Y_ebar = 1, three of each
plus vectorlike exotics), the hypercharge exotics that appear, the relation to
the printed alpha, and a re-classification of the 360 trilinears.

Run from this directory.
"""

from collections import defaultdict, Counter
import json
import os
from fractions import Fraction as F

from mssm61_parse import parse_raw, load_generators, load_alpha, dot, dim, t_of, ROOT
from verify_beta_prime import conj, FACTOR_T
from reclassify_360 import role_of, CLS
from propagation import BETA2

BETA_Y = [F(0), F(-1, 6), F(0), F(0), F(1, 28), F(-1, 84), F(1, 20), F(1, 30)]


def full_report(tag, beta, L, gens):
    print("\n" + "#" * 76)
    print("# " + tag)
    print("#" * 76)
    tY = t_of(beta, gens)
    print("beta    =", [str(x) for x in beta])
    print("t_Y     =", [str(x) for x in tY])
    print("t_Y.t_Y = %s   k_Y = %s   (SU(5) value 5/6, k_Y = 5/3)"
          % (dot(tY, tY), 2 * dot(tY, tY)))
    print("t_Y.t_m =", [str(dot(tY, g)) for g in gens])
    for r in L:
        r["Y"] = dot(r["q"], beta)

    trY = sum(dim(r["rep"]) * r["Y"] for r in L)
    trY3 = sum(dim(r["rep"]) * r["Y"] ** 3 for r in L)
    mixed = []
    for i in range(4):
        tot = F(0)
        for r in L:
            T = FACTOR_T[i][r["rep"][i]]
            if T == 0:
                continue
            sp = 1
            for j, x in enumerate(r["rep"]):
                if j != i:
                    sp *= abs(x)
            tot += T * sp * r["Y"]
        mixed.append(tot)
    print("Tr Y = %s   Tr Y^3 = %s   Tr Y T(G)^2 = %s"
          % (trY, trY3, [str(x) for x in mixed]))

    have = Counter((r["rep"], r["Y"]) for r in L)
    print("\nnet chiral spectrum against orbifolder's SM_CheckVectorlikeness targets:")
    tgt = [("Q      (3,2)_{1/6}", (1, 1, 3, 2), F(1, 6)),
           ("u^c   (3bar,1)_{-2/3}", (1, 1, -3, 1), F(-2, 3)),
           ("d^c   (3bar,1)_{+1/3}", (1, 1, -3, 1), F(1, 3)),
           ("L     (1,2)_{-1/2}", (1, 1, 1, 2), F(-1, 2)),
           ("e^c   (1,1)_{+1}", (1, 1, 1, 1), F(1))]
    for nm, rep, y in tgt:
        a, b = have.get((rep, y), 0), have.get((conj(rep), -y), 0)
        print("   %-22s  %3d - %3d = %+d" % (nm, a, b, a - b))

    print("\nhypercharge content of every gauge structure:")
    st = defaultdict(Counter)
    for r in L:
        st[r["rep"]][r["Y"]] += 1
    SM = {(1, 1, 3, 2): {F(1, 6)}, (1, 1, -3, 2): {F(-1, 6)},
          (1, 1, -3, 1): {F(-2, 3), F(1, 3)}, (1, 1, 3, 1): {F(2, 3), F(-1, 3)},
          (1, 1, 1, 2): {F(1, 2), F(-1, 2)}, (1, 1, 1, 1): {F(0), F(1), F(-1)}}
    for rep in sorted(st, key=lambda x: (x[0] != 1 or x[1] != 1, -abs(x[2]), -x[3])):
        items = ", ".join("%s x%d" % (y, c) for y, c in sorted(st[rep].items()))
        exo = ""
        if rep in SM:
            bad = sorted(y for y in st[rep] if y not in SM[rep])
            if bad:
                exo = "   EXOTIC Y: %s" % [str(x) for x in bad]
        print("   %-16s %s%s" % (str(rep), items, exo))

    # net chirality of the hypercharge exotics inside SM structures
    print("\n   are the hypercharge exotics vectorlike?")
    for rep in sorted(SM):
        for y in sorted(st[rep]):
            if y in SM[rep]:
                continue
            a = st[rep][y]
            b = st[conj(rep)][-y] if conj(rep) in st else 0
            print("      %-16s Y=%-6s  %3d - %3d = %+d %s"
                  % (str(rep), str(y), a, b, a - b,
                     "vectorlike" if a == b else "CHIRAL"))
    return trY


def main():
    summary, detail = parse_raw()
    gens, tdt, k = load_generators()
    alpha, _ = load_alpha(k)
    L = [r for r in detail if r["chir"] == "l"]
    by = {r["label"]: r for r in L}

    full_report("beta_Y : orbifolder's own SU(5) hypercharge for MSSM61",
                BETA_Y, L, gens)

    tA, tY = t_of(alpha, gens), t_of(BETA_Y, gens)
    diff = [a - b for a, b in zip(tA, tY)]
    print("\n" + "=" * 76)
    print("DIAGNOSIS: t_Y(printed alpha) - t_Y(true) =")
    print("   ", [str(x) for x in diff])
    print("   the true hypercharge lies entirely in the SECOND E8; the printed")
    print("   embedding agrees with it there exactly and adds a spurious FIRST-E8")
    print("   piece, which is what carries the anomaly:")
    print("   spurious part. t_1 = %s,  (true t_Y). t_1 = %s"
          % (dot(diff, gens[0]), dot(tY, gens[0])))
    print("   n_m = beta_Y,m * k_m =", [str(BETA_Y[m] * k[m]) for m in range(8)])
    print("=" * 76)

    # 360-term re-classification under the true hypercharge
    terms = json.load(open(CLS))["all_terms"]
    for tag, beta in [("printed alpha", alpha), ("beta'' (Tier-A/B GS)", BETA2),
                      ("beta_Y (orbifolder SU(5), GS)", BETA_Y)]:
        for r in L:
            r["Y"] = dot(r["q"], beta)
        up = dn = lp = 0
        upl, dnl, lpl = [], [], []
        for t in terms:
            rs = sorted(role_of(by[l]["rep"], by[l]["Y"]) for l in t["labels"])
            s = set(rs)
            if s == {"Q", "u^c", "Hu"}:
                up += 1
                upl.append(t["term"])
            elif s == {"Q", "d^c", "Hd/L"}:
                dn += 1
                dnl.append(t["term"])
            elif s == {"Hd/L", "e^c"} and rs.count("Hd/L") == 2:
                lp += 1
                lpl.append(t["term"])
        print("\n360 trilinears under %-30s : up %d, down %d, lepton %d"
              % (tag, up, dn, lp))
        if up:
            print("     up-type   :", ", ".join(upl))
        if dn:
            print("     down-type :", ", ".join(dnl))
        if lp:
            print("     lepton    :", ", ".join(lpl))
        if tag.startswith("beta_Y"):
            for t in terms:
                if t["term"] in upl + dnl + lpl:
                    legs = ["%s:%s@%s" % (l, role_of(by[l]["rep"], by[l]["Y"]),
                                          by[l]["sector"]) for l in t["labels"]]
                    print("       %-20s %s" % (t["term"], "  ".join(legs)))


if __name__ == "__main__":
    main()
