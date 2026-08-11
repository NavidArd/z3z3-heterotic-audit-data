"""
End-to-end verification of the Green-Schwarz-orthogonal embedding beta' found by
assignment_search.py, side by side with the printed alpha of Paper 13 v3
Appendix C.

Checks, all exact over Q on the 258 left-chiral multiplets of the MSSM61 raw
block:

  1. the realised Y values on every gauge structure (Appendix C's own table,
     recomputed for both embeddings, including the hidden-charged structures
     which Appendix C does not tabulate);
  2. the lattice inner products t_Y. t_m for m = 1..8, and k_Y = 2 t_Y^2;
  3. the dimension-weighted linear (gravitational / mixed-U(1)) trace  Tr Y;
  4. the cubic trace Tr Y^3 and the mixed traces
        Tr Y T(G)^2   for G = SU(3)_c, SU(2)_L, SU(4)_hid, SU(3)_hid,
     with Dynkin indices T(fund) = 1/2, T(6 of SU(4)) = 1, weighted by the
     dimension of the spectator factors -- the anomaly conditions that a
     genuinely massless U(1) must satisfy;
  5. the net chiral Standard Model content (particles minus conjugates), which is
     what decides whether the model is still MSSM-like under the new embedding.

Run from this directory.
"""

from collections import defaultdict
from fractions import Fraction as F

from mssm61_parse import parse_raw, load_generators, load_alpha, dot, dim, t_of

BETA_PRIME = [F(0), F(1, 6), F(0), F(1, 156), F(-1, 182), F(-1, 42),
              F(1, 10), F(1, 15)]

# Dynkin index T(R) per factor, in the normalisation T(fundamental) = 1/2.
SU4_T = {1: F(0), 4: F(1, 2), -4: F(1, 2), 6: F(1)}
SU3_T = {1: F(0), 3: F(1, 2), -3: F(1, 2)}
SU2_T = {1: F(0), 2: F(1, 2)}
FACTOR_T = [SU4_T, SU3_T, SU3_T, SU2_T]


def conj(rep):
    """Conjugate representation label, orbifolder sign convention.
    SU(4): 4 <-> -4, 6 self-conjugate.  SU(3): 3 <-> -3.  SU(2): 2 self-conj."""
    r4, r3h, r3c, r2 = rep
    c4 = -r4 if abs(r4) == 4 else r4
    return (c4, -r3h if abs(r3h) == 3 else r3h,
            -r3c if abs(r3c) == 3 else r3c, r2)


def report(tag, beta, L, gens, tdt):
    print("\n" + "#" * 74)
    print("# %s" % tag)
    print("#" * 74)
    print("beta   =", [str(x) for x in beta])
    tY = t_of(beta, gens)
    print("t_Y    =", [str(x) for x in tY])
    print("t_Y.t_m=", [str(dot(tY, gens[m])) for m in range(8)])
    print("k_Y = 2 t_Y^2 =", 2 * dot(tY, tY))

    for r in L:
        r["Y"] = dot(r["q"], beta)

    # --- 1. structure table
    struct = defaultdict(set)
    cnt = defaultdict(int)
    for r in L:
        struct[r["rep"]].add(r["Y"])
        cnt[r["rep"]] += 1
    print("\n-- Y values by gauge structure (SU(4)_h, SU(3)_h, SU(3)_c, SU(2)_L) --")
    sm_ok = True
    EXPECT = {(1, 1, 3, 2): {F(1, 6), F(-1, 6)},
              (1, 1, -3, 2): {F(1, 6), F(-1, 6)},
              (1, 1, 3, 1): {F(2, 3), F(-2, 3), F(1, 3), F(-1, 3)},
              (1, 1, -3, 1): {F(2, 3), F(-2, 3), F(1, 3), F(-1, 3)},
              (1, 1, 1, 2): {F(1, 2), F(-1, 2)},
              (1, 1, 1, 1): {F(0), F(1), F(-1)}}
    for rep in sorted(struct, key=lambda x: (x[0] != 1 or x[1] != 1, -abs(x[2]), -x[3])):
        vals = sorted(struct[rep])
        mark = ""
        if rep in EXPECT:
            good = set(vals) <= EXPECT[rep]
            sm_ok &= good
            mark = "  <-- SM structure, in list" if good else "  <-- SM structure, OUT OF LIST"
        print("   %-16s n=%3d  Y = %s%s"
              % (str(rep), cnt[rep], [str(v) for v in vals], mark))
    print("   Appendix-C table satisfied on every SM structure :", sm_ok)

    # --- 3/4. anomaly traces
    trY = sum(dim(r["rep"]) * r["Y"] for r in L)
    trY3 = sum(dim(r["rep"]) * r["Y"] ** 3 for r in L)
    print("\n-- anomaly traces over the 258 left-chiral multiplets --")
    print("   Tr Y   (grav / mixed-U(1)) =", trY, "   -> non-anomalous" if trY == 0
          else "   -> ANOMALOUS")
    print("   Tr Y^3 (cubic)             =", trY3)
    names = ["SU(4)_hid", "SU(3)_hid", "SU(3)_c", "SU(2)_L"]
    for i, nm in enumerate(names):
        tot = F(0)
        for r in L:
            T = FACTOR_T[i].get(r["rep"][i], None)
            assert T is not None, r["rep"]
            if T == 0:
                continue
            spect = 1
            for j, x in enumerate(r["rep"]):
                if j != i:
                    spect *= abs(x)
            tot += T * spect * r["Y"]
        print("   Tr Y T(%s)^2 = %s%s" % (nm.ljust(9), str(tot),
                                          "" if tot == 0 else "   <-- non-zero"))

    # --- 5. net chiral SM content
    key = lambda r: (r["rep"], r["Y"])
    have = defaultdict(int)
    for r in L:
        have[key(r)] += 1
    print("\n-- net chirality of Standard Model species (particles - conjugates) --")
    roles = [("Q  (3,2)_{1/6}", (1, 1, 3, 2), F(1, 6)),
             ("u^c (3bar,1)_{-2/3}", (1, 1, -3, 1), F(-2, 3)),
             ("d^c (3bar,1)_{+1/3}", (1, 1, -3, 1), F(1, 3)),
             ("L/H_d (1,2)_{-1/2}", (1, 1, 1, 2), F(-1, 2)),
             ("H_u  (1,2)_{+1/2}", (1, 1, 1, 2), F(1, 2)),
             ("e^c (1,1)_{+1}", (1, 1, 1, 1), F(1)),
             ("X   (3bar,2)_{-1/6}", (1, 1, -3, 2), F(-1, 6))]
    for nm, rep, y in roles:
        npart = have.get((rep, y), 0)
        nconj = have.get((conj(rep), -y), 0)
        print("   %-22s n = %3d, conj = %3d, net = %+d" % (nm, npart, nconj,
                                                           npart - nconj))
    return sm_ok, trY


def main():
    summary, detail = parse_raw()
    gens, tdt, k = load_generators()
    alpha, n = load_alpha(k)
    L = [r for r in detail if r["chir"] == "l"]

    report("PRINTED alpha  (Paper 13 v3, eq. (C.3))", alpha, L, gens, tdt)
    report("CORRECTED beta'  (Green-Schwarz orthogonal)", BETA_PRIME, L, gens, tdt)

    # beta' in the n_m / k_m form the paper prints
    print("\n" + "=" * 74)
    print("beta' in the paper's normalisation  beta_m = n'_m / k_m,  k_m ="
          " 2 t_m.t_m:")
    print("   k   =", [str(x) for x in k])
    print("   n'  =", [str(BETA_PRIME[m] * k[m]) for m in range(8)])
    print("   beta' =", [str(x) for x in BETA_PRIME])
    tYp = t_of(BETA_PRIME, gens)
    print("   t_Y' =", [str(x) for x in tYp])
    print("=" * 74)


if __name__ == "__main__":
    main()
