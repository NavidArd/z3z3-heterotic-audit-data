"""
Referee-5 charge 4 (chirality basis) and the trace conventions, printed once.

Computes, exactly over Q, on the MSSM61 raw block:
  * the count of left-chiral multiplets (SUMMARY block) and of the F_n / bF_n
    labels of the DETAIL block, so the 258-vs-516 question is settled by the file;
  * the dimension-weighted Abelian traces  Tr Q_m = sum_f dim(rep_f) q^m(f)
    over the left-chiral half, and over the CPT-doubled listing, and the
    multiplet-weighted (dim-blind) traces for contrast;
  * Tr Y under the printed embedding, and the identity Tr Y = 12 (t_Y. t_1)
    that ties the gravitational/mixed anomaly to the lattice orthogonality.

Run from the repository root.
"""

from mssm61_parse import (parse_raw, load_generators, load_alpha, dot, dim, t_of)


def weighted_trace(rows, weight):
    """sum over rows of weight(row) * q^m(row), per m."""
    out = [0] * 8
    for r in rows:
        w = weight(r)
        for m in range(8):
            out[m] += w * r["q"][m]
    return out


def main():
    summary, detail = parse_raw()
    gens, tdt, k = load_generators()
    alpha, n = load_alpha(k)

    L = [r for r in detail if r["chir"] == "l"]
    R = [r for r in detail if r["chir"] == "r"]

    print("== chirality basis, from the file ==")
    print("SUMMARY rows (distinct left-chiral multiplet types) :", len(summary))
    print("SUMMARY sum of multiplicities                       :",
          sum(r["mult"] for r in summary))
    print("DETAIL  F_n  labels (left-chiral, '_l')             :", len(L))
    print("DETAIL  bF_n labels (CPT partners, '_r')            :", len(R))
    print("labels F_1..F_%d contiguous                          :" % len(L),
          sorted(int(r["label"][2:]) for r in L) == list(range(1, len(L) + 1)))
    print("labels bF_1..bF_%d contiguous                        :" % len(R),
          sorted(int(r["label"][3:]) for r in R) == list(range(1, len(R) + 1)))
    print("every bF_n is the charge-negative of F_n            :",
          all(all(a == -b for a, b in zip(
              next(x for x in L if x["label"] == "F_" + r["label"][3:])["q"], r["q"]))
              for r in R))

    print("\n== dimension-weighted Abelian traces, left-chiral half (258) ==")
    trL = weighted_trace(L, lambda r: dim(r["rep"]))
    print("Tr Q_m (dim-weighted, 258)   :", [str(x) for x in trL])
    trLm = weighted_trace(L, lambda r: 1)
    print("Tr Q_m (multiplet-weighted)  :", [str(x) for x in trLm])
    trLR = weighted_trace(L + R, lambda r: dim(r["rep"]))
    print("Tr Q_m (dim-weighted, 516)   :", [str(x) for x in trLR],
          "  <- CPT-doubled listing: identically zero, unusable as an anomaly probe"
          if all(x == 0 for x in trLR) else "")

    print("\n== hypercharge traces under the printed embedding ==")
    tY = t_of(alpha, gens)
    trY = sum(dim(r["rep"]) * sum(alpha[m] * r["q"][m] for m in range(8)) for r in L)
    print("Tr Y (dim-weighted, 258)     :", trY)
    print("t_Y. t_1                    :", dot(tY, gens[0]))
    print("12 * (t_Y. t_1)             :", 12 * dot(tY, gens[0]),
          " == Tr Y :", 12 * dot(tY, gens[0]) == trY)
    print("alpha_1                      :", alpha[0])
    print("Tr Y / Tr Q_1                :", trY / trL[0] if trL[0] else None,
          " == alpha_1 :", (trY / trL[0]) == alpha[0] if trL[0] else None)
    print("t_Y.t_1 / (t_1.t_1)          :", dot(tY, gens[0]) / tdt[0])
    print("\nBoth the gravitational/mixed trace condition Tr Y = 0 and the lattice")
    print("orthogonality t_Y. t_1 = 0 reduce, in this exactly diagonal basis, to")
    print("the single linear condition  beta_1 = 0.")


if __name__ == "__main__":
    main()
