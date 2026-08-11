"""
Re-classify the 360 renormalizable trilinears of MSSM61 under the corrected,
Green-Schwarz-orthogonal hypercharge beta'', and compare with the classification
that Paper 13 v3 prints (which was made under the anomalous alpha).

Input
-----
operators/trilinear_classification_360.json
    the 360 terms with their field labels, produced earlier in the programme
    from the orbifolder CreateCouplings output.  Only the LABELS are used here;
    the roles are recomputed from scratch under each embedding.
spectrum/mssm61_raw_block.txt
    gauge structures and U(1) charges (via mssm61_parse).

The role of a field is decided by its gauge structure together with its
hypercharge, exactly as in Paper 13 Appendix D.  A trilinear is counted as
up-type when its three legs are Q, u^c and a hypercharge +1/2 doublet; down-type
when they are Q, d^c and a hypercharge -1/2 doublet; lepton-type when they are a
-1/2 doublet, e^c and a -1/2 doublet.  Sector labels come from the raw block, so
'untwisted' (vectorlike) versus 'twisted' is read off, not assumed.

Run from this directory.
"""

import json
import os
from collections import Counter
from fractions import Fraction as F

from mssm61_parse import parse_raw, load_generators, load_alpha, dot, ROOT
from propagation import BETA2

from _pkg import data_path
CLS = data_path("trilinear_classification_360.json")


def role_of(rep, y):
    r4, r3h, r3c, r2 = rep
    if r4 != 1 or r3h != 1:
        return "hidden"
    if rep == (1, 1, 3, 2):
        return "Q" if y == F(1, 6) else "X'(3,2)"
    if rep == (1, 1, -3, 2):
        return "Qbar" if y == F(-1, 6) else "X(3bar,2)"
    if rep == (1, 1, -3, 1):
        return {F(-2, 3): "u^c", F(1, 3): "d^c"}.get(y, "exotic3bar")
    if rep == (1, 1, 3, 1):
        return {F(2, 3): "u^cbar", F(-1, 3): "d^cbar"}.get(y, "exotic3")
    if rep == (1, 1, 1, 2):
        return {F(-1, 2): "Hd/L", F(1, 2): "Hu"}.get(y, "exoticdoublet")
    if rep == (1, 1, 1, 1):
        return {F(1): "e^c", F(-1): "e^cbar", F(0): "singlet"}.get(y, "exoticsinglet")
    return "?"


def main():
    summary, detail = parse_raw()
    gens, tdt, k = load_generators()
    alpha, _ = load_alpha(k)
    L = [r for r in detail if r["chir"] == "l"]
    by = {r["label"]: r for r in L}
    terms = json.load(open(CLS))["all_terms"]
    print("trilinears read from disk :", len(terms))

    for tag, beta in [("PRINTED alpha", alpha), ("CORRECTED beta''", BETA2)]:
        for r in L:
            r["Y"] = dot(r["q"], beta)
        cen = Counter()
        up, down, lep = [], [], []
        for t in terms:
            rs = sorted(role_of(by[l]["rep"], by[l]["Y"]) for l in t["labels"])
            cen[" * ".join(rs)] += 1
            s = set(rs)
            if s == {"Q", "u^c", "Hu"}:
                up.append(t)
            elif s == {"Q", "d^c", "Hd/L"}:
                down.append(t)
            elif s == {"Hd/L", "e^c"} and rs.count("Hd/L") == 2:
                lep.append(t)
        print("\n" + "=" * 70)
        print("%s : up-type %d, down-type %d, lepton-type %d"
              % (tag, len(up), len(down), len(lep)))
        print("=" * 70)
        for nm, lst in [("UP-TYPE  Q u^c H_u", up),
                        ("DOWN-TYPE Q d^c H_d", down),
                        ("LEPTON   L e^c H_d", lep)]:
            print("  %s  (%d)" % (nm, len(lst)))
            for t in lst:
                legs = []
                for l in t["labels"]:
                    r = by[l]
                    legs.append("%s:%s@%s%s" % (l, role_of(r["rep"], r["Y"]),
                                                r["sector"],
                                                "" if r["sector"] != "U" else "[untw]"))
                print("     %-22s  %s" % (t["term"], "  ".join(legs)))
        print("  full census (top 12):")
        for sig, c in cen.most_common(12):
            print("     %-52s %d" % (sig, c))


if __name__ == "__main__":
    main()
