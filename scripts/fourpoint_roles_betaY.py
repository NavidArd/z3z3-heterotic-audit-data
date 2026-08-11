"""
Referee-7 charge 2.18 check.

The paper's section 8.1 asserts a four-point up-type operator
    Q(T(2,1)) u^c(T(2,2)) H_u(T(2,1)) <s(T(0,2))>
whose on-disk provenance is the orbifolder 4-point probe
[ref] 4), which found
    F_54 F_152 F_157 F_203      (plus permutation-class partners F_58, F_86).

That probe was run at the programme's OLD ("alpha") hypercharge embedding, the
one Appendix C/D of paper13 v3 replaces by the Green-Schwarz-orthogonal beta_Y.
This script recomputes the Standard-Model role and sector of every leg of that
operator under beta_Y (and, for contrast, under alpha), so we can say whether
the operator is still an up-type Yukawa at the paper's own embedding.

Run from scripts import path.
"""
import os, sys
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _pkg import data_path, dir_path, out_path  # noqa: F401

from mssm61_parse import parse_raw, load_generators, load_alpha, dot, t_of, ROOT
from reclassify_360 import role_of

BETA_Y = [F(0), F(-1, 6), F(0), F(0), F(1, 28), F(-1, 84), F(1, 20), F(1, 30)]

LEGS = ["F_54", "F_58", "F_86", "F_152", "F_153", "F_157", "F_172", "F_187",
        "F_203", "F_224", "F_159", "F_14", "F_13", "F_15", "F_156", "F_113"]

def main():
    summary, detail = parse_raw()
    gens, tdt, k = load_generators()
    alpha, _ = load_alpha(k)
    L = [r for r in detail if r["chir"] == "l"]
    by_label = {r["label"]: r for r in L}

    print("%-8s %-16s %-10s  %-14s  %-14s" % ("label", "rep(4,3h,3c,2)", "sector",
                                              "role@alpha (Y)", "role@beta_Y (Y)"))
    for lab in LEGS:
        r = by_label.get(lab)
        if r is None:
            print("%-8s  NOT FOUND among left-chiral labels" % lab)
            continue
        q = r["q"]
        ya = dot(alpha, q)
        yb = dot(BETA_Y, q)
        rep = tuple(r["rep"])
        print("%-8s %-16s %-10s  %-14s  %-14s" % (
            lab, str(rep), r.get("sector", "?"),
            "%s (%s)" % (role_of(rep, ya), ya),
            "%s (%s)" % (role_of(rep, yb), yb)))

    print()
    for op in [("F_54", "F_152", "F_157", "F_203"),
               ("F_58", "F_152", "F_157", "F_203"),
               ("F_86", "F_152", "F_157", "F_203"),
               ("F_54", "F_153", "F_157", "F_203"),
               ("F_54", "F_152", "F_157", "F_224")]:
        for tag, beta in (("alpha", alpha), ("beta_Y", BETA_Y)):
            tot = sum((dot(beta, by_label[l]["q"]) for l in op), F(0))
            roles = [role_of(tuple(by_label[l]["rep"]), dot(beta, by_label[l]["q"])) for l in op]
            print("%-28s @%-7s  sum Y = %-6s  roles = %s" % (" ".join(op), tag, tot, roles))
        print()

if __name__ == "__main__":
    main()
