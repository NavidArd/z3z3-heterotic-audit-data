"""
Referee-7 triage section E.4 -- the alpha-era role sweep.

Every numerical or role-labelled statement in paper13_v3.tex that names a
Standard Model role (Q, u^c, d^c, L, e^c, H_u, H_d, or a hypercharge exotic X)
is re-verified here at the paper's OWN embedding

    beta_Y = (0, -1/6, 0, 0, 1/28, -1/84, 1/20, 1/30)          [paper eq. (58)]

against on-disk data only:

  * spectrum/mssm61_raw_block.txt   -- gauge structures, U(1) charges,
                                               sector tags   (via mssm61_parse)
  * operators/trilinear_classification_360.json
                                            -- the 360 trilinear LABEL triples
                                               (roles recomputed here, not read)
  * [ref] 3, 4
                                            -- the targeted 4- and 5-point
                                               up-type probes, transcribed as
                                               PROBES below

The motivation is the section B.4 finding: the referee-5 hypercharge propagation
re-classified the 360 trilinears only, so any paper statement whose provenance is
the 4-/5-point probe table (or a hand-read of the raw block) was never
re-evaluated at beta_Y.  This script sweeps them all in one pass.

Read-only.  Exact rational arithmetic throughout.  Run from anywhere.
"""

import json
import os
import sys
from collections import Counter
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _pkg import data_path, dir_path, out_path  # noqa: F401

from mssm61_parse import parse_raw, load_generators, load_alpha, dot, ROOT  # noqa: E402
from reclassify_360 import role_of, CLS                                     # noqa: E402

BETA_Y = [F(0), F(-1, 6), F(0), F(0), F(1, 28), F(-1, 84), F(1, 20), F(1, 30)]

# Raw-block sector tag -> paper T(k,l) label, fixed by the anchor fields of
# [ref] 2 (see sector_map.py).
def paper_sector(tag):
    if tag == "U":
        return "U"
    if not tag.startswith("T"):
        return tag
    n = int(tag[1:])
    if 1 <= n <= 9:
        return "T(0,1)"
    if 10 <= n <= 18:
        return "T(0,2)"
    if 55 <= n <= 72:
        return "T(1,2)"
    if 73 <= n <= 81:
        return "T(2,1)"
    if 82 <= n <= 108:
        return "T(2,2)"
    return tag


# The 4-/5-point up-type probes of [ref] 4,
# transcribed leg-by-leg.  Each entry: (paper/probe description, legs, order).
PROBES = [
    ("4-pt, u^c in T(2,2), H_u in T(2,1)  [the operator paper l.988-992 prints]",
     ["F_157", "F_203", "F_152", "F_54"], 4),
    ("4-pt permutation partner (F_58 insertion)",
     ["F_157", "F_203", "F_152", "F_58"], 4),
    ("4-pt permutation partner (F_86 insertion)",
     ["F_157", "F_203", "F_152", "F_86"], 4),
    ("4-pt, u^c = F_15 (untwisted), H_u = F_14 (untwisted), chiral Q",
     ["F_157", "F_15", "F_14", "F_113"], 4),
    ("5-pt, u^c in T(2,1) (F_159), H_u = F_14 (untwisted)  [all-chiral channel]",
     ["F_157", "F_159", "F_14", "F_112", "F_113"], 5),
]


def main():
    summary, detail = parse_raw()
    gens, tdt, k = load_generators()
    alpha, _ = load_alpha(k)
    L = [r for r in detail if r["chir"] == "l"]
    by = {r["label"]: r for r in L}
    for r in L:
        r["Ya"] = dot(r["q"], alpha)
        r["Yb"] = dot(r["q"], BETA_Y)
        r["Ra"] = role_of(tuple(r["rep"]), r["Ya"])
        r["Rb"] = role_of(tuple(r["rep"]), r["Yb"])
        r["sec"] = paper_sector(r.get("sector", "?"))
    terms = json.load(open(CLS))["all_terms"]

    def line(tag):
        print("\n" + "=" * 78)
        print(tag)
        print("=" * 78)

    # ---------------------------------------------------------------- S1
    line("S1  paper l.980-984 / abstract / claim 3 : the unique Q u^c H_u term")
    up = [t for t in terms
          if sorted(by[l]["Rb"] for l in t["labels"]) == sorted(["Q", "u^c", "Hu"])]
    print("  Q u^c H_u trilinears at beta_Y : %d" % len(up))
    for t in up:
        print("     %-20s %s" % (t["term"],
              "  ".join("%s:%s@%s" % (l, by[l]["Rb"], by[l]["sec"]) for l in t["labels"])))
    print("  all three legs untwisted (vectorlike) :",
          all(by[l]["sec"] == "U" for t in up for l in t["labels"]))
    print("  and it is one of the four eps_abc zeros (F_13 F_14 F_15) :",
          [t["term"] for t in up] == ["F_13 F_14 F_15"])

    # ---------------------------------------------------------------- S2
    line("S2  paper l.1000-1006 (sec:perm) : the three down and three lepton terms")
    down = [t for t in terms
            if sorted(by[l]["Rb"] for l in t["labels"]) == sorted(["Q", "d^c", "Hd/L"])]
    lep = [t for t in terms
           if sorted(by[l]["Rb"] for l in t["labels"]) == sorted(["Hd/L", "Hd/L", "e^c"])]
    for nm, lst in (("Q d^c (L/H_d)", down), ("(L/H_d)^2 e^c", lep)):
        print("  class %-16s : %d terms" % (nm, len(lst)))
        for t in lst:
            print("     %-20s %s" % (t["term"],
                  "  ".join("%s:%s@%s" % (l, by[l]["Rb"], by[l]["sec"]) for l in t["labels"])))
    paper_down = {"F_4 F_109 F_157", "F_4 F_145 F_172", "F_4 F_127 F_187"}
    paper_lep = {"F_4 F_111 F_158", "F_4 F_129 F_188", "F_4 F_147 F_173"}
    print("  paper's three down terms all present at beta_Y :",
          paper_down <= {t["term"] for t in down})
    print("  paper's three lepton terms all present at beta_Y :",
          paper_lep <= {t["term"] for t in lep})
    print("  extra down term beyond the paper's three :",
          sorted({t["term"] for t in down} - paper_down))

    # ---------------------------------------------------------------- S3
    line("S3  paper l.988-992 : the printed four-point top operator, leg by leg")
    for desc, legs, order in PROBES:
        print("\n  %s" % desc)
        ok = True
        for l in legs:
            r = by.get(l)
            if r is None:
                print("     %-8s NOT a left-chiral label" % l)
                ok = False
                continue
            print("     %-8s %-14s %-8s  alpha: %-14s  beta_Y: %-14s"
                  % (l, str(tuple(r["rep"])), r["sec"],
                     "%s (Y=%s)" % (r["Ra"], r["Ya"]),
                     "%s (Y=%s)" % (r["Rb"], r["Yb"])))
        if ok:
            sa = sum((by[l]["Ya"] for l in legs), F(0))
            sb = sum((by[l]["Yb"] for l in legs), F(0))
            print("     sum Y : alpha = %s   beta_Y = %s" % (sa, sb))

    # ---------------------------------------------------------------- S4
    line("S4  role inventory at beta_Y : where do H_u and u^c actually live?")
    for role in ("Hu", "u^c", "Q", "d^c", "e^c", "Hd/L"):
        mem = [(r["label"], r["sec"]) for r in L if r["Rb"] == role]
        print("  %-6s : %2d state(s)  %s" % (role, len(mem),
              ", ".join("%s@%s" % m for m in mem)))
    print("\n  -> H_u in T(2,1) at beta_Y :",
          any(r["Rb"] == "Hu" and r["sec"] == "T(2,1)" for r in L))
    print("  -> u^c in T(2,2) at beta_Y :",
          any(r["Rb"] == "u^c" and r["sec"] == "T(2,2)" for r in L))

    # ---------------------------------------------------------------- S5
    line("S5  paper l.993 : baryon-number-violating u^c d^c d^c trilinears")
    for tag, key in (("alpha", "Ra"), ("beta_Y", "Rb")):
        udd = [t for t in terms
               if sorted(by[l][key] for l in t["labels"]) == sorted(["u^c", "d^c", "d^c"])]
        print("  u^c d^c d^c at %-7s : %d" % (tag, len(udd)))
        for t in udd[:3]:
            print("     e.g. %-20s %s" % (t["term"],
                  "  ".join("%s@%s" % (l, by[l]["sec"]) for l in t["labels"])))

    # ---------------------------------------------------------------- S6
    line("S6  paper l.351 and l.505 : hypercharges of named vev legs and sextets")
    for l in ("F_53", "F_69", "F_85"):
        r = by[l]
        print("  sextet  %-6s rep %-14s Y(beta_Y) = %-6s  Y(alpha) = %s"
              % (l, str(tuple(r["rep"])), r["Yb"], r["Ya"]))
    for l in ("F_55", "F_71", "F_87", "F_12", "F_25", "F_47", "F_36"):
        r = by.get(l)
        if r:
            print("  vev-leg %-6s rep %-14s Y(beta_Y) = %-6s  Y(alpha) = %s"
                  % (l, str(tuple(r["rep"])), r["Yb"], r["Ya"]))

    # ---------------------------------------------------------------- S7
    line("S7  paper l.1246 : is the (3bar,2) of Y=-1/6 exactly Qbar ?")
    q32 = [r for r in L if tuple(r["rep"]) == (1, 1, -3, 2)]
    print("  (1,1,3bar,2) multiplets : %d; roles at beta_Y : %s"
          % (len(q32), Counter(r["Rb"] for r in q32)))
    q23 = [r for r in L if tuple(r["rep"]) == (1, 1, 3, 2)]
    print("  (1,1,3,2)    multiplets : %d; roles at beta_Y : %s"
          % (len(q23), Counter(r["Rb"] for r in q23)))

    # ---------------------------------------------------------------- S8
    line("S8  paper eq. (60) : net chirality of the five species at beta_Y")
    net = {}
    for a, b in (("Q", "Qbar"), ("u^c", "u^cbar"), ("d^c", "d^cbar"),
                 ("Hd/L", "Hu"), ("e^c", "e^cbar")):
        na = sum(1 for r in L if r["Rb"] == a)
        nb = sum(1 for r in L if r["Rb"] == b)
        net[a] = (na, nb, na - nb)
        print("  %-6s : %d - %d = %d" % (a, na, nb, na - nb))
    print("  net (Q, u^c, d^c, L, e^c) =",
          tuple(net[x][2] for x in ("Q", "u^c", "d^c", "Hd/L", "e^c")))


if __name__ == "__main__":
    main()
