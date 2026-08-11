"""
Appendix D gauge-structure census of the 360 MSSM61 trilinears, in Paper 13's
own class naming, under any hypercharge embedding.

Paper 13 v3 Appendix D prints 21 classes under the anomalous `alpha` of
Appendix C.  This script reproduces that table exactly (validation), then
regenerates it under the Green-Schwarz-orthogonal, SU(5)-normalised embedding
beta_Y established in [ref] 6.

Paper 13's naming, reproduced here:
  H   = a Standard Model singlet carrying SU(4)_hid charge, or an SU(3)_hid
        antitriplet: one of (4,1), (4bar,1), (6,1), (4,3bar), (1,3bar)
  H'  = an SU(3)_hid triplet (1,3)
  X   = the (3bar,2) of hypercharge -1/6  [under beta_Y this is Qbar, the
        vectorlike partner of a quark doublet, not an independent exotic]
  L/Hd= a hypercharge -1/2 doublet

Run from this directory.  Exact rationals throughout.
"""

import json
from collections import Counter

from mssm61_parse import parse_raw, load_generators, load_alpha, dot
from reclassify_360 import role_of, CLS
from verify_true_Y import BETA_Y

# ---------------------------------------------------------------- class names

# LaTeX name for each role returned by reclassify_360.role_of
TEX = {
    "Q":             r"Q",
    "Qbar":          r"\arep{Q}",
    "u^c":           r"u^c",
    "u^cbar":        r"\arep{u^c}",
    "d^c":           r"d^c",
    "d^cbar":        r"\arep{d^c}",
    "e^c":           r"e^c",
    "e^cbar":        r"\arep{e^c}",
    "Hu":            r"H_u",
    "Hd/L":          r"(L/H_d)",
    "singlet":       r"\text{singlet}",
    "exotic3":       r"E_3",
    "exotic3bar":    r"\arep{E_3}",
    "exoticdoublet": r"E_2",
    "exoticsinglet": r"E_1",
    "X(3bar,2)":     r"X",
    "X'(3,2)":       r"\arep{X}",
    "H":             r"\mathcal H",
    "H'":            r"\mathcal H'",
}

# sort key: put the physics classes first, then the exotics, then hidden
ORDER = ["Q", "Qbar", "u^c", "u^cbar", "d^c", "d^cbar", "e^c", "e^cbar",
         "Hu", "Hd/L", "X(3bar,2)", "X'(3,2)", "singlet",
         "exotic3", "exotic3bar", "exoticdoublet", "exoticsinglet", "H", "H'"]
RANK = {r: i for i, r in enumerate(ORDER)}


def role(rec, beta_applied_Y):
    """Paper-13 role of one field, splitting hidden into H and H'."""
    r = role_of(rec["rep"], beta_applied_Y)
    if r == "hidden":
        return "H'" if tuple(rec["rep"]) == (1, 3, 1, 1) else "H"
    return r


def census(terms, by, beta, gens):
    for rec in by.values():
        rec["Y"] = dot(rec["q"], beta)
    cen = Counter()
    for t in terms:
        rs = sorted((role(by[l], by[l]["Y"]) for l in t["labels"]),
                    key=lambda x: RANK[x])
        cen[tuple(rs)] += 1
    return cen


def show(tag, cen):
    tot = sum(cen.values())
    print("\n" + "=" * 74)
    print("%s  --  %d distinct classes, %d terms" % (tag, len(cen), tot))
    print("=" * 74)
    for sig, c in sorted(cen.items(), key=lambda kv: (-kv[1], kv[0])):
        print("  %-46s %4d   %s"
              % (" ".join(sig), c, " ".join(TEX[s] for s in sig)))
    assert tot == 360, tot
    return tot


def main():
    summary, detail = parse_raw()
    gens, tdt, k = load_generators()
    alpha, _ = load_alpha(k)
    L = [r for r in detail if r["chir"] == "l"]
    by = {r["label"]: r for r in L}
    terms = json.load(open(CLS))["all_terms"]
    print("trilinears read from disk :", len(terms))

    c_alpha = census(terms, by, alpha, gens)
    show("PRINTED alpha (Paper 13 v3 Appendix D as printed)", c_alpha)

    c_true = census(terms, by, BETA_Y, gens)
    show("CORRECTED beta_Y (GS-orthogonal, SU(5)-normalised)", c_true)

    print("\nclass count: alpha %d -> beta_Y %d" % (len(c_alpha), len(c_true)))


if __name__ == "__main__":
    main()
