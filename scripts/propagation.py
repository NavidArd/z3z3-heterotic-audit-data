"""
Propagation: what changes in Paper 13 v3 when the printed alpha is replaced by
the unique Green-Schwarz-orthogonal embedding beta''.

Prints, for every field the paper names by label in its flavour, top-Yukawa,
sextet and exotic discussions, the gauge structure and the hypercharge under
both embeddings, together with the Standard Model role each embedding assigns.
Also reports how many of the 209 SM-structure fields change role at all, and
re-tests the literal sentence of Appendix C ("No structure returns a value
outside this list") against the printed table.

Run from this directory.
"""

from collections import defaultdict
from fractions import Fraction as F

from mssm61_parse import parse_raw, load_generators, load_alpha, dot, dim
from tierB_search import TIER_B

BETA2 = [F(0), F(-1, 6), F(0), F(-1, 156), F(1, 182), F(1, 42),
         F(-1, 10), F(-1, 15)]

# The labels Paper 13 v3 names explicitly.
NAMED = {
    "F_1": "hidden (4bar,1) of the unliftable-slot argument",
    "F_2": "sec.W360 untwisted", "F_3": "sec.W360 untwisted",
    "F_4": "H_d leg of the down and lepton Yukawas (sec.perm)",
    "F_5": "sec.rank", "F_6": "total gauge singlet (sec.rank)",
    "F_7": "sec.W360", "F_8": "sec.W360", "F_9": "sec.W360",
    "F_10": "sec.W360", "F_11": "(4bar,1) (sec.unliftable)",
    "F_12": "(1,3) hidden triplet (sec.unliftable)",
    "F_13": "Q or H_u leg of the sole up-type trilinear (sec.top)",
    "F_14": "leg of the sole up-type trilinear (sec.top)",
    "F_15": "leg of the sole up-type trilinear (sec.top)",
    "F_53": "SU(4) sextet", "F_69": "SU(4) sextet", "F_85": "SU(4) sextet",
    "F_100": "(4bar,1) T(1,2)", "F_118": "(4bar,1) T(1,2)",
    "F_136": "(4bar,1) T(1,2)",
    "F_109": "down Yukawa leg", "F_157": "down Yukawa leg",
    "F_145": "down Yukawa leg", "F_172": "down Yukawa leg",
    "F_127": "down Yukawa leg", "F_187": "down Yukawa leg",
    "F_111": "lepton Yukawa leg", "F_158": "lepton Yukawa leg",
    "F_129": "lepton Yukawa leg", "F_188": "lepton Yukawa leg",
    "F_147": "lepton Yukawa leg", "F_173": "lepton Yukawa leg",
}

ROLE = {
    ((1, 1, 3, 2), F(1, 6)): "Q",
    ((1, 1, -3, 2), F(-1, 6)): "Qbar / X exotic",
    ((1, 1, 3, 2), F(-1, 6)): "X-type (3,2)_{-1/6}",
    ((1, 1, -3, 2), F(1, 6)): "Xbar-type",
    ((1, 1, -3, 1), F(-2, 3)): "u^c",
    ((1, 1, -3, 1), F(1, 3)): "d^c",
    ((1, 1, 3, 1), F(2, 3)): "u^c-bar",
    ((1, 1, 3, 1), F(-1, 3)): "d^c-bar",
    ((1, 1, 1, 2), F(-1, 2)): "L / H_d",
    ((1, 1, 1, 2), F(1, 2)): "H_u / Lbar",
    ((1, 1, 1, 1), F(1)): "e^c",
    ((1, 1, 1, 1), F(-1)): "e^c-bar",
    ((1, 1, 1, 1), F(0)): "neutral singlet",
}


def role(rep, y):
    return ROLE.get((rep, y), "hidden / exotic  Y=%s" % y)


def main():
    summary, detail = parse_raw()
    gens, tdt, k = load_generators()
    alpha, n = load_alpha(k)
    L = [r for r in detail if r["chir"] == "l"]
    by = {r["label"]: r for r in L}

    print("field   structure          Y(alpha)  role(alpha)          "
          "Y(beta'')  role(beta'')")
    print("-" * 104)
    for lab in sorted(NAMED, key=lambda s: int(s[2:])):
        r = by[lab]
        ya, yb = dot(r["q"], alpha), dot(r["q"], BETA2)
        print("%-7s %-18s %-9s %-20s %-10s %s"
              % (lab, str(r["rep"]), str(ya), role(r["rep"], ya),
                 str(yb), role(r["rep"], yb)))
    print("-" * 104)

    sm = [r for r in L if r["rep"] in TIER_B or r["rep"] == (1, 1, 1, 1)]
    changed = [r for r in sm if dot(r["q"], alpha) != dot(r["q"], BETA2)]
    print("\nSM-structure fields                 : %d" % len(sm))
    print("fields whose hypercharge changes    : %d" % len(changed))
    print("fields whose hypercharge is unchanged: %d" % (len(sm) - len(changed)))

    # Appendix C's literal claim
    printed_list = {F(1, 6), F(-2, 3), F(1, 3), F(1, 2), F(-1, 2), F(-1, 6),
                    F(-1), F(0), F(1)}
    print("\nAppendix C prints five structures; the union of the values it lists is")
    print("   %s" % sorted(str(x) for x in printed_list))
    struct = defaultdict(set)
    for r in L:
        struct[r["rep"]].add(dot(r["q"], alpha))
    missing = []
    for rep in sorted(struct):
        if rep[0] == 1 and rep[1] == 1:
            out = sorted(v for v in struct[rep] if v not in printed_list)
            if out:
                missing.append((rep, out, sum(1 for r in L if r["rep"] == rep)))
    for rep, out, cnt in missing:
        print("   structure %-14s (%d states) returns %s -- NOT in the printed list"
              % (str(rep), cnt, [str(x) for x in out]))
    if missing:
        print("   => the sentence 'No structure returns a value outside this list'")
        print("      is false as written, independently of the anomaly question.")


if __name__ == "__main__":
    main()
