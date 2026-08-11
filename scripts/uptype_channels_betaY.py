"""
Referee-7 charge 2.18, part 2.

Under the paper's own Green-Schwarz-orthogonal embedding beta_Y (paper13 v3 eq.
in App. C, l.1224), enumerate every left-chiral state that can play u^c, H_u, Q
and a genuine SM singlet, with sectors -- and re-test the four- and
five-point up-type channels leg by leg.
"""
import os, sys
from collections import defaultdict
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _pkg import data_path, dir_path, out_path  # noqa: F401
from mssm61_parse import parse_raw, load_generators, load_alpha, dot
from reclassify_360 import role_of

BETA_Y = [F(0), F(-1, 6), F(0), F(0), F(1, 28), F(-1, 84), F(1, 20), F(1, 30)]

def main():
    summary, detail = parse_raw()
    gens, tdt, k = load_generators()
    L = [r for r in detail if r["chir"] == "l"]
    byrole = defaultdict(list)
    for r in L:
        y = dot(BETA_Y, r["q"])
        byrole[role_of(tuple(r["rep"]), y)].append((r["label"], r.get("sector", "?")))
    for role in ("Q", "u^c", "Hu", "Hd/L", "d^c", "e^c"):
        v = byrole[role]
        secs = sorted(set(s for _, s in v))
        print("%-6s : %2d states, sectors %s" % (role, len(v), secs))
        print("         %s" % ", ".join("%s@%s" % t for t in v))
    print("\nsinglets (Y=0): %d" % len(byrole["singlet"]))

    print("\n--- up-type channels re-tested at beta_Y ---")
    by_label = {r["label"]: r for r in L}
    chans = {
        "4pt all-chiral (paper 8.1)": ["F_157", "F_203", "F_152", "F_54"],
        "4pt chiral-Q + vectorlike u^c/H_u": ["F_157", "F_15", "F_14", "F_113"],
        "5pt documented channel": ["F_157", "F_159", "F_14", "F_112", "F_113"],
        "5pt (g=1 partner)": ["F_172", "F_174", "F_14", "F_131", "F_148"],
        "5pt (g=2 partner)": ["F_187", "F_189", "F_14", "F_130", "F_149"],
    }
    for tag, legs in chans.items():
        out = []
        for l in legs:
            r = by_label.get(l)
            if r is None:
                out.append("%s=MISSING" % l); continue
            y = dot(BETA_Y, r["q"])
            out.append("%s@%s:%s(Y=%s)" % (l, r.get("sector", "?"),
                                           role_of(tuple(r["rep"]), y), y))
        tot = sum((dot(BETA_Y, by_label[l]["q"]) for l in legs if l in by_label), F(0))
        print("%-36s sumY=%-4s  %s" % (tag, tot, "  ".join(out)))

if __name__ == "__main__":
    main()
