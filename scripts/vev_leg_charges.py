"""Referee-6 §6: does the hidden-sector mass analysis need SM-singlet, not merely
hidden-neutral, vevs?

The decoupling argument (sec:decoupling) allows arbitrary HIDDEN-NEUTRAL vevs.  The referee
notes that a hidden-neutral field can still carry hypercharge (or SU(2)_L / SU(3)_c), so a
vev realising a rank would break the observable group.  This lists, for every renormalizable
trilinear that supplies a hidden mass term, the leg that must acquire the vev and its full
gauge quantum numbers including Y under eq:hypercharge.

Sources (read-only): operators/sp3_vf_terms.json, spectrum/mssm61_raw_block.txt
"""
import json, os, sys
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _pkg import data_path, dir_path, out_path  # noqa: F401
import mssm61_parse as P  # noqa: E402

terms = json.load(open(data_path("sp3_vf_terms.json")))["terms"]
summary, detail = P.parse_raw()
gens, tdt, k = P.load_generators()
n_paper = [F(x) for x in (0, -2, 0, 0, 26, -20, 2, 2)]
beta = [n_paper[m] / k[m] for m in range(8)]

# label -> (rep, Y) from the DETAIL block (left-chiral rows carry F_n labels)
info = {}
for r in detail:
    if r["label"] and r["label"].startswith("F_"):
        info[r["label"]] = (r["rep"], sum(beta[m] * r["q"][m] for m in range(8)), r["sector"])
print("labelled left-chiral fields parsed:", len(info))

I4, I3H, I3C, I2 = P.I_SU4, P.I_SU3H, P.I_SU3C, P.I_SU2


def is_hidden_singlet(rep):
    return abs(rep[I4]) == 1 and abs(rep[I3H]) == 1


def is_sm_singlet(rep, y):
    return abs(rep[I3C]) == 1 and abs(rep[I2]) == 1 and y == 0


def cls(lab):
    if lab not in info:
        return None
    rep, y, sec = info[lab]
    return rep, y, sec


print()
print("=== SU(3)_hid mass terms: (3)(3bar)(x) — the third leg carries the vev ===")
n3 = 0
for t in terms:
    reps = [info[l][0] if l in info else None for l in t["legs"]]
    if None in reps:
        continue
    n3_legs = [i for i, r in enumerate(reps) if abs(r[I3H]) == 3]
    if len(n3_legs) == 2 and reps[n3_legs[0]][I3H] * reps[n3_legs[1]][I3H] < 0:
        others = [i for i in range(3) if i not in n3_legs]
        if not others:
            continue
        j = others[0]
        lab = t["legs"][j]
        rep, y, sec = info[lab]
        n3 += 1
        print(f"  {t['term_id']}  {','.join(t['legs']):<24} vev leg {lab:<7} rep {str(rep):<14} "
              f"Y={str(y):>5} sector {sec:<8} hidden-singlet={is_hidden_singlet(rep)} "
              f"SM-singlet={is_sm_singlet(rep,y)}")
print(f"  total SU(3)_hid bilinear-generating trilinears: {n3}")

print()
print("=== SU(4)_hid mass terms: (4)(4bar)(x) ===")
n4 = 0
for t in terms:
    reps = [info[l][0] if l in info else None for l in t["legs"]]
    if None in reps:
        continue
    f4 = [i for i, r in enumerate(reps) if abs(r[I4]) == 4]
    if len(f4) == 2 and reps[f4[0]][I4] * reps[f4[1]][I4] < 0:
        others = [i for i in range(3) if i not in f4]
        if not others:
            continue
        j = others[0]
        lab = t["legs"][j]
        rep, y, sec = info[lab]
        n4 += 1
        print(f"  {t['term_id']}  {','.join(t['legs']):<24} vev leg {lab:<7} rep {str(rep):<14} "
              f"Y={str(y):>5} sector {sec:<8} hidden-singlet={is_hidden_singlet(rep)} "
              f"SM-singlet={is_sm_singlet(rep,y)}")
print(f"  total SU(4)_hid bilinear-generating trilinears: {n4}")

print()
print("=== how many of the 258 are hidden-neutral but NOT SM-singlets? ===")
hn_not_sm = 0
hn = 0
for r in summary:
    y = sum(beta[m] * r["q"][m] for m in range(8))
    if is_hidden_singlet(r["rep"]):
        hn += r["mult"]
        if not is_sm_singlet(r["rep"], y):
            hn_not_sm += r["mult"]
print(f"  hidden-neutral multiplets            : {hn}")
print(f"  of those, NOT full SM singlets       : {hn_not_sm}")
print(f"  fully neutral (hidden + SM singlets) : {hn - hn_not_sm}")
