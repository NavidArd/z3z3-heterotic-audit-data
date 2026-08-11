"""Referee-6 §8: does the Appendix A sextet-operator list contradict its own prose?

Prose (paper13_v3.tex l.1088 and l.416): "in every case both antifundamental legs are
drawn from the same three T(1,2) fields {F_100, F_118, F_136}".

This script reads the frozen 360-term census and prints, for every trilinear containing
one of the three SU(4) sextets, the sector and gauge rep of each leg.

Source: operators/sp3_vf_terms.json :: terms   (frozen Stage-3 inventory)
Read-only.
"""
import json, os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _pkg import data_path
terms = json.load(open(data_path("sp3_vf_terms.json")))["terms"]

SEXTETS = {"F_53", "F_69", "F_85"}
CLAIMED = {"F_100", "F_118", "F_136"}

rows = [t for t in terms if SEXTETS & set(t["legs"])]
print(f"terms containing >=1 sextet: {len(rows)}")
print(f"terms containing >=2 sextets: {sum(1 for t in terms if len(SEXTETS & set(t['legs']))>=2)}")
print()
print(f"{'term':<9} {'legs':<28} {'reps':<34} {'sectors':<22} in-claimed-set")
for t in sorted(rows, key=lambda r: r["legs"]):
    legs = t["legs"]; reps = t["reps"]; sec = t["sectors"]
    anti = [l for l in legs if l not in SEXTETS]
    inset = [l in CLAIMED for l in anti]
    print(f"{t['term_id']:<9} {','.join(legs):<28} {','.join(reps):<34} {','.join(sec):<22} {inset}")

print()
allanti = sorted({l for t in rows for l in t["legs"] if l not in SEXTETS},
                 key=lambda s: int(s.split("_")[1]))
print("distinct non-sextet legs appearing:", allanti)
print("of these, in the claimed T(1,2) triple:", [l for l in allanti if l in CLAIMED])
print("NOT in the claimed triple            :", [l for l in allanti if l not in CLAIMED])
# sector/rep of each
info = {}
for t in rows:
    for l, r, s in zip(t["legs"], t["reps"], t["sectors"]):
        info[l] = (r, s)
print()
for l in allanti:
    print(f"  {l:<8} rep={info[l][0]:<12} sector={info[l][1]}")
