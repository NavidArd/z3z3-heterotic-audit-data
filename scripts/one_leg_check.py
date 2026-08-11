"""Referee-4 Charge A step 2, structural leg: independent recount of the non-Abelian leg content of
the 356 live trilinears of W_Y.

The claim that makes the label-level ("one scalar per multiplet") computation a CONSISTENT SLICE of
the full component-level theory at a singlets-only locus is:

    no live trilinear carries EXACTLY ONE non-Abelian-charged leg, for any of the four factors
    SU(4)_hid, SU(3)_hid, SU(3)_c, SU(2)_L.

Given that, with all charged VEVs set to zero:
  * d_I W = 0 for every charged I  (each of its terms still needs a second charged leg, which is 0),
  * every non-Abelian D-term vanishes identically,
so the charged directions are exactly stationary and the singlets-only slice contains true critical
points of the full 524-real-dimensional (label-level) AND of the component-level potential.

This recount goes back to operators/sp3_vf_terms.json term-by-term, using the rep tuples
carried on each term row, independently of the counts printed in [ref]

Read-only.  Writes nothing into the deposited data.
"""

import json
import os
from collections import Counter

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _pkg import data_path, numerics_code
d = json.load(open(data_path("sp3_vf_terms.json")))
terms = d["terms"]

live = [t for t in terms if t["amplitude_status"] == "NONZERO_at_selection_rule_level"]
dead = [t for t in terms if t["amplitude_status"] != "NONZERO_at_selection_rule_level"]
print(f"terms total {len(terms)} : live {len(live)}, eps_abc-zero {len(dead)}")

FACTORS = ["SU(4)_hid", "SU(3)_hid", "SU(3)_c", "SU(2)_L"]


def parse_rep(s):
    return tuple(int(x) for x in s.strip("()").split(","))


print()
for a, name in enumerate(FACTORS):
    hist = Counter()
    for t in live:
        n_nonsinglet = sum(1 for r in t["reps"] if abs(parse_rep(r)[a]) != 1)
        hist[n_nonsinglet] += 1
    print(f"{name:<10} legs-charged histogram over the {len(live)} live rows: "
          f"{{0: {hist[0]}, EXACTLY ONE: {hist[1]}, 2: {hist[2]}, 3: {hist[3]}}}")

# all-singlet live rows
allsing = [t for t in live
           if all(all(abs(x) == 1 for x in parse_rep(r)) for r in t["reps"])]
print(f"\nall-non-Abelian-singlet live rows: {len(allsing)}")

# and the U(1) charge sums, recomputed from the charge table
import sys  # noqa: E402
numerics_code("stage4_impl_A")
from loaders import load_charges  # noqa: E402

q, rep = load_charges()
worst = 0.0
for t in live:
    idx = [int(l.split("_")[1]) for l in t["legs"]]
    for m in range(8):
        s = sum(float(q[i][m]) for i in idx)
        worst = max(worst, abs(s))
print(f"worst |sum of U(1)_a charges over the three legs| across live rows x 8 U(1)s: {worst:.6g}")
