"""Referee-6 §7 and §5.

§7  Paper sec:unliftable: "<F_12> Higgses SU(3)_hid, which then neither confines nor
    condenses."  A fundamental vev in SU(3) breaks SU(3) -> SU(2), not to nothing.
    Here: the exact SU(3)_hid matter content from the frozen spectrum, its decomposition
    under the unbroken SU(2), and b_0(SU(2)) with that content.

§5  b_L(SU(3)_hid) at renormalizable order.  Paper eq:blrenorm quotes b_L = (5, -3) and
    flags only the FIRST entry as an upper bound.  rank M_{SU(3)} <= 1 is itself an upper
    bound, so b_L(SU(3)) is an upper bound too.  Both endpoints are computed here.

Source: spectrum/mssm61_raw_block.txt via scripts/mssm61_parse.py.  Read-only.
"""
import os, sys
from collections import Counter
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _pkg import data_path, dir_path, out_path  # noqa: F401
import mssm61_parse as P  # noqa: E402

summary, _ = P.parse_raw()
I4, I3H = P.I_SU4, P.I_SU3H

# ---------------- SU(3)_hid content, per field and slot-weighted ----------------
fields3 = Counter()
for r in summary:
    if abs(r["rep"][I3H]) == 3:
        fields3[r["rep"]] += r["mult"]
print("SU(3)_hid-charged multiplets (rep tuple -> multiplicity):")
slots3 = 0
for rep, mult in sorted(fields3.items(), key=str):
    cross = abs(rep[I4])          # eq:crossfactor weight: dim of the OTHER factors
    print(f"   {str(rep):<18} mult {mult:>3}   slot weight {cross}  -> {mult*cross} slots")
    slots3 += mult * cross
print("   total SU(3)_hid slots (3 and 3bar together):", slots3, " -> 13 + 13 =", slots3)
assert slots3 == 26

# ---------------- Higgsing SU(3) -> SU(2) by a fundamental vev ----------------
# every 3 and every 3bar of SU(3) decomposes as 2 + 1 under the unbroken SU(2).
doublets = slots3                      # one SU(2) doublet per SU(3) (anti)fundamental slot
eaten = 8 - 3                          # broken generators; 5 chiral multiplets eaten
print()
print("Higgsing by <F_12>, F_12 = (1,3,1,1)  [an SU(3)_hid fundamental]:")
print("   SU(3) -> SU(2)  (a single fundamental vev leaves an SU(2) stabiliser)")
print(f"   SU(2) doublets before eating : {doublets}")
print(f"   broken generators (eaten)    : {eaten}  (one doublet + part of a singlet)")
d_eff = doublets - 2                   # the vev's own doublet is eaten (2 components)
for lab, nd in (("all slots", doublets), ("minus the eaten doublet", doublets - 1)):
    b0 = 3 * 2 - F(1, 2) * nd
    print(f"   b_0(SU(2)) with {lab:<24} = 6 - (1/2)*{nd} = {b0}")
print("   => b_0(SU(2)) < 0 either way: the unbroken SU(2) is INFRARED-FREE with the")
print("      residual matter.  The conclusion survives; the paper's stated REASON does not.")

# ---------------- §5: b_L(SU(3)_hid) endpoints ----------------
print()
print("§5  b_L(SU(3)_hid) = 3*C2 - sum_R T_R n_R = 9 - (1/2)*(13-r) - (1/2)*(13-r) = 9 - (13-r)")
for r in (0, 1):
    print(f"   rank M_SU(3) = {r}:  N_f = {13-r},  sum T_R = {13-r},  b_L = {9-(13-r)}")
print("   census gives rank <= 1, so b_L(SU(3)) <= -3, with -4 if the single allowed")
print("   mass term has a vanishing coefficient.  Both entries of eq:blrenorm are UPPER BOUNDS.")
print()
print("§5  b_L(SU(4)_hid) = 12 - [ (1/2)(13-r) + (1/2)(13-r) + 1*3 ] = 12 - (16-r)")
for r in (8, 9):
    print(f"   rank M_SU(4) = {r}: sum T_R = {16-r}, b_L = {12-(16-r)}")
