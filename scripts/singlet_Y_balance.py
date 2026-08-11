"""Referee-6 §4: is the Appendix-B "30 at Y=-1/3 vs 24 at Y=+1/3" statement a real
contradiction with the SMConfig1 run's balanced "75 vs 75"?

The paper (app:u1, last para of the exotics paragraph) explains the difference as the two
configurations resolving "that singlet sector with different field labellings". The referee
correctly objects that a relabelling cannot change hypercharge multiplicities.

Tested here: SMConfig1's gauge group is SU(3)_C x SU(2)_L x U(1)_Y ONLY (the hidden
SU(4)xSU(3) is broken in that vev-configuration), so its "( 1, 1)_l" rows count SM-singlet
*components* -- every component of a hidden-charged multiplet that is an SM singlet is
counted there.  Under that counting the hidden-charged SM singlets should restore the
balance exactly.  Prediction to test: 75 vs 75.

Sources (read-only):
  spectrum/mssm61_raw_block.txt  (via scripts/mssm61_parse.py)
  u1_charges/superseded_fit/hypercharge_identification.json is NOT used -- the true beta_Y of the
  paper eq:hypercharge is rebuilt here from n_m/k_m as printed in the paper.
  u1_charges/orbifolder_confirm/out_su5roots.txt (the SMConfig1 print-out)
"""
import os, sys
from collections import Counter
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _pkg import data_path, dir_path, out_path  # noqa: F401
import mssm61_parse as P  # noqa: E402

summary, detail = P.parse_raw()
gens, tdt, k = P.load_generators()

# The paper's eq:hypercharge:  beta_m = n_m / k_m, n = (0,-2,0,0,26,-20,2,2)
n_paper = [F(x) for x in (0, -2, 0, 0, 26, -20, 2, 2)]
beta = [n_paper[m] / k[m] for m in range(8)]
tY = P.t_of(beta, gens)
print("beta_Y        :", [str(x) for x in beta])
print("t_Y           :", [str(x) for x in tY])
print("t_Y.t_Y=%s  k_Y=%s   t_Y.t_1=%s" % (P.dot(tY, tY), 2 * P.dot(tY, tY), P.dot(tY, gens[0])))
assert P.dot(tY, tY) == F(5, 6) and P.dot(tY, gens[0]) == 0
print()

I4, I3H, I3C, I2 = P.I_SU4, P.I_SU3H, P.I_SU3C, P.I_SU2


def Y(rec):
    return sum(beta[m] * rec["q"][m] for m in range(8))


tot = sum(r["mult"] for r in summary)
print("left-chiral multiplets in SUMMARY block:", tot)
assert tot == 258

# ---- (A) the paper's Appendix-B table row: total gauge singlets (1,1,1,1) ----
row1111 = Counter()
for r in summary:
    if r["rep"] == (1, 1, 1, 1):
        row1111[Y(r)] += r["mult"]
print("\n(A) Appendix-B row (1,1,1,1), FULL-gauge singlets, per-multiplet count:")
for y in sorted(row1111):
    print(f"    Y={str(y):>5} : {row1111[y]}")
print("    total:", sum(row1111.values()))

# ---- (B) SM-singlet COMPONENT count: SU(3)_c and SU(2)_L singlets, weighted by
#          the dimension of the hidden representation ----
smsing = Counter()
detail_by_struct = Counter()
for r in summary:
    if abs(r["rep"][I3C]) == 1 and abs(r["rep"][I2]) == 1:
        w = abs(r["rep"][I4]) * abs(r["rep"][I3H])   # hidden dimension
        smsing[Y(r)] += r["mult"] * w
        detail_by_struct[(r["rep"], Y(r))] += r["mult"]
print("\n(B) SM-singlet COMPONENTS (SU(3)_c, SU(2)_L singlets x hidden dimension):")
for y in sorted(smsing):
    print(f"    Y={str(y):>5} : {smsing[y]}")
print("    total:", sum(smsing.values()))

print("\n   breakdown of the Y=-1/3 and Y=+1/3 component counts:")
for target in (F(-1, 3), F(1, 3)):
    print(f"   Y = {target}:")
    s = 0
    for (rep, y), m in sorted(detail_by_struct.items(), key=lambda kv: str(kv[0])):
        if y == target:
            w = abs(rep[I4]) * abs(rep[I3H])
            print(f"      rep {str(rep):<16} mult {m:>3}  x hidden-dim {w}  = {m*w}")
            s += m * w
    print(f"      TOTAL {s}")

# ---- (C) compare with the tool's SMConfig1 print-out ----
raw = open(data_path("out_su5roots.txt"),
           encoding="utf-8", errors="replace").read()
import re
print("\n(C) SMConfig1 rows with Y = +-1/3 and SM-singlet structure ( 1, 1):")
for line in raw.split("\n"):
    m = re.match(r"^\s*(\d+)\s*\(\s*1,\s*1\)_l\s+U\(1\)\s*:\s*\(\s*(-?\d+/\d+|-?\d+)\)", line)
    if m and m.group(2) in ("1/3", "-1/3"):
        print("   ", line.strip())

print("\nVERDICT:")
print("  paper's per-multiplet (1,1,1,1) row  : -1/3 x %d  vs  +1/3 x %d   (net %d)"
      % (row1111[F(-1,3)], row1111[F(1,3)], row1111[F(-1,3)] - row1111[F(1,3)]))
print("  SM-singlet component count           : -1/3 x %d  vs  +1/3 x %d   (net %d)"
      % (smsing[F(-1,3)], smsing[F(1,3)], smsing[F(-1,3)] - smsing[F(1,3)]))
