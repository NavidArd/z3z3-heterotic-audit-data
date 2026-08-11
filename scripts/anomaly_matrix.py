"""Referee-6 §22: "exactly one anomalous U(1)" -- is the full anomaly structure checked?

The paper (sec:spectrum, app:u1) prints the linear (gravitational) traces Tr Q_m and the
cubic traces Tr Q_m^3, plus, for hypercharge only, Tr Y T(G)^2 for the four non-Abelian
factors.  The referee asks for the complete anomaly matrix over all eight U(1)s, including
the mixed U(1)_m - G_j^2 anomalies and the Green-Schwarz proportionality.

Computed here from the frozen spectrum, over the 258 left-chiral multiplets:
   A_grav[m]        = sum_f dim(R_f) q^m_f                     (U(1)_m - grav^2)
   A_mixed[m][j]    = sum_f q^m_f * T(R_f^{(j)}) * dim(other)  (U(1)_m - G_j^2)
   A_cubic[m]       = sum_f dim(R_f) (q^m_f)^3                 (U(1)_m^3)
Green-Schwarz: a universal anomaly requires A_grav / (24) : A_mixed[.][j] / k_j all
proportional to the SAME vector delta_GS^m, i.e. all anomalies point along ONE U(1).

Source: spectrum/mssm61_raw_block.txt via scripts/mssm61_parse.py.  Read-only.
"""
import os, sys
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _pkg import data_path, dir_path, out_path  # noqa: F401
import mssm61_parse as P  # noqa: E402

summary, _ = P.parse_raw()
gens, tdt, k = P.load_generators()
assert sum(r["mult"] for r in summary) == 258

IDX = ["SU(4)_hid", "SU(3)_hid", "SU(3)_c", "SU(2)_L"]


def T_of(n):
    """Dynkin index of the |n|-dim rep of the factor: fundamental 1/2, sextet of SU(4) 1."""
    a = abs(n)
    if a == 1:
        return F(0)
    if a in (2, 3, 4):
        return F(1, 2)      # fundamental / antifundamental
    if a == 6:
        return F(1)         # rank-2 antisymmetric of SU(4): T = (N-2)/2 = 1
    raise ValueError(n)


def dim(rep):
    d = 1
    for x in rep:
        d *= abs(x)
    return d


A_grav = [F(0)] * 8
A_cub = [F(0)] * 8
A_mix = [[F(0)] * 4 for _ in range(8)]
for r in summary:
    d = dim(r["rep"])
    for m in range(8):
        q = r["q"][m]
        A_grav[m] += r["mult"] * d * q
        A_cub[m] += r["mult"] * d * q ** 3
        for j in range(4):
            others = d // abs(r["rep"][j]) if abs(r["rep"][j]) else d
            A_mix[m][j] += r["mult"] * q * T_of(r["rep"][j]) * others

print("Over the 258 left-chiral multiplets, dimension-weighted:\n")
print("  m :  Tr Q_m (grav)        Tr Q_m^3      " + "  ".join(f"{n:>12}" for n in IDX))
for m in range(8):
    print(f"  {m+1} : {str(A_grav[m]):>14} {str(A_cub[m]):>14}      "
          + "  ".join(f"{str(A_mix[m][j]):>12}" for j in range(4)))

print()
print("Non-zero rows (i.e. U(1)s carrying ANY of the three anomaly types):")
for m in range(8):
    nz = (A_grav[m] != 0) or (A_cub[m] != 0) or any(A_mix[m][j] != 0 for j in range(4))
    if nz:
        print(f"  U(1)_{m+1}: grav={A_grav[m]}  cubic={A_cub[m]}  mixed={[str(x) for x in A_mix[m]]}")

print()
print("Green-Schwarz universality check (Tr Q_m / 24  ==  A_mix[m][j] / k_j, k_j = 1 here):")
for m in range(8):
    if A_grav[m] or any(A_mix[m]):
        print(f"  U(1)_{m+1}:  Tr Q/24 = {A_grav[m]/24},  A_mix/k = {[str(x) for x in A_mix[m]]}")

# hypercharge
n_paper = [F(x) for x in (0, -2, 0, 0, 26, -20, 2, 2)]
beta = [n_paper[m] / k[m] for m in range(8)]
TrY = sum(beta[m] * A_grav[m] for m in range(8))
TrYG2 = [sum(beta[m] * A_mix[m][j] for m in range(8)) for j in range(4)]
TrY3 = F(0)
for r in summary:
    y = sum(beta[m] * r["q"][m] for m in range(8))
    TrY3 += r["mult"] * dim(r["rep"]) * y ** 3
print()
print(f"Hypercharge of eq:hypercharge:  Tr Y = {TrY},  Tr Y^3 = {TrY3},  "
      f"Tr Y T(G_j)^2 = {[str(x) for x in TrYG2]}")
