"""Referee-4 Charge C(b): does positive-definiteness of the FULL 262x262 truncated Kahler metric
fail at large matter fields because of the mixed blocks K_{T_a Ibar} = (d_T Z_I) Phibar_I ?

The referee's charge is that the mixed moduli-matter blocks spoil positivity (Schur complement), so
that hypothesis (H2) of Theorem thm:vpos ("K_{IJbar} positive definite") -- which the Cauchy-Schwarz
step needs -- has an undeclared domain of validity.

Analytic answer, checked numerically here.  With [ref]

    K_{Phi_I Phibar_J} = delta_IJ Z_I,        Z_I = prod_a y_a^{n_I^(a)},  n_I^(a) <= 0 (branch beta)
    K_{T_a Phibar_I}   = Z_I n_I^(a) (-i/y_a) Phi_I
    K_{T_a Tbar_b}     = delta_ab/y_a^2 + (delta_GS pieces)
                         + sum_I |Phi_I|^2 Z_I [ n^(a) n^(b)/(y_a y_b) - delta_ab n^(a)/y_a^2 ]

the Schur complement of the (positive) diagonal matter block on the T-block is

    S_ab = delta_ab/y_a^2 + (delta_GS) - delta_ab sum_I |Phi_I|^2 Z_I n_I^(a) / y_a^2,

i.e. the mixed blocks cancel the ONLY matter term of K_{T Tbar} that could be indefinite, and the
survivor has -n_I^(a) >= 0.  So the full metric is positive definite for ALL matter values in this
truncation -- positivity does not degrade with |Phi|, it IMPROVES.  This script confirms that by
direct eigenvalue computation on the frozen implementation-A metric, scanning |Phi| far beyond the
range where the quadratic truncation of K is valid.

Read-only: imports the frozen stage4_impl_A modules; writes nothing into the deposited data.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _pkg import numerics_code
numerics_code("stage4_impl_A")

from kahler import KahlerGeometry  # noqa: E402
from loaders import IDX_PHI0, ModelData  # noqa: E402

m = ModelData()
kg = KahlerGeometry(m.n, delta_GS=(0.0, 0.0, 0.0))

S = 2.5j
T = [1.5j, 1.8j, 2.2j]
rng = np.random.default_rng(4)
dirn = rng.normal(size=258) + 1j * rng.normal(size=258)
dirn /= np.abs(dirn).max()

print(f"{'|Phi|max':>10} {'min eig K':>14} {'min eig Schur(T)':>18} {'min eig matter':>16}")
for scale in [0.0, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0]:
    Phi = scale * dirn
    A = kg.metric(S, T, Phi)
    ev = np.linalg.eigvalsh(A)
    # Schur complement of the matter block onto {S, T_1..T_3}
    Amm = A[IDX_PHI0:, IDX_PHI0:]
    Aqm = A[:IDX_PHI0, IDX_PHI0:]
    Sch = A[:IDX_PHI0, :IDX_PHI0] - Aqm @ np.linalg.solve(Amm, Aqm.conj().T)
    evS = np.linalg.eigvalsh(Sch)
    evM = np.linalg.eigvalsh(Amm)
    print(f"{np.abs(Phi).max():>10.3g} {ev.min():>14.6e} {evS.min():>18.6e} {evM.min():>16.6e}")

print()
print("Interpretation: if min eig K stays > 0 and the Schur minimum does not decrease with |Phi|,")
print("the mixed blocks do NOT spoil positivity and (H2) holds on the whole patch of this truncation.")
