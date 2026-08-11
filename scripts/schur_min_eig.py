"""Referee-6 §10: is rem:schur's claim

    "the smallest eigenvalue of the full metric is pinned at the dilaton value y_S^{-2}
     independently of Phi"

true?  The referee says a positive Schur complement proves positive definiteness but does
not determine the smallest eigenvalue of the full matrix, and that the matter eigenvalues
Z_I(T,Tbar) can become small as the Kahler moduli vary.

This scans the SAME frozen implementation-A metric used by scripts/schur_positivity.py
over the (Im S, Im T_a) domain the paper itself quotes for the 32 established loci
(sec:flat: Im T_a in [0.88, 4.00], Im S in [0.65, 6.00]) and compares

    min eig( full K )      vs      y_S^{-2} = (2 Im S)^{-2}.

Read-only; imports the frozen stage4_impl_A modules.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _pkg import numerics_code
numerics_code("stage4_impl_A")
from kahler import KahlerGeometry            # noqa: E402
from loaders import IDX_PHI0, ModelData      # noqa: E402

m = ModelData()
kg = KahlerGeometry(m.n, delta_GS=(0.0, 0.0, 0.0))

rng = np.random.default_rng(6)
dirn = rng.normal(size=258) + 1j * rng.normal(size=258)
dirn /= np.abs(dirn).max()

print("Domain of the 32 established loci (paper sec:flat): Im T_a in [0.88,4.00], Im S in [0.65,6.00]")
print()
print(f"{'Im S':>6} {'Im T (all)':>11} {'|Phi|max':>9} {'y_S^-2':>13} {'min eig K':>13} "
      f"{'min eig matter':>15}  claim holds?")
bad = 0
for imS in (0.65, 1.0, 2.5, 4.0, 6.0):
    for imT in (0.88, 1.5, 2.5, 4.0):
        for scale in (0.0, 0.3):
            S = 1j * imS
            T = [1j * imT] * 3
            Phi = scale * dirn
            A = kg.metric(S, T, Phi)
            ev = np.linalg.eigvalsh(A)
            evM = np.linalg.eigvalsh(A[IDX_PHI0:, IDX_PHI0:])
            ys2 = 1.0 / (2 * imS) ** 2
            ok = abs(ev.min() - ys2) < 1e-10 * max(1.0, ys2)
            bad += (not ok)
            print(f"{imS:>6.2f} {imT:>11.2f} {scale:>9.2f} {ys2:>13.6e} {ev.min():>13.6e} "
                  f"{evM.min():>15.6e}  {'YES' if ok else 'NO'}")
print()
print(f"points where 'min eig = y_S^-2' FAILS: {bad} of 40")

# The structural statement that IS true
print()
print("What is structurally true (checked): K is block-diagonal in S, so y_S^-2 IS an")
print("eigenvalue; and the Schur complement onto {S,T} is positive definite for all Phi.")
S, T = 1j * 2.5, [1j * 2.5] * 3
A = kg.metric(S, T, 0.3 * dirn)
print("  |K_{S,rest}| max off-diagonal in the S row:",
      float(np.abs(np.delete(A[0, :], 0)).max()))
ev = np.linalg.eigvalsh(A)
print("  is y_S^-2 = %.6e in the spectrum? %s" % (1/(2*2.5)**2,
      bool(np.min(np.abs(ev - 1/(2*2.5)**2)) < 1e-12)))
