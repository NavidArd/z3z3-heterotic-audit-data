"""
[ref] v2 acceptance -- Implementation A (contract v2, W4) evaluator.

Runs in its own process (both twins define modules named `potential` and `theta`, so they
must never share an interpreter).  Loads `battery_points.npz`, evaluates Implementation A's
V_F, V_D, V, the analytic gradients and the diagnostic scalars at every point, and writes
`battery_A_v2.npz`.

Nothing here computes physics: every number comes from Implementation A's own routines
(`Potential.pieces`, `Potential.grad_V_F`, `Potential.grad`, `VD.V`, `crosschecks.C1`).
"""

import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IMPL = os.path.normpath(os.path.join(HERE, "..", "stage4_impl_A"))
sys.path.insert(0, IMPL)

import crosschecks as CC                                     # noqa: E402
from kahler import KahlerGeometry                            # noqa: E402
from loaders import ModelData, N_COORDS                      # noqa: E402
from potential import Potential                              # noqa: E402
from superpotential import ADSTerm, Superpotential, TermTable  # noqa: E402
from vd import VD                                            # noqa: E402


def main():
    d = np.load(os.path.join(HERE, "battery_points.npz"), allow_pickle=False)
    S, T, Phi, dGS = d["S"], d["T"], d["Phi"], d["delta_GS"]
    u12 = [str(x) for x in d["u12"]]
    n = len(S)

    model = ModelData(adopted_rule="W4")
    table = TermTable(model.sp3)
    Wobj = Superpotential(table, s_ADS=0,
                          ads=ADSTerm(k4=1.0, c4=(0, 0, 0), M_s=1.0, mfrak=1e-3))

    cache = {}

    def build(dgs, arrangement):
        key = (tuple(np.round(dgs, 15)), arrangement)
        if key not in cache:
            kg = KahlerGeometry(model.n, delta_GS=tuple(dgs))
            vd = VD(model, delta_GS=tuple(dgs), u12=arrangement)
            cache[key] = (kg, Potential(kg, Wobj, vd), vd)
        return cache[key]

    out = {k: np.zeros(n) for k in
           ("K", "eK", "G", "V_F", "V_D", "V", "min_eig", "C1a", "C1T", "C1c",
            "reading_b", "kappa_FI", "Y", "sigma", "VF_at_W1")}
    out["W"] = np.zeros(n, dtype=complex)
    grad_VF = np.zeros((n, N_COORDS), dtype=complex)
    grad_V = np.zeros((n, N_COORDS), dtype=complex)
    Dab = np.zeros((n, 8))
    Dna_norm = np.zeros((n, 4))
    fail = []

    for i in range(n):
        kg, pot, vd = build(dGS[i], u12[i])
        try:
            c = pot.pieces(S[i], T[i], Phi[i])
            A = c["A"]
            y = np.array([2.0 * S[i].imag] + [2.0 * t.imag for t in T[i]])
            vdv = vd.V(S[i], T[i], Phi[i])
            dab, dna = vd.D_terms(y, Phi[i])
            kap, Y = vd.kappa_FI(y)
            c1 = CC.C1(kg, S[i], T[i], Phi[i])
            Kg = c["Kg"]
            Ainv_Kg = np.linalg.solve(A, Kg)
            out["K"][i] = c["K"]
            out["eK"][i] = c["eK"]
            out["W"][i] = c["W"]
            out["G"][i] = c["G"]
            out["V_F"][i] = c["V_F"]
            out["V_D"][i] = vdv
            out["V"][i] = c["V_F"] + vdv
            out["min_eig"][i] = float(np.linalg.eigvalsh(A).min())
            out["C1a"][i] = c1["C-1a"]
            out["C1T"][i] = c1["C-1T"]
            out["C1c"][i] = c1["C-1c"]
            out["reading_b"][i] = c1["reading_b_NOT_the_contract"]
            out["kappa_FI"][i] = kap
            out["Y"][i] = Y
            out["sigma"][i] = float(np.sum(vd.Z(y) * np.abs(Phi[i]) ** 2))
            out["VF_at_W1"][i] = float(c["eK"] * (np.real(np.vdot(Kg, Ainv_Kg)) - 3.0))
            grad_VF[i] = pot.grad_V_F(S[i], T[i], Phi[i], cache=c)
            grad_V[i] = pot.grad(S[i], T[i], Phi[i])
            Dab[i] = dab
            Dna_norm[i] = [float(np.linalg.norm(x)) for x in dna]
        except Exception as e:                                   # noqa: BLE001
            fail.append((i, repr(e)))
            for k in out:
                out[k][i] = np.nan

    np.savez_compressed(os.path.join(HERE, "battery_A_v2.npz"),
                        grad_VF=grad_VF, grad_V=grad_V, Dab=Dab, Dna_norm=Dna_norm, **out)
    print("Implementation A (v2): %d points evaluated, %d failures" % (n, len(fail)))
    for i, e in fail[:10]:
        print("   FAIL %d: %s" % (i, e))


if __name__ == "__main__":
    main()
