"""
[ref] v2 acceptance -- Implementation B (contract v2, W4) evaluator.

Runs in its own process (see eval_A.py).  Loads `battery_points.npz`, evaluates
Implementation B's V_F, V_D, V, the analytic gradients and the diagnostic scalars at every
point, and writes `battery_B_v2.npz`.

Every number comes from Implementation B's own routines (`Model.evaluate`, `Model.grad_V_F`,
`Model.grad_V_D`, `checks.noscale`, `checks.V_F_at_constant_W`).

One harness choice, recorded: the U12 `M_s` arrangement is passed to B as
`kappa_scale = (M_s/M_P)^2 = (1.7e-2)^2`, the same literal Implementation A hard-codes as
`vd.MS_OVER_MP`.  Both reproduce sp2 section 5.3's quoted `kappa = 3.7e-5` against the
`M_P` arrangement's `0.127`.  See the [ref] review, minor flag MF-3.
"""

import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IMPL = os.path.normpath(os.path.join(HERE, "..", "stage4_impl_B"))
sys.path.insert(0, IMPL)

from checks import V_F_at_constant_W, noscale       # noqa: E402
from frozen_inputs import load_spectrum, N_COORD    # noqa: E402
from potential import Model, Params, Point          # noqa: E402

MS_OVER_MP_SQ = (1.7e-2) ** 2


def main():
    d = np.load(os.path.join(HERE, "battery_points.npz"), allow_pickle=False)
    S, T, Phi, dGS = d["S"], d["T"], d["Phi"], d["delta_GS"]
    u12 = [str(x) for x in d["u12"]]
    n = len(S)

    spec = load_spectrum(adopted_rule="W4")

    out = {k: np.zeros(n) for k in
           ("K", "eK", "G", "V_F", "V_D", "V", "min_eig", "C1a", "C1T", "C1c",
            "reading_b", "kappa_FI", "Y", "sigma", "VF_at_W1")}
    out["W"] = np.zeros(n, dtype=complex)
    grad_VF = np.zeros((n, N_COORD), dtype=complex)
    grad_V = np.zeros((n, N_COORD), dtype=complex)
    Dab = np.zeros((n, 8))
    Dna_norm = np.zeros((n, 4))
    fail = []

    _NA = ("SU(4)_hid", "SU(3)_hid", "SU(3)_c", "SU(2)_L")

    for i in range(n):
        params = Params(delta_GS=np.asarray(dGS[i], dtype=float),
                        kappa_scale=1.0 if u12[i] == "M_P" else MS_OVER_MP_SQ)
        model = Model(spec, params)
        pt = Point(complex(S[i]), np.asarray(T[i], dtype=complex),
                   np.asarray(Phi[i], dtype=complex))
        try:
            ev = model.evaluate(pt)
            ns = noscale(ev)
            out["K"][i] = ev.K
            out["eK"][i] = float(np.exp(ev.K))
            out["W"][i] = ev.W
            out["G"][i] = ev.G
            out["V_F"][i] = ev.V_F
            out["V_D"][i] = ev.V_D
            out["V"][i] = ev.V
            out["min_eig"][i] = float(np.linalg.eigvalsh(ev.K_metric).min())
            out["C1a"][i] = ns["C1a"]
            out["C1T"][i] = ns["C1T"]
            out["C1c"][i] = ns["C1c"]
            out["reading_b"][i] = ns["reading_b"]
            out["kappa_FI"][i] = ev.kappa_FI
            out["Y"][i] = ev.Y
            out["sigma"][i] = float(np.sum(ev.Z * np.abs(pt.Phi) ** 2))
            out["VF_at_W1"][i] = V_F_at_constant_W(ev)
            grad_VF[i] = model.grad_V_F(ev)
            grad_V[i] = model.grad_V(ev)
            Dab[i] = ev.D_abelian
            Dna_norm[i] = [float(np.linalg.norm(ev.D_nonabelian[f])) for f in _NA]
        except Exception as e:                                   # noqa: BLE001
            fail.append((i, repr(e)))
            for k in out:
                out[k][i] = np.nan

    np.savez_compressed(os.path.join(HERE, "battery_B_v2.npz"),
                        grad_VF=grad_VF, grad_V=grad_V, Dab=Dab, Dna_norm=Dna_norm, **out)
    print("Implementation B (v2): %d points evaluated, %d failures" % (n, len(fail)))
    for i, e in fail[:10]:
        print("   FAIL %d: %s" % (i, e))


if __name__ == "__main__":
    main()
