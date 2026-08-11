"""Stage 5 -- the analytic backbone at `Phi = 0`, run in EITHER frozen implementation.

The whole `Phi = 0` locus is treated as one object.  For a grid of moduli, both `U12` kappa_FI
arrangements and `delta_GS^a = 0` / `!= 0`, this measures:

  * `V`, against the closed form derived here and NOT taken from any document:
        `W_Y` is a homogeneous cubic in Phi with no moduli-only piece, so `W = D_I W = V_F = 0`
        identically at `Phi = 0`; the eight `D_a` reduce to `D_X = kappa_FI` and the non-abelian
        `D_A^alpha` vanish, hence
            V(Phi = 0) = 1/2 g_X^2 kappa_FI^2,  g_X^2 = 1/(k_X Im S),
                         kappa_FI = c_U12 * delta_GS^X / Y,  Y = 2 Im S + (1/8pi^2) sum_a d_a ln y_a.
        At `delta_GS^a = 0` this is EXACTLY  V = c^2 (delta_GS^X)^2 / (8 k_X) * (Im S)^{-3}.
  * the gradient, component by component -- the claim under test being that `dV/dT_a` and
    `dV/dPhi_I` are EXACTLY zero at `delta_GS^a = 0` while `dV/dS` is NOT, so that no point of the
    262-coordinate `Phi = 0` slice is stationary;
  * `d^2 V_F` (the frozen structural prediction: identically zero there) and the full canonical
    spectrum, its sign census, and its comparison with the closed-form D-term spectrum
    `m_I^2 = g_X^2 kappa_FI q_I^X` -- tracked ACROSS moduli space, which is what tells whether the
    182/33/309 census at P1 is a property of the point or of the locus.

Usage:  python numerics/code/stage5/stage5_backbone.py A|B
Writes  numerics/data/stage5/backbone_<impl>.json
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json                                                            # noqa: E402
import sys                                                             # noqa: E402
import numpy as np                                                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA5 = os.path.normpath(os.path.join(HERE, "..", "..", "data", "stage5"))
MS_OVER_MP_SQ = (1.7e-2) ** 2

IM_S_GRID = [0.60, 1.00, 1.989437, 3.00, 4.50, 6.00]
T_GRID = [
    ("iso_1.3", [0.0, 0.0, 0.0], [1.3, 1.3, 1.3]),
    ("aniso_A", [0.4, -0.7, 1.3], [2.00, 1.10, 3.50]),
    ("aniso_B", [-1.5, 0.9, 0.2], [3.95, 3.37, 1.01]),
    ("wall", [0.0, 0.0, 0.0], [0.90, 0.90, 3.99]),
]
DGS_GRID = [("zero", [0.0, 0.0, 0.0]), ("nonzero", [3.0, -2.0, 5.0])]
KAPPA = [("M_P", 1.0), ("M_s", MS_OVER_MP_SQ)]


def cases():
    out = []
    for kn, ks in KAPPA:
        for tn, ReT, ImT in T_GRID:
            for dn, dgs in DGS_GRID:
                for ims in IM_S_GRID:
                    if dn == "nonzero" and (tn != "aniso_A" or ims not in (1.0, 3.0, 6.0)):
                        continue
                    out.append(dict(name=f"{kn}|{tn}|dGS_{dn}|ImS={ims:g}",
                                    kappa=kn, kscale=ks, tname=tn, ReT=ReT, ImT=ImT,
                                    dgs_name=dn, dgs=dgs, ImS=ims, ReS=0.317))
    return out


def census(vals, tol):
    v = np.asarray(vals)
    return dict(neg=int((v < -tol).sum()), zero=int((np.abs(v) <= tol).sum()),
                pos=int((v > tol).sum()))


# ------------------------------------------------------------------------------- impl B
def run_B(cs):
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "stage4_impl_B")))
    from frozen_inputs import N_FIELDS, load_spectrum
    from hessian import HessianB
    from potential import Model, Params, Point
    spec = load_spectrum(adopted_rule="W4")
    out = []
    for c in cs:
        p = Params(delta_GS=np.array(c["dgs"], float), kappa_scale=c["kscale"])
        m = Model(spec, p)
        pt = Point(c["ReS"] + 1j * c["ImS"],
                   np.array(c["ReT"]) + 1j * np.array(c["ImT"]),
                   np.zeros(N_FIELDS, dtype=complex))
        ev = m.evaluate(pt)
        g = m.grad_V(ev)
        hb = HessianB(m)
        he = hb.hessian(ev, check_domain=True, allow_outside=True)
        can = HessianB.canonical_spectrum(he)
        raw = HessianB.raw_spectrum(he)
        gcan = float(np.sqrt(max(0.0, 2.0 * np.real(np.vdot(g, ev.Kinv @ g)))))
        rec = dict(c, V=float(ev.V), V_F=float(ev.V_F), V_D=float(ev.V_D), Y=float(ev.Y),
                   kappa_FI=float(ev.kappa_FI), gX2=float(ev.g2_u1[0]),
                   absg_S=float(abs(g[0])), max_absg_T=float(np.max(np.abs(g[1:4]))),
                   max_absg_Phi=float(np.max(np.abs(g[4:]))), grad_can=gcan,
                   maxPF=float(np.max(np.abs(he.A_F))), maxQF=float(np.max(np.abs(he.B_F))),
                   can=can.tolist(), raw_min=float(raw.min()), raw_max=float(raw.max()),
                   maxD_na=float(max(np.max(np.abs(v)) if v.size else 0.0
                                     for v in ev.D_nonabelian.values())),
                   D_abelian=[float(x) for x in ev.D_abelian],
                   domain=he.domain["failed"])
        out.append(rec)
    return out, spec.q_u1[:, 0].tolist(), spec.levels_u1[0]


# ------------------------------------------------------------------------------- impl A
def run_A(cs):
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "stage4_impl_A")))
    from hessian import PotentialHessian
    from kahler import KahlerGeometry
    from loaders import ModelData
    from potential import Potential
    from superpotential import ADSTerm, Superpotential, TermTable
    from vd import VD
    model = ModelData(adopted_rule="W4")
    Wobj = Superpotential(TermTable(model.sp3), s_ADS=0,
                          ads=ADSTerm(k4=1.0, c4=(0, 0, 0), M_s=1.0, mfrak=1e-3))
    out = []
    for c in cs:
        kg = KahlerGeometry(model.n, delta_GS=tuple(c["dgs"]))
        vd = VD(model, delta_GS=tuple(c["dgs"]), u12=c["kappa"])
        pot = Potential(kg, Wobj, vd)
        ph = PotentialHessian(pot)
        S = c["ReS"] + 1j * c["ImS"]
        T = np.array(c["ReT"]) + 1j * np.array(c["ImT"])
        Phi = np.zeros(258, dtype=complex)
        pieces = pot.pieces(S, T, Phi)
        VD_val = vd.V(S, T, Phi)
        g = pot.grad(S, T, Phi)
        res = ph.hessian(S, T, Phi, gates=False, canonical=True)
        PF, QF, _ = ph.blocks_VF(S, T, Phi)
        A = pieces["A"]
        gcan = float(np.sqrt(max(0.0, 2.0 * np.real(np.vdot(g, np.linalg.solve(A, g))))))
        y = kg.y(S, T)
        kap, Y = vd.kappa_FI(y)
        Dt = vd.D_terms(y, Phi)
        Dab = Dt[0] if isinstance(Dt, tuple) else Dt
        rec = dict(c, V=float(pieces["V_F"] + VD_val), V_F=float(pieces["V_F"]), V_D=float(VD_val),
                   Y=float(Y), kappa_FI=float(kap), gX2=float(vd.g2(y, T)[0]),
                   absg_S=float(abs(g[0])), max_absg_T=float(np.max(np.abs(g[1:4]))),
                   max_absg_Phi=float(np.max(np.abs(g[4:]))), grad_can=gcan,
                   maxPF=float(np.max(np.abs(PF))), maxQF=float(np.max(np.abs(QF))),
                   can=res["canonical_eigenvalues"].tolist(),
                   raw_min=float(np.min(res["raw_eigenvalues"])),
                   raw_max=float(np.max(res["raw_eigenvalues"])),
                   D_abelian=[float(x) for x in np.atleast_1d(Dab)[:8]])
        out.append(rec)
    return out, model.q[:, 0].tolist(), model.levels_u1[0]


def main():
    impl = sys.argv[1] if len(sys.argv) > 1 else "B"
    cs = cases()
    recs, qX, kX = (run_B if impl == "B" else run_A)(cs)
    qX = np.array(qX)
    # closed-form checks, done here so both implementations are held to the SAME statement
    for r in recs:
        Vclosed = 0.5 * r["gX2"] * r["kappa_FI"] ** 2
        r["V_closed_form"] = float(Vclosed)
        r["V_rel_err"] = float(abs(r["V"] - Vclosed) / max(Vclosed, 1e-300))
        if r["dgs_name"] == "zero":
            V3 = (r["kscale"] ** 2 * (0.5066059182116889 ** 2) / (8.0 * kX)) * r["ImS"] ** -3
            r["V_ImS_cubed_law"] = float(V3)
            r["V_ImS_cubed_rel"] = float(abs(r["V"] - V3) / max(V3, 1e-300))
            r["absg_S_closed"] = float(1.5 * r["V"] / r["ImS"])
            r["absg_S_rel"] = float(abs(r["absg_S"] - 1.5 * r["V"] / r["ImS"])
                                    / max(1.5 * r["V"] / r["ImS"], 1e-300))
        # closed-form D-term matter spectrum  m_I^2 = g_X^2 kappa_FI q_I^X, each twice
        pred = np.sort(np.repeat(r["gX2"] * r["kappa_FI"] * qX, 2))
        can = np.sort(np.array(r["can"]))
        # match the 516 predicted values as a sub-multiset of the 524
        used = np.zeros(len(can), bool)
        worst = 0.0
        for v in pred:
            k = int(np.argmin(np.where(used, np.inf, np.abs(can - v))))
            worst = max(worst, abs(can[k] - v))
            used[k] = True
        r["closed_form_matter_spectrum_worst_abs"] = float(worst)
        r["leftover_8"] = sorted(float(x) for x in can[~used])
        tol = 1e-14 * max(1.0, float(np.max(np.abs(can))))
        r["census"] = census(can, tol)
        r["census_tol"] = float(tol)
        r["n_exact_zero_can"] = int((np.abs(can) == 0.0).sum())
        del r["can"]
    with open(os.path.join(DATA5, f"backbone_{impl}.json"), "w", encoding="utf-8") as fh:
        json.dump(recs, fh, indent=1)
    print("impl", impl, ":", len(recs), "configurations")
    hdr = ("%-38s %12s %10s %10s %10s %10s %8s %s" %
           ("case", "V", "relV", "|g_S|", "max|g_T|", "max|g_Phi|", "maxPF", "census"))
    print(hdr)
    for r in recs:
        print("%-38s %12.5e %10.1e %10.3e %10.3e %10.3e %8.1e %s" %
              (r["name"], r["V"], r["V_rel_err"], r["absg_S"], r["max_absg_T"],
               r["max_absg_Phi"], r["maxPF"], r["census"]))


if __name__ == "__main__":
    main()
