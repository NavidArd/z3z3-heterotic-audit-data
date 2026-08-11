"""Stage 5 -- twin classification of the refined loci.

Runs in ONE implementation per process (the two trees define colliding module names).  For every
locus in `data/stage5/loci.npz` it records, from the FROZEN evaluator and the FROZEN Hessian of
that implementation:

  * `V`, `V_F`, `V_D`;
  * the UNPENALIZED gradient: the 262 holomorphic components, the real 524-norm, and the
    metric-invariant canonical norm  `sqrt(2 K^{I Jb} d_I V conj(d_J V))`;
  * the twelve `D*` domain gates at PRODUCTION levels (implementation A only -- it owns the
    twelve-gate battery), with `C-9b` detached (`[H1]`) and the gate-1/4/7 scopings (`[G5-1]`);
  * the raw and CANONICAL Hessian spectra (`H x = lambda G x`), the sign census at a stated
    tolerance, and -- the point of the exercise -- the GAUGE MODES identified explicitly and
    separated from the physical spectrum:
        the 16 gauge generators act on matter only, `delta z^I = i c_I^a z^I` with `c` the U(1)
        charge rows and the non-abelian Cartan rows; the moduli are neutral.  These vectors are
        exact null vectors of a gauge-invariant `V`, and their overlap with each eigenvector is
        measured, not assumed;
  * the MODULI-FLATNESS measurement: the generalised eigenvalues of the Hessian restricted to the
    8 real moduli coordinates (Re S, Re T_a, Im S, Im T_a) against the same restriction of the
    sigma-model metric, i.e. the curvature felt by moving the moduli alone; plus `dV/dS` and
    `dV/dT_a` themselves.  There is no `xi` coordinate in regime O (gate `D5`), so the blow-up
    directions are OUT OF SCOPE here by construction, not by omission.

Usage:  python numerics/code/stage5/stage5_classify.py A|B
Writes  numerics/data/stage5/classify_<impl>.json
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json                                                            # noqa: E402
import sys                                                             # noqa: E402
import numpy as np                                                     # noqa: E402
from scipy.linalg import eigh                                          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA5 = os.path.normpath(os.path.join(HERE, "..", "..", "data", "stage5"))
N_COORD, N_FIELDS, IDX_PHI0 = 262, 258, 4
MOD_IDX = [0, 1, 2, 3, N_COORD + 0, N_COORD + 1, N_COORD + 2, N_COORD + 3]


def gauge_vectors(charge_rows, Phi):
    """Real 524-vectors of the gauge variations  delta z^I = i c_I z^I  (matter only)."""
    out = []
    for c in charge_rows:
        dz = np.zeros(N_COORD, dtype=complex)
        dz[IDX_PHI0:] = 1j * c * Phi
        out.append(np.concatenate([dz.real, dz.imag]))
    return np.array(out).T                       # (524, n_gauge)


def analyse(H, G, gvec, grad_real, tol_rel=1e-12):
    lam, X = eigh(H, G)                          # X columns are G-orthonormal
    scale = max(1.0, float(np.max(np.abs(lam))))
    tol = tol_rel * scale
    res = dict(lam_min=float(lam.min()), lam_max=float(lam.max()),
               census=dict(neg=int((lam < -tol).sum()), zero=int((np.abs(lam) <= tol).sum()),
                           pos=int((lam > tol).sum())),
               tol=float(tol), spectrum_head=[float(v) for v in lam[:24]],
               spectrum_tail=[float(v) for v in lam[-6:]])
    keep = np.linalg.norm(gvec, axis=0) > 0
    gv = gvec[:, keep]
    res["n_gauge_generators_acting"] = int(keep.sum())
    if gv.shape[1]:
        M = gv.T @ G @ gv
        w, U = np.linalg.eigh(M)
        good = w > 1e-13 * max(w.max(), 1e-300)
        Q = gv @ (U[:, good] / np.sqrt(w[good]))          # G-orthonormal basis of the gauge span
        res["n_gauge_independent"] = int(good.sum())
        # exact-null test:  H. v = 0 for a gauge variation of a gauge-invariant V
        HQ = H @ Q
        res["max_H_dot_gauge"] = float(np.max(np.abs(HQ)))
        res["max_H_dot_gauge_rel"] = float(np.max(np.abs(HQ)) /
                                           max(float(np.max(np.abs(H))), 1e-300))
        res["gauge_grad_component"] = float(np.max(np.abs(Q.T @ grad_real)))
        ov = np.sum((Q.T @ G @ X) ** 2, axis=0)           # gauge weight of each eigenvector
        idx = np.argsort(-ov)[:int(good.sum())]
        res["gauge_mode_eigenvalues"] = sorted(float(lam[i]) for i in idx)
        res["gauge_mode_min_overlap"] = float(ov[idx].min())
        phys = np.ones(len(lam), bool)
        phys[idx] = False
        lp = lam[phys]
        res["physical"] = dict(n=int(phys.sum()), min=float(lp.min()), max=float(lp.max()),
                               census=dict(neg=int((lp < -tol).sum()),
                                           zero=int((np.abs(lp) <= tol).sum()),
                                           pos=int((lp > tol).sum())),
                               smallest_12=[float(v) for v in np.sort(lp)[:12]])
    return res


def moduli_block(H, G, grad_real):
    ix = np.ix_(MOD_IDX, MOD_IDX)
    lam = eigh(H[ix], G[ix], eigvals_only=True)
    return dict(moduli_curvatures=[float(v) for v in lam],
                max_abs=float(np.max(np.abs(lam))),
                grad_moduli=[float(v) for v in grad_real[MOD_IDX]],
                grad_moduli_norm=float(np.linalg.norm(grad_real[MOD_IDX])))


def run_B(Z, ks, patch):
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "stage4_impl_B")))
    from frozen_inputs import load_spectrum
    from hessian import HessianB
    from potential import Model, Params, Point
    spec = load_spectrum(adopted_rule="W4")
    rows = []
    for zz, k, pa in zip(Z, ks, patch):
        m = Model(spec, Params(kappa_scale=float(k)))
        pt = Point.from_vector(zz)
        ev = m.evaluate(pt)
        g = m.grad_V(ev)
        gr = np.concatenate([2 * g.real, -2 * g.imag])
        hb = HessianB(m)
        he = hb.hessian(ev, check_domain=True, allow_outside=True)
        crows = [spec.q_u1[:, a] for a in range(8)]
        for A in range(4):
            for al in range(m.na_ncartan[A]):
                crows.append(m.na_cartan[A, :, al])
        gv = gauge_vectors(crows, pt.Phi)
        r = dict(V=float(ev.V), V_F=float(ev.V_F), V_D=float(ev.V_D),
                 grad_real_norm=float(np.linalg.norm(gr)),
                 grad_can=float(np.sqrt(max(0.0, 2 * np.real(np.vdot(g, ev.Kinv @ g))))),
                 grad_S=float(abs(g[0])), grad_T=[float(abs(x)) for x in g[1:4]],
                 grad_Phi_max=float(np.max(np.abs(g[4:]))),
                 maxD_abelian=float(np.max(np.abs(ev.D_abelian))),
                 maxD_na=float(max(np.max(np.abs(x)) if x.size else 0.0
                                   for x in ev.D_nonabelian.values())),
                 maxPF=float(np.max(np.abs(he.A_F))), maxQF=float(np.max(np.abs(he.B_F))),
                 domain_B=he.domain["failed"], min_eig_K=float(he.domain["min_eig_K"]),
                 max_absPhi2=float(np.max(np.abs(pt.Phi) ** 2)))
        r["hess"] = analyse(he.H_real, he.g_real, gv, gr)
        r["moduli"] = moduli_block(he.H_real, he.g_real, gr)
        rows.append(r)
    return rows


def run_A(Z, ks, patch):
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "stage4_impl_A")))
    import gates as GA
    from hessian import PotentialHessian
    from kahler import KahlerGeometry
    from loaders import ModelData
    from potential import Potential
    from superpotential import ADSTerm, Superpotential, TermTable
    from vd import VD
    model = ModelData(adopted_rule="W4")
    Wobj = Superpotential(TermTable(model.sp3), s_ADS=0,
                          ads=ADSTerm(k4=1.0, c4=(0, 0, 0), M_s=1.0, mfrak=1e-3))
    kg = KahlerGeometry(model.n, delta_GS=(0.0, 0.0, 0.0))
    rows = []
    for zz, k, pa in zip(Z, ks, patch):
        u12 = "M_P" if abs(float(k) - 1.0) < 1e-12 else "M_s"
        vd = VD(model, delta_GS=(0.0, 0.0, 0.0), u12=u12)
        pot = Potential(kg, Wobj, vd)
        ph = PotentialHessian(pot)
        S, T, Phi = complex(zz[0]), zz[1:4], zz[4:]
        pieces = pot.pieces(S, T, Phi)
        VD_val = float(vd.V(S, T, Phi))
        g = pot.grad(S, T, Phi)
        gr = np.concatenate([2 * g.real, -2 * g.imag])
        res = ph.hessian(S, T, Phi, gates=False, canonical=True)
        PF, QF, _ = ph.blocks_VF(S, T, Phi)
        rep = GA.run_domain_gates(model, kg, Wobj, pot, S, T, Phi, vd)
        crows = [model.q[:, a] for a in range(8)]
        for A in range(4):
            W = vd.wts[A]
            for al in range(W.shape[1]):
                crows.append(W[:, al])
        gv = gauge_vectors(crows, Phi)
        A_ = pieces["A"]
        r = dict(V=float(pieces["V_F"] + VD_val), V_F=float(pieces["V_F"]), V_D=VD_val,
                 grad_real_norm=float(np.linalg.norm(gr)),
                 grad_can=float(np.sqrt(max(0.0, 2 * np.real(
                     np.vdot(g, np.linalg.solve(A_, g)))))),
                 grad_S=float(abs(g[0])), grad_T=[float(abs(x)) for x in g[1:4]],
                 grad_Phi_max=float(np.max(np.abs(g[4:]))),
                 maxPF=float(np.max(np.abs(PF))), maxQF=float(np.max(np.abs(QF))),
                 gates_ok=bool(rep.ok()), gates_failed=rep.failed_gates(),
                 max_absPhi2=float(np.max(np.abs(Phi) ** 2)))
        r["hess"] = analyse(res["H"], res["G"], gv, gr)
        r["moduli"] = moduli_block(res["H"], res["G"], gr)
        rows.append(r)
    return rows


def main():
    impl = sys.argv[1] if len(sys.argv) > 1 else "B"
    src = sys.argv[2] if len(sys.argv) > 2 else "loci.npz"
    d = np.load(os.path.join(DATA5, src), allow_pickle=True)
    Z, ks, patch = d["z"], d["kscale"], d["patch"]
    tags = [str(t) for t in d["tag"]]
    rows = (run_B if impl == "B" else run_A)(Z, ks, patch)
    for t, r in zip(tags, rows):
        r["tag"] = t
    out = os.path.join(DATA5, "classify_%s_%s.json" % (impl, src.replace(".npz", "")))
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)
    print("impl %s : %d loci -> %s" % (impl, len(rows), out))
    for r in rows:
        h = r["hess"]
        print("%-46s V=%.3e |g|_can=%.2e  census %s  gaugeN=%d  physmin=%.3e  modmax=%.2e" %
              (r["tag"][:46], r["V"], r["grad_can"], h["census"],
               h.get("n_gauge_independent", 0),
               h.get("physical", {}).get("min", float("nan")),
               r["moduli"]["max_abs"]))


if __name__ == "__main__":
    main()
