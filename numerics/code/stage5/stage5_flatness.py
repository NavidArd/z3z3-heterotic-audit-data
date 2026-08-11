"""Stage 5 -- the moduli-flatness measurement, done three independent ways.

(1) THE EXACT CONE TEST of the dilaton direction.  `W_Y` is a homogeneous cubic, so if `Phi*` is
    F-flat then `lambda Phi*` is F-flat for every `lambda` (`d_I W(lambda Phi) = lambda^2 d_I W`).
    D-flatness is `sum_I q_I^a Z_I |Phi_I|^2 = -kappa_FI delta_{aX}` and `kappa_FI ~ 1/Y ~ 1/Im S`,
    so the SAME shape at `|lambda|^2 = kappa_FI(S')/kappa_FI(S)` is D-flat at any other `Im S`.
    The prediction is therefore that a one-parameter rescaling covers the whole `Im S` axis with
    `V = 0`, i.e. that the dilaton is EXACTLY flat.  Here that is CHECKED against the frozen
    evaluator at 24 values of `Im S` and both `U12` arrangements, not asserted -- and the
    `D4` truncation gate is evaluated at every one of them, because that is where the two
    arrangements part company.

(2) FINITE DISPLACEMENT along the Hessian's zero modes.  A zero eigenvalue is a statement about
    the second derivative only.  Here the locus is displaced by a FINITE amount along each null
    direction and `V` is re-measured, which is the difference between "quadratically flat" and
    "flat".

(3) The moduli gradient and the moduli-restricted curvature, reported by `stage5_classify.py`.

Usage:  python numerics/code/stage5/stage5_flatness.py [locus_index]
Writes  numerics/data/stage5/flatness.json
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json                                                            # noqa: E402
import sys                                                             # noqa: E402
import numpy as np                                                     # noqa: E402
from scipy.linalg import eigh                                          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "stage4_impl_B")))
DATA5 = os.path.normpath(os.path.join(HERE, "..", "..", "data", "stage5"))
from frozen_inputs import load_spectrum                                # noqa: E402
from hessian import HessianB                                           # noqa: E402
from potential import Model, Params, Point                             # noqa: E402

N_COORD = 262


def gauge_vectors(crows, Phi):
    out = []
    for c in crows:
        dz = np.zeros(N_COORD, dtype=complex)
        dz[4:] = 1j * c * Phi
        out.append(np.concatenate([dz.real, dz.imag]))
    return np.array(out).T


def main():
    d = np.load(os.path.join(DATA5, "loci.npz"), allow_pickle=True)
    tags = [str(t) for t in d["tag"]]
    spec = load_spectrum(adopted_rule="W4")
    report = dict(loci=[])

    # pick one representative locus per (kappa arrangement) with the smallest V
    meta = json.load(open(os.path.join(DATA5, "loci_meta.json"), encoding="utf-8"))
    pick = {}
    for j, mm in enumerate(meta):
        k = ("M_P" if abs(mm["kscale"] - 1.0) < 1e-12 else "M_s", mm["patch"])
        if k not in pick or mm["V"] < meta[pick[k]]["V"]:
            pick[k] = j
    print("representatives:", {str(k): tags[v] for k, v in pick.items()})

    for key, j in sorted(pick.items(), key=lambda kv: str(kv[0])):
        z0 = d["z"][j]
        kscale = float(d["kscale"][j])
        m = Model(spec, Params(kappa_scale=kscale))
        pt0 = Point.from_vector(z0)
        ev0 = m.evaluate(pt0)
        rec = dict(key=list(key), tag=tags[j], kscale=kscale,
                   V0=float(ev0.V), ImS0=float(pt0.S.imag),
                   kappa0=float(ev0.kappa_FI),
                   max_absPhi2_0=float(np.max(np.abs(pt0.Phi) ** 2)))

        # ---------- (1) exact cone test over Im S, and over Re S ----------
        cone = []
        for ImS in np.linspace(0.60, 6.00, 24):
            S = complex(pt0.S.real, ImS)
            lam2 = (2.0 * pt0.S.imag) / (2.0 * ImS)          # kappa_FI ~ 1/Y, Y = 2 Im S here
            phi = np.sqrt(lam2) * pt0.Phi
            e = m.evaluate(Point(S, pt0.T, phi))
            g = m.grad_V(e)
            cone.append(dict(ImS=float(ImS), V=float(e.V), V_F=float(e.V_F), V_D=float(e.V_D),
                             grad_can=float(np.sqrt(max(0.0, 2 * np.real(np.vdot(g, e.Kinv @ g))))),
                             maxD=float(np.max(np.abs(e.D_abelian))),
                             max_absPhi2=float(np.max(np.abs(phi) ** 2)),
                             D4_pass=bool(np.max(np.abs(phi) ** 2) < 1e-2)))
        rec["cone_ImS"] = cone
        axion = []
        for ReS in np.linspace(-3.0, 3.0, 9):
            e = m.evaluate(Point(complex(ReS, pt0.S.imag), pt0.T, pt0.Phi))
            axion.append(dict(ReS=float(ReS), V=float(e.V)))
        rec["axion_ReS"] = axion

        # ---------- (2) finite displacement along the Hessian null space ----------
        hb = HessianB(m)
        he = hb.hessian(ev0, check_domain=True, allow_outside=True)
        crows = [spec.q_u1[:, a] for a in range(8)]
        for A in range(4):
            for al in range(m.na_ncartan[A]):
                crows.append(m.na_cartan[A, :, al])
        gv = gauge_vectors(crows, pt0.Phi)
        lam, X = eigh(he.H_real, he.g_real)
        scale = max(1.0, float(np.max(np.abs(lam))))
        null = np.abs(lam) <= 1e-12 * scale
        keep = np.linalg.norm(gv, axis=0) > 0
        gvk = gv[:, keep]
        M = gvk.T @ he.g_real @ gvk
        w, U = np.linalg.eigh(M)
        good = w > 1e-13 * max(w.max(), 1e-300)
        Q = gvk @ (U[:, good] / np.sqrt(w[good]))
        Xn = X[:, null]
        ov = np.linalg.norm(Q.T @ he.g_real @ Xn, axis=0) ** 2
        phys_null = Xn[:, ov < 0.5]
        rec["n_null"] = int(null.sum())
        rec["n_gauge_independent"] = int(good.sum())
        rec["n_physical_null"] = int(phys_null.shape[1])
        rec["lam_null_max_abs"] = float(np.max(np.abs(lam[null]))) if null.any() else 0.0
        rec["lam_smallest_nonnull"] = float(np.min(np.abs(lam[~null]))) if (~null).any() else None
        rng = np.random.default_rng(20260804)
        disp = []
        x0 = np.concatenate([z0.real, z0.imag])
        nsel = min(12, phys_null.shape[1])
        sel = rng.choice(phys_null.shape[1], nsel, replace=False) if phys_null.shape[1] else []
        for s in np.atleast_1d(sel):
            v = phys_null[:, int(s)]
            v = v / np.linalg.norm(v)
            row = dict(mode=int(s))
            for eps in (1e-4, 1e-3, 1e-2):
                x = x0 + eps * v
                try:
                    e = m.evaluate(Point.from_vector(x[:N_COORD] + 1j * x[N_COORD:]))
                    row["V_eps_%g" % eps] = float(e.V)
                except Exception:
                    row["V_eps_%g" % eps] = None
            disp.append(row)
        rec["null_displacement"] = disp
        # a random NON-null direction, for contrast
        nn = np.flatnonzero(~null)
        vk = X[:, nn[int(np.argmax(lam[nn]))]]
        vk = vk / np.linalg.norm(vk)
        rec["contrast_stiff_mode"] = {}
        for eps in (1e-4, 1e-3, 1e-2):
            e = m.evaluate(Point.from_vector((x0 + eps * vk)[:N_COORD] +
                                             1j * (x0 + eps * vk)[N_COORD:]))
            rec["contrast_stiff_mode"]["V_eps_%g" % eps] = float(e.V)
        report["loci"].append(rec)

    with open(os.path.join(DATA5, "flatness.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    for rec in report["loci"]:
        print("\n=== %s  (kscale=%.3e)  V0=%.3e" % (rec["key"], rec["kscale"], rec["V0"]))
        print("  null=%d (gauge %d, physical %d)  |lam|_null_max=%.2e  smallest non-null=%.3e" %
              (rec["n_null"], rec["n_gauge_independent"], rec["n_physical_null"],
               rec["lam_null_max_abs"], rec["lam_smallest_nonnull"]))
        print("  cone scan over Im S: V in [%.2e, %.2e]; D4 passes at %d/24" %
              (min(c["V"] for c in rec["cone_ImS"]), max(c["V"] for c in rec["cone_ImS"]),
               sum(c["D4_pass"] for c in rec["cone_ImS"])))
        print("  axion Re S: V in [%.2e, %.2e]" % (min(a["V"] for a in rec["axion_ReS"]),
                                                   max(a["V"] for a in rec["axion_ReS"])))
        print("  stiff-mode contrast:", rec["contrast_stiff_mode"])
        if rec["null_displacement"]:
            print("  null displacement (first 3):", rec["null_displacement"][:3])


if __name__ == "__main__":
    main()
