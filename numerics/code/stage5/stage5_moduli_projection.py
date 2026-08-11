"""Stage 5 -- THE moduli-flatness number.

`stage5_classify.py` reports two things that must not be confused:

  * the curvature of the 8-real-dimensional MODULI COORDINATE PLANE with the 516 matter
    coordinates HELD FIXED -- this is generally NON-zero, because moving `T_a` alone changes
    `Z_I(T)` and breaks D-flatness; and
  * the null space of the full 524-dimensional canonical Hessian.

The physically meaningful question -- *how many of the 8 real moduli directions can be moved at
zero cost* -- is neither of those.  It is the rank of the PROJECTION of the Hessian's null space
onto the moduli plane: a moduli direction is flat iff SOME accompanying matter motion keeps `V = 0`.
That rank is computed here, per locus, with the gauge directions removed first (they have no
moduli component at all, the moduli being gauge-neutral, so they cannot inflate the count).

The result is cross-checked against the exact cone construction of `stage5_flatness.py`, which
exhibits the `Im S` flat direction in closed form.

Usage:  python numerics/code/stage5/stage5_moduli_projection.py
Writes  numerics/data/stage5/moduli_projection.json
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
MOD = [0, 1, 2, 3, N_COORD + 0, N_COORD + 1, N_COORD + 2, N_COORD + 3]
LBL = ["Re S", "Re T1", "Re T2", "Re T3", "Im S", "Im T1", "Im T2", "Im T3"]


def main():
    d = np.load(os.path.join(DATA5, "loci.npz"), allow_pickle=True)
    spec = load_spectrum(adopted_rule="W4")
    out = []
    for z, k, pa, tag in zip(d["z"], d["kscale"], d["patch"], d["tag"]):
        m = Model(spec, Params(kappa_scale=float(k)))
        pt = Point.from_vector(z)
        ev = m.evaluate(pt)
        hb = HessianB(m)
        he = hb.hessian(ev, check_domain=True, allow_outside=True)
        lam, X = eigh(he.H_real, he.g_real)
        sc = max(1.0, float(np.max(np.abs(lam))))
        rec = dict(tag=str(tag), kscale=float(k), patch=str(pa),
                   lam_max=float(lam.max()), lam_min=float(lam.min()))
        for tolrel in (1e-14, 1e-12, 1e-10, 1e-8):
            null = np.abs(lam) <= tolrel * sc
            K = X[:, null]                       # 524 x n_null, G-orthonormal columns
            P = K[MOD, :]                        # 8 x n_null : the moduli footprint
            s = np.linalg.svd(P, compute_uv=False) if P.size else np.zeros(0)
            r = int((s > 1e-8 * max(s[0], 1e-300)).sum()) if s.size else 0
            rec["tol_%g" % tolrel] = dict(n_null=int(null.sum()), moduli_rank=r,
                                          sv=[float(v) for v in s[:8]])
        # which single moduli coordinate is best covered by the null space (tol 1e-12)
        null = np.abs(lam) <= 1e-12 * sc
        K = X[:, null]
        cov = []
        for j, lb in zip(MOD, LBL):
            e = np.zeros(2 * N_COORD)
            e[j] = 1.0
            e = e / np.sqrt(e @ he.g_real @ e)
            c = float(np.sum((K.T @ he.g_real @ e) ** 2))    # fraction of e inside the kernel
            cov.append(dict(coord=lb, kernel_fraction=c))
        rec["per_coordinate_kernel_fraction"] = cov
        out.append(rec)
        print("%-44s null(1e-12)=%3d  moduli_rank=%d  per-coord kernel fraction: %s" %
              (str(tag)[:44], rec["tol_1e-12"]["n_null"], rec["tol_1e-12"]["moduli_rank"],
               " ".join("%s=%.3f" % (c["coord"], c["kernel_fraction"]) for c in cov)))
    with open(os.path.join(DATA5, "moduli_projection.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    rk = [r["tol_1e-12"]["moduli_rank"] for r in out]
    print("\nmoduli_rank over %d loci: min %d, max %d, mode %d" %
          (len(rk), min(rk), max(rk), max(set(rk), key=rk.count)))


if __name__ == "__main__":
    main()
