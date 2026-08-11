"""Referee-7 §2.13 — is the Stage-5 "8 of 8 moduli flat" count contaminated by the
anomalous-U(1)_X Stueckelberg (eaten) direction?

The charge (an external referee §2.13): in Convention M [ref] the
dilaton Kaehler potential is K = -ln Y with Y = -i(S - Sbar), so Im S is the SAXION
(Re f_a = k_a Im S = k_a/g_a^2) and **Re S is the universal axion**.  §2.6 of the same file
gives the FI coefficient kappa_FI = (delta_GS^X / Y) M_P^2 with delta_GS^X ∝ Tr Q_X.
A non-zero delta_GS^X is exactly the Green-Schwarz shift of S under U(1)_X, i.e.

        U(1)_X :   Re S  ->  Re S - delta_GS^X * alpha,   Phi_I -> e^{i q_I^X alpha} Phi_I.

So the moduli are NOT gauge-neutral: Re S is shift-charged under the very U(1) whose FI term
the whole D-flat construction depends on.  Both frozen Stage-5 producers assert the opposite
in their own docstrings:

  code/stage5/stage5_gauge_null.py     "delta z^I = i c_I^a z^I (matter only -- the moduli
                                        are neutral)"   and gauge_variation() zeroes dz[0:4]
  code/stage5/stage5_moduli_projection.py
                                       "with the gauge directions removed first (they have no
                                        moduli component at all, the moduli being gauge-neutral,
                                        so they cannot inflate the count)"

This script settles, at the frozen loci and against the frozen evaluator (impl B), whether the
headline number survives once the generator is corrected.  Five checks:

  C1  delta_GS^X on disk is non-zero  ->  the corrected generator really does move Re S.
  C2  e_ReS (pure Re S displacement, matter fixed) is a null vector of the canonical Hessian.
  C3  m_X (pure matter U(1)_X phase rotation, moduli fixed) is a null vector.
  C4  therefore v_X = -delta_GS^X e_ReS + m_X (the CORRECTED gauge orbit direction) is null too,
      for any delta_GS^X -- i.e. the corrected generator is still an exact gauge zero mode and
      nothing about V changes.
  C5  THE DECISIVE ONE.  Recompute the moduli-footprint rank of the Hessian kernel after
      projecting out the CORRECTED gauge span (the 8 abelian generators with their Re S
      components restored, plus the non-abelian Cartan rows).  If the rank is still 8, the
      "8 of 8" headline survives the correction and the fix is a relabelling; if it drops to 7,
      Re S was being counted as a physical modulus when it is the eaten Stueckelberg direction
      and the frozen letter has to move.

Also reports whether every live trilinear is U(1)_X-neutral (sum of q^X over the three legs),
which is what makes m_X a symmetry of W_Y in the first place.

Usage:  python scripts/stueckelberg_check.py
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json                                                            # noqa: E402
import sys                                                             # noqa: E402
import numpy as np                                                     # noqa: E402
from scipy.linalg import eigh                                          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _pkg import PKG as ROOT, data_path, dir_path, out_path, numerics_code
numerics_code("stage4_impl_B")
DATA5 = dir_path("numerics/data/stage5")

from frozen_inputs import load_spectrum                                # noqa: E402
from hessian import HessianB                                           # noqa: E402
from potential import Model, Params, Point                             # noqa: E402

N_COORD = 262
MOD = [0, 1, 2, 3, N_COORD + 0, N_COORD + 1, N_COORD + 2, N_COORD + 3]
LBL = ["Re S", "Re T1", "Re T2", "Re T3", "Im S", "Im T1", "Im T2", "Im T3"]
IX_RES = 0                      # the Re S real coordinate


def matter_phase_vec(q, Phi):
    """delta z = i q_I z^I on matter only (moduli untouched) -> real 524-vector."""
    dz = np.zeros(N_COORD, dtype=complex)
    dz[4:] = 1j * np.asarray(q, dtype=float) * Phi
    return np.concatenate([dz.real, dz.imag])


def corrected_u1X_vec(q, Phi, dgs):
    """The CORRECTED U(1)_X gauge orbit: matter phase rotation PLUS the GS shift of Re S."""
    v = matter_phase_vec(q, Phi)
    v[IX_RES] += -dgs                    # Re S -> Re S - delta_GS^X * alpha
    return v


def unit_g(v, G):
    n = float(np.sqrt(max(0.0, v @ G @ v)))
    return v / n if n > 0 else v


def main():
    spec = load_spectrum(adopted_rule="W4")
    dgs = float(spec.delta_GS_X)
    qX = spec.q_u1[:, 0]                                  # anomalous direction = column 0
    print("=" * 78)
    print("C1  delta_GS^X (frozen, sp2 E_VD_assembled) = %r   -> non-zero: %s"
          % (dgs, dgs != 0.0))
    print("    Tr Q_X over the 258 adopted left-chirals = %.6f" % float(np.sum(qX)))

    # --- is W_Y invariant under the GLOBAL matter U(1)_X phase rotation? ---
    tot = []
    for t in spec.terms:
        legs = getattr(t, "legs", None)
        if legs is None:
            legs = [t.i, t.j, t.k]
        tot.append(float(sum(qX[L] for L in legs)))
    tot = np.array(tot)
    print("    live/candidate trilinears loaded = %d; max |sum_legs q^X| = %.3e; "
          "all X-neutral: %s" % (len(tot), np.abs(tot).max(), bool(np.abs(tot).max() < 1e-9)))

    d = np.load(os.path.join(DATA5, "loci.npz"), allow_pickle=True)
    tags = [str(t) for t in d["tag"]]
    patches = [str(p) for p in d["patch"]]

    # converged, gauge-preserving-patch loci carry the letter; take a representative sample
    sel = [j for j in range(len(tags)) if patches[j] == "patch"][:6]
    rows = []
    for j in sel:
        z, k = d["z"][j], float(d["kscale"][j])
        m = Model(spec, Params(kappa_scale=k))
        pt = Point.from_vector(z)
        ev = m.evaluate(pt)
        he = HessianB(m).hessian(ev, check_domain=True, allow_outside=True)
        H, G = he.H_real, he.g_real
        Hmax = float(np.max(np.abs(H)))

        # C2 : pure Re S
        e = np.zeros(2 * N_COORD); e[IX_RES] = 1.0
        c2 = float(np.max(np.abs(H @ e)))
        # C3 : pure matter U(1)_X rotation
        mX = matter_phase_vec(qX, pt.Phi)
        c3 = float(np.max(np.abs(H @ unit_g(mX, G)))) / Hmax
        # C4 : corrected gauge orbit
        vX = corrected_u1X_vec(qX, pt.Phi, dgs)
        c4 = float(np.max(np.abs(H @ unit_g(vX, G)))) / Hmax

        # C5 : moduli-footprint rank, kernel with the CORRECTED gauge span projected out
        lam, X = eigh(H, G)
        sc = max(1.0, float(np.max(np.abs(lam))))
        res = {}
        for tolrel in (1e-14, 1e-12, 1e-10):
            null = np.abs(lam) <= tolrel * sc
            K = X[:, null]                                 # G-orthonormal kernel basis
            # raw footprint rank (what Stage 5 reports)
            P = K[MOD, :]
            s = np.linalg.svd(P, compute_uv=False) if P.size else np.zeros(0)
            r_raw = int((s > 1e-8 * max(s[0], 1e-300)).sum()) if s.size else 0
            # corrected gauge span: 8 abelian generators WITH the Re S shift on the anomalous
            # one, plus the non-abelian Cartan rows (matter-only, uncharged moduli)
            gens = []
            for a in range(8):
                q = spec.q_u1[:, a]
                v = corrected_u1X_vec(q, pt.Phi, dgs) if a == 0 else matter_phase_vec(q, pt.Phi)
                if np.linalg.norm(v) > 0:
                    gens.append(v)
            for A in range(4):
                for al in range(m.na_ncartan[A]):
                    v = matter_phase_vec(m.na_cartan[A, :, al], pt.Phi)
                    if np.linalg.norm(v) > 0:
                        gens.append(v)
            # G-orthonormalise the gauge span, express in kernel coords, project it out
            if gens:
                Gm = np.array(gens).T                       # 524 x n_gen
                # components of the gauge span inside the kernel basis
                C = K.T @ G @ Gm                            # n_null x n_gen
                # orthonormal basis of the gauge span *as seen in kernel coordinates*
                u, sv, _ = np.linalg.svd(C, full_matrices=False)
                keep = sv > 1e-10 * max(sv[0], 1e-300)
                Ug = u[:, keep]                             # n_null x n_gauge_in_kernel
                Kperp = K @ (np.eye(K.shape[1]) - Ug @ Ug.T)
                n_gauge = int(keep.sum())
            else:
                Kperp, n_gauge = K, 0
            Pp = Kperp[MOD, :]
            sp = np.linalg.svd(Pp, compute_uv=False) if Pp.size else np.zeros(0)
            r_phys = int((sp > 1e-8 * max(sp[0], 1e-300)).sum()) if sp.size else 0
            res["tol_%g" % tolrel] = dict(n_null=int(null.sum()), n_gauge_in_kernel=n_gauge,
                                          rank_raw=r_raw, rank_after_gauge_quotient=r_phys)
        rows.append(dict(tag=tags[j], kscale=k, ReS_null_abs=c2,
                         mX_null_rel=c3, vX_corrected_null_rel=c4, Hmax=Hmax, ranks=res))
        r12 = res["tol_1e-12"]
        print("-" * 78)
        print("%-44s kappa_scale=%.4g" % (tags[j][:44], k))
        print("  C2 ||H.e_ReS||_inf                 = %.3e   (absolute)" % c2)
        print("  C3 ||H.m_X||_inf / (|v|_G ||H||)   = %.3e" % c3)
        print("  C4 ||H.v_X^corrected||/(|v|_G|H|)  = %.3e" % c4)
        print("  C5 tol 1e-12: n_null=%d  gauge-in-kernel=%d  moduli rank raw=%d  "
              "AFTER corrected-gauge quotient=%d"
              % (r12["n_null"], r12["n_gauge_in_kernel"], r12["rank_raw"],
                 r12["rank_after_gauge_quotient"]))

    out = out_path("stueckelberg_check.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(dict(delta_GS_X=dgs, TrQX=float(np.sum(qX)),
                       max_abs_leg_sum_qX=float(np.abs(tot).max()), loci=rows), fh, indent=1)
    print("=" * 78)
    ranks = [r["ranks"]["tol_1e-12"]["rank_after_gauge_quotient"] for r in rows]
    print("VERDICT INPUT: moduli-footprint rank after quotienting the CORRECTED gauge span, "
          "over %d patch loci: min %d max %d  (Stage 5 reports 8)" % (len(ranks), min(ranks), max(ranks)))
    print("wrote", out)


if __name__ == "__main__":
    main()
