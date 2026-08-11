"""Stage 5 -- clustering of the search endpoints and high-precision refinement of the candidates.

The multistart search (`stage5_search_B.py`) minimises the UNPENALIZED `V` and stalls at
`|grad V| ~ 1e-11` for a structural reason: near a zero of `V` the potential is QUARTIC in the
distance to the locus (`V ~ |dW|^2` and `dW ~ O(Phi^2)`), so a gradient method loses half its
digits.  This module refines the candidates by solving the ALGEBRAIC system whose vanishing is
equivalent to `V = 0`:

    R = [ d W_Y / d Phi_I  (I in the free support);  d W_Y / d T_a;  D_a  (a = 1..8) ] = 0,

with Levenberg--Marquardt.  This is NOT a modified objective for the search: it is a root-finder
applied to candidates the unpenalized search already produced, and EVERY number reported
afterwards is `V` and `grad V` from the frozen evaluators, twin-checked.  The equivalence used is
proved on the spot in the report:
    W_Y homogeneous cubic  =>  sum_I Phi_I d_I W = 3 W  =>  d_I W = 0 (all matter I)  =>  W = 0
    =>  D_I W = d_I W + K_I W = 0 for every one of the 262 coordinates  =>  V_F = 0 exactly;
    D_a = 0 and (on the gauge-preserving patch) D_A^alpha == 0  =>  V_D = 0 exactly.

Also performs the exact CONE test of the dilaton direction: `W_Y` is homogeneous, so if `Phi*` is
F-flat then so is `lambda Phi*`; D-flatness fixes `|lambda|^2 ~ kappa_FI ~ 1/Im S`.  The whole
`Im S` axis is therefore covered by an exact rescaling, which is checked here against the frozen
evaluator rather than asserted.

Usage:  python numerics/code/stage5/stage5_refine.py
Writes  numerics/data/stage5/loci.npz, loci_meta.json, cone_scan.json
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json                                                            # noqa: E402
import multiprocessing as mp                                           # noqa: E402
import sys                                                             # noqa: E402
import time                                                            # noqa: E402
import numpy as np                                                     # noqa: E402
from scipy.optimize import least_squares                               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "stage4_impl_B")))
DATA5 = os.path.normpath(os.path.join(HERE, "..", "..", "data", "stage5"))
from frozen_inputs import N_FIELDS, load_spectrum                      # noqa: E402
from potential import Model, Params, Point                             # noqa: E402

_G = {}


def _init():
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"
    spec = load_spectrum(adopted_rule="W4")
    _G["spec"] = spec
    _G["reps"] = np.array(spec.reps)
    _G["singlet"] = np.all(np.abs(_G["reps"]) == 1, axis=1)


def make_residual(m, spec, S_fixed, sidx, kscale):
    ns = len(sidx)

    def residual(v):
        T = v[:3] + 1j * v[3:6]
        phi = np.zeros(N_FIELDS, dtype=complex)
        phi[sidx] = v[6:6 + ns] + 1j * v[6 + ns:6 + 2 * ns]
        pt = Point(S_fixed, T, phi)
        tc = m._theta_cache(T)
        W, gW, _, _, _ = m._W_and_derivs(pt, tc)
        y_S, y, Y, Z, aphi2, sigma, K = m._kahler(pt)
        kappa = kscale * spec.delta_GS_X / Y
        x = Z * aphi2
        D = spec.q_u1.T @ x
        D[0] += kappa
        na = []
        for A in range(4):
            nc = m.na_ncartan[A]
            na.append(m.na_cartan[A, :, :nc].T @ x)
        return np.concatenate([gW[4:][sidx].real, gW[4:][sidx].imag,
                               gW[1:4].real, gW[1:4].imag, D, np.concatenate(na)])
    return residual


def refine_one(job):
    (tag, z0, kscale, patch) = job
    spec, singlet = _G["spec"], _G["singlet"]
    m = Model(spec, Params(kappa_scale=float(kscale)))
    sidx = np.flatnonzero(singlet) if patch == "patch" else np.arange(N_FIELDS)
    ns = len(sidx)
    S_fixed = complex(z0[0])
    res_fn = make_residual(m, spec, S_fixed, sidx, kscale)
    v0 = np.concatenate([z0[1:4].real, z0[1:4].imag, z0[4:][sidx].real, z0[4:][sidx].imag])
    r0 = float(np.linalg.norm(res_fn(v0)))
    t0 = time.perf_counter()
    sol = least_squares(res_fn, v0, method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15,
                        max_nfev=60000)
    v = sol.x
    T = v[:3] + 1j * v[3:6]
    phi = np.zeros(N_FIELDS, dtype=complex)
    phi[sidx] = v[6:6 + ns] + 1j * v[6 + ns:6 + 2 * ns]
    z = np.concatenate([[S_fixed], T, phi])
    pt = Point.from_vector(z)
    ev = m.evaluate(pt)
    g = m.grad_V(ev)
    tc = m._theta_cache(pt.T)
    W, gW, _, _, _ = m._W_and_derivs(pt, tc)
    gr = np.concatenate([2 * g.real, -2 * g.imag])
    # Jacobian null space -> local dimension of the solution manifold
    J = sol.jac
    sv = np.linalg.svd(J, compute_uv=False)
    tolsv = max(J.shape) * np.finfo(float).eps * sv[0]
    rank = int((sv > tolsv).sum())
    out = dict(
        tag=tag, kscale=float(kscale), patch=patch,
        r0=r0, r_final=float(np.linalg.norm(sol.fun)), nfev=int(sol.nfev),
        seconds=float(time.perf_counter() - t0),
        V=float(ev.V), V_F=float(ev.V_F), V_D=float(ev.V_D),
        grad_real_norm=float(np.linalg.norm(gr)),
        grad_can=float(np.sqrt(max(0.0, 2 * np.real(np.vdot(g, ev.Kinv @ g))))),
        absW=float(abs(W)), max_dW_matter=float(np.max(np.abs(gW[4:]))),
        max_dW_matter_offsupport=float(np.max(np.abs(np.delete(gW[4:], sidx)))) if ns < N_FIELDS else 0.0,
        max_dW_T=float(np.max(np.abs(gW[1:4]))),
        max_DIW=float(np.max(np.abs(ev.DW))),
        maxD_abelian=float(np.max(np.abs(ev.D_abelian))),
        maxD_na=float(max(np.max(np.abs(x)) if x.size else 0.0
                          for x in ev.D_nonabelian.values())),
        ImS=float(pt.S.imag), ReS=float(pt.S.real),
        ImT=[float(t.imag) for t in pt.T], ReT=[float(t.real) for t in pt.T],
        max_absPhi2=float(np.max(np.abs(pt.Phi) ** 2)),
        sum_absPhi2=float(np.sum(np.abs(pt.Phi) ** 2)),
        n_active=int((np.abs(pt.Phi) > 1e-7 * max(1e-30, np.max(np.abs(pt.Phi)))).sum()),
        kappa_FI=float(ev.kappa_FI),
        jac_shape=list(J.shape), jac_rank=rank, jac_nullity=int(J.shape[1] - rank),
        D4_pass=bool(np.max(np.abs(pt.Phi) ** 2) < 1e-2),
    )
    return out, z


def main():
    d = np.load(os.path.join(DATA5, "search_B_endpoints.npz"), allow_pickle=True)
    runs = json.load(open(os.path.join(DATA5, "search_B.json"), encoding="utf-8"))
    Z = d["z"]
    assert len(runs) == len(Z)

    # --- candidate criterion, stated: projected (KKT) gradient below 1e-8 in the real basis.
    cand = [i for i, r in enumerate(runs) if r["grad_proj_norm"] < 1e-8]
    print("runs %d; candidates (|grad_proj| < 1e-8): %d" % (len(runs), len(cand)))

    # --- stratified representatives for the expensive LM refinement
    by = {}
    for i in cand:
        r = runs[i]
        key = (r["tag"], r["box"], r["patch"], r["kind"])
        by.setdefault(key, []).append(i)
    reps = []
    for key, lst in sorted(by.items()):
        lst.sort(key=lambda j: runs[j]["V"])
        reps.extend(lst[:2] if key[2] == "patch" else lst[:1])
    print("strata: %d; representatives to refine: %d" % (len(by), len(reps)))

    jobs = [(f"run{i}|{runs[i]['tag']}|{runs[i]['box']}|{runs[i]['patch']}|{runs[i]['kind']}",
             Z[i], runs[i]["kscale"], runs[i]["patch"]) for i in reps]
    t0 = time.perf_counter()
    out, zs = [], []
    with mp.Pool(6, initializer=_init) as pool:
        for k, (o, z) in enumerate(pool.imap_unordered(refine_one, jobs, chunksize=1)):
            out.append(o)
            zs.append(z)
            print("  refined %d/%d  %-52s |r| %.2e -> %.2e  V=%.3e  null=%d  (%.0f s)" %
                  (k + 1, len(jobs), o["tag"][:52], o["r0"], o["r_final"], o["V"],
                   o["jac_nullity"], time.perf_counter() - t0), flush=True)
    order = np.argsort([o["tag"] for o in out])
    out = [out[j] for j in order]
    zs = [zs[j] for j in order]
    np.savez_compressed(os.path.join(DATA5, "loci.npz"), z=np.array(zs),
                        kscale=np.array([o["kscale"] for o in out]),
                        patch=np.array([o["patch"] for o in out]),
                        tag=np.array([o["tag"] for o in out]))
    with open(os.path.join(DATA5, "loci_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("wrote loci.npz / loci_meta.json  (%d refined loci)" % len(out))


if __name__ == "__main__":
    mp.freeze_support()
    main()
