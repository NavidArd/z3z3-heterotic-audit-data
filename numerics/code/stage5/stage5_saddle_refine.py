"""Stage 5 -- adjudication of the saddle sweep's NON-supersymmetric candidates.

`stage5_saddle.py` returns points with small `||grad V||` and `V` well above the supersymmetric
floor.  Those are either (a) genuine stationary points of non-zero energy -- which would make the
verdict mixed, O-2 plus O-4 -- or (b) points at which the gradient-norm descent stalled, e.g. on a
box wall or on a shallow shelf.  This module decides which, by:

  1. recording, for each candidate, whether it sits on a coordinate box wall and whether the
     gradient there points OUT of the box (a KKT-active constraint, i.e. NOT a stationary point of
     the unconstrained V, only of the boxed problem);
  2. running damped Gauss--Newton on `grad V = 0` with the FROZEN analytic Hessian as the exact
     Jacobian -- `delta = -pinv(H). grad V` with a line search on `||grad V||`.  At a genuine
     stationary point this converges quadratically; at a stall it does not move.

Usage:  python numerics/code/stage5/stage5_saddle_refine.py
Writes  numerics/data/stage5/saddle_refined.json, saddle_refined.npz
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json                                                            # noqa: E402
import multiprocessing as mp                                           # noqa: E402
import sys                                                             # noqa: E402
import time                                                            # noqa: E402
import numpy as np                                                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "stage4_impl_B")))
DATA5 = os.path.normpath(os.path.join(HERE, "..", "..", "data", "stage5"))
from frozen_inputs import IDX_PHI0, N_COORD, load_spectrum             # noqa: E402
from hessian import HessianB                                           # noqa: E402
from potential import Model, Params, Point                             # noqa: E402
from stage5_search_B import BOXES, bounds_vec, grad_real, unpack       # noqa: E402

_G = {}


def _init(ks):
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"
    spec = load_spectrum(adopted_rule="W4")
    _G["spec"] = spec
    _G["m"] = {float(k): Model(spec, Params(kappa_scale=float(k))) for k in ks}
    _G["h"] = {float(k): HessianB(v) for k, v in _G["m"].items()}


def one(job):
    (i, z0, kscale, patch, free) = job
    m, hb = _G["m"][float(kscale)], _G["h"][float(kscale)]
    lo, hi = bounds_vec(BOXES["boxD4"])
    x = np.clip(np.concatenate([z0.real, z0.imag]), lo, hi)

    def gv(xx):
        ev = m.evaluate(Point.from_vector(unpack(xx)))
        g = grad_real(m.grad_V(ev))
        g[~free] = 0.0
        return ev, g

    ev, g = gv(x)
    tolw = 1e-9
    at_lo = free & (x <= lo + tolw)
    at_hi = free & (x >= hi - tolw)
    active = (at_lo & (g > 0)) | (at_hi & (g < 0))
    rec = dict(i=int(i), kscale=float(kscale), patch=patch,
               V_start=float(ev.V), grad_start=float(np.linalg.norm(g)),
               n_at_wall=int(at_lo.sum() + at_hi.sum()),
               n_kkt_active=int(active.sum()),
               grad_on_active=float(np.linalg.norm(g[active])) if active.any() else 0.0)

    hist = []
    for it in range(30):
        ev, g = gv(x)
        gn = float(np.linalg.norm(g))
        hist.append(dict(it=it, V=float(ev.V), grad=gn))
        if gn < 1e-16:
            break
        he = hb.hessian(ev, check_domain=False, allow_outside=True)
        H = he.H_real[np.ix_(free, free)]
        w, U = np.linalg.eigh(H)
        cut = 1e-10 * max(np.max(np.abs(w)), 1e-300)
        inv = np.where(np.abs(w) > cut, 1.0 / np.where(np.abs(w) > cut, w, 1.0), 0.0)
        step = np.zeros(2 * N_COORD)
        step[free] = -(U @ (inv * (U.T @ g[free])))
        best = None
        for t in (1.0, 0.5, 0.25, 0.1, 0.03, 0.01):
            xt = np.clip(x + t * step, lo, hi)
            try:
                _, gt = gv(xt)
            except Exception:
                continue
            n2 = float(np.linalg.norm(gt))
            if best is None or n2 < best[1]:
                best = (xt, n2)
        if best is None or best[1] >= gn * (1 - 1e-12):
            break
        x = best[0]
    ev, g = gv(x)
    he = hb.hessian(ev, check_domain=True, allow_outside=True)
    lam = HessianB.canonical_spectrum(he)
    sc = max(1.0, float(np.max(np.abs(lam))))
    rec.update(V=float(ev.V), grad=float(np.linalg.norm(g)),
               grad_can=float(np.sqrt(max(0.0, 2 * np.real(
                   np.vdot(m.grad_V(ev), ev.Kinv @ m.grad_V(ev)))))),
               n_newton=len(hist), hist=hist[-4:],
               lam_min=float(lam.min()), lam_max=float(lam.max()),
               n_neg=int((lam < -1e-12 * sc).sum()), n_zero=int((np.abs(lam) <= 1e-12 * sc).sum()),
               ImS=float(ev.point.S.imag), ImT=[float(t.imag) for t in ev.point.T],
               max_absPhi2=float(np.max(np.abs(ev.point.Phi) ** 2)),
               maxD=float(np.max(np.abs(ev.D_abelian))), domain_failed=he.domain["failed"])
    return rec, unpack(x)


def main():
    sad = json.load(open(os.path.join(DATA5, "saddle.json"), encoding="utf-8"))
    Z = np.load(os.path.join(DATA5, "saddle_endpoints.npz"), allow_pickle=True)
    d = np.load(os.path.join(DATA5, "starts.npz"), allow_pickle=True)
    singlet = d["singlet"]
    keep = np.zeros(N_COORD, bool)
    keep[:IDX_PHI0] = True
    keep[IDX_PHI0:] = singlet
    free_patch = np.concatenate([keep, keep])
    free_full = np.ones(2 * N_COORD, bool)
    cand = [j for j, r in enumerate(sad)
            if r.get("grad_norm") is not None and np.isfinite(r["grad_norm"])
            and r["grad_norm"] < 1e-7 and r["V"] > 1e-12]
    print("saddle candidates with V > 1e-12 and |grad| < 1e-7 : %d of %d" % (len(cand), len(sad)))
    jobs = [(sad[j]["i"], Z["z"][j], sad[j]["kscale"], sad[j]["patch"],
             free_patch if sad[j]["patch"] == "patch" else free_full) for j in cand]
    ks = sorted(set(float(r["kscale"]) for r in sad))
    t0 = time.perf_counter()
    out, zs = [], []
    with mp.Pool(6, initializer=_init, initargs=(ks,)) as pool:
        for k, (r, z) in enumerate(pool.imap_unordered(one, jobs, chunksize=1)):
            out.append(r)
            zs.append(z)
            print("  %2d/%2d i=%3d V %.3e -> %.3e | |g| %.2e -> %.2e | wall %3d (KKT-active %3d) "
                  "| neg %d zero %d | %.0f s" %
                  (k + 1, len(jobs), r["i"], r["V_start"], r["V"], r["grad_start"], r["grad"],
                   r["n_at_wall"], r["n_kkt_active"], r["n_neg"], r["n_zero"],
                   time.perf_counter() - t0), flush=True)
    with open(os.path.join(DATA5, "saddle_refined.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    np.savez_compressed(os.path.join(DATA5, "saddle_refined.npz"), z=np.array(zs),
                        kscale=np.array([r["kscale"] for r in out]),
                        patch=np.array([r["patch"] for r in out]),
                        tag=np.array(["saddleref_run%d" % r["i"] for r in out]))
    gen = [r for r in out if r["grad"] < 1e-12 and r["n_kkt_active"] == 0 and r["V"] > 1e-12]
    print("\nGENUINE non-supersymmetric stationary points (|grad| < 1e-12, no active box "
          "constraint, V > 1e-12): %d of %d" % (len(gen), len(out)))
    print("KKT-active (box wall) candidates: %d; unconverged (|grad| >= 1e-12): %d" %
          (sum(1 for r in out if r["n_kkt_active"] > 0),
           sum(1 for r in out if r["grad"] >= 1e-12)))


if __name__ == "__main__":
    mp.freeze_support()
    main()
