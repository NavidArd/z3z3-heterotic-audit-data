"""Stage 5 -- the SADDLE sweep (coverage evidence for outcomes O-3 / O-4).

A descent multistart on `V` can only find minima.  To say anything about stationary points of any
index -- which is what "no stationary point in the domain" would require -- this module minimises
the UNPENALIZED gradient norm itself,

        F(x) = || dV/dx ||^2   with   dF/dx = 2 H(x). dV/dx,

using the FROZEN analytic Hessian for the exact derivative of `F`.  `F` is not a penalty added to
`V`: it is a different, standard objective whose zeros are EXACTLY the stationary points of `V`,
of every index.  Any `F -> 0` point found is then classified by the twin Hessians like any other.

Usage:  python numerics/code/stage5/stage5_saddle.py [--n 60] [--maxiter 200]
Writes  numerics/data/stage5/saddle.json, saddle_endpoints.npz
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse                                                        # noqa: E402
import json                                                            # noqa: E402
import multiprocessing as mp                                           # noqa: E402
import sys                                                             # noqa: E402
import time                                                            # noqa: E402
import numpy as np                                                     # noqa: E402
from scipy.optimize import minimize                                    # noqa: E402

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


def run_one(job):
    (i, z0, kscale, patch, free, maxiter) = job
    m, hb = _G["m"][float(kscale)], _G["h"][float(kscale)]
    lo, hi = bounds_vec(BOXES["boxD4"])
    x0 = np.clip(np.concatenate([z0.real, z0.imag]), lo, hi)
    xfix = x0.copy()
    nfail = [0]

    def fg(xf):
        x = xfix.copy()
        x[free] = xf
        try:
            ev = m.evaluate(Point.from_vector(unpack(x)))
            g = grad_real(m.grad_V(ev))
            he = hb.hessian(ev, check_domain=False, allow_outside=True)
        except Exception:
            nfail[0] += 1
            return 1e6, np.zeros(int(free.sum()))
        g[~free] = 0.0
        F = float(g @ g)
        dF = 2.0 * (he.H_real @ g)
        return F, dF[free]

    t0 = time.perf_counter()
    res = minimize(fg, x0[free], jac=True, method="L-BFGS-B",
                   bounds=list(zip(lo[free], hi[free])),
                   options=dict(maxiter=maxiter, maxfun=3 * maxiter, ftol=1e-20, gtol=1e-18))
    x = xfix.copy()
    x[free] = res.x
    try:
        ev = m.evaluate(Point.from_vector(unpack(x)))
        g = m.grad_V(ev)
        gr = grad_real(g)
        gr[~free] = 0.0
        rec = dict(i=int(i), kscale=float(kscale), patch=patch,
                   V=float(ev.V), V_F=float(ev.V_F), V_D=float(ev.V_D),
                   grad_norm=float(np.linalg.norm(gr)),
                   grad_can=float(np.sqrt(max(0.0, 2 * np.real(np.vdot(g, ev.Kinv @ g))))),
                   ImS=float(ev.point.S.imag),
                   ImT=[float(t.imag) for t in ev.point.T],
                   max_absPhi2=float(np.max(np.abs(ev.point.Phi) ** 2)),
                   maxD=float(np.max(np.abs(ev.D_abelian))),
                   nit=int(res.nit), F=float(res.fun), n_eval_fail=int(nfail[0]),
                   seconds=float(time.perf_counter() - t0))
    except Exception as exc:
        rec = dict(i=int(i), kscale=float(kscale), patch=patch, V=None,
                   grad_norm=None, error=type(exc).__name__, nit=int(res.nit),
                   seconds=float(time.perf_counter() - t0))
    return rec, x[:N_COORD] + 1j * x[N_COORD:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--maxiter", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    d = np.load(os.path.join(DATA5, "starts.npz"), allow_pickle=True)
    singlet = d["singlet"]
    keep = np.zeros(N_COORD, bool)
    keep[:IDX_PHI0] = True
    keep[IDX_PHI0:] = singlet
    free_patch = np.concatenate([keep, keep])
    free_full = np.ones(2 * N_COORD, bool)
    rng = np.random.default_rng(20260804)
    sel = rng.choice(len(d["S"]), min(args.n, len(d["S"])), replace=False)
    jobs = []
    for i in sel:
        z = np.concatenate([[d["S"][i]], d["T"][i], d["Phi"][i]])
        pa = str(d["patch"][i])
        jobs.append((int(i), z, float(d["kscale"][i]), pa,
                     free_patch if pa == "patch" else free_full, args.maxiter))
    ks = sorted(set(float(x) for x in d["kscale"]))
    print("saddle sweep: %d starts, maxiter %d" % (len(jobs), args.maxiter), flush=True)
    t0 = time.perf_counter()
    out, zs = [], []
    with mp.Pool(args.workers, initializer=_init, initargs=(ks,)) as pool:
        for k, (r, z) in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1)):
            out.append(r)
            zs.append(z)
            if (k + 1) % 10 == 0:
                print("  %d/%d (%.0f s)" % (k + 1, len(jobs), time.perf_counter() - t0), flush=True)
    with open(os.path.join(DATA5, "saddle.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    np.savez_compressed(os.path.join(DATA5, "saddle_endpoints.npz"), z=np.array(zs),
                        kscale=np.array([r["kscale"] for r in out]),
                        patch=np.array([r["patch"] for r in out]),
                        tag=np.array(["saddle_run%d" % r["i"] for r in out]))
    gg = [r["grad_norm"] for r in out if r.get("grad_norm") is not None]
    print("done %.0f s; |grad| min %.3e median %.3e; runs with |grad|<1e-8 : %d/%d" %
          (time.perf_counter() - t0, min(gg), float(np.median(gg)),
           sum(1 for v in gg if v < 1e-8), len(out)))


if __name__ == "__main__":
    mp.freeze_support()
    main()
