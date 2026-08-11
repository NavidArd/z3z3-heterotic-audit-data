"""Stage 5 -- the unpenalized multistart stationary-point search.

Production evaluator: **Implementation B** ([ref] suggested pairing -- B's analytic
gradient is ~1.2 ms from a cached `Eval`, which is what a minimiser wants).  Implementation A is
the verifier and is never imported here (colliding module names; separate process, separate
script).

OBJECTIVE: `V = V_F + V_D` itself, UNPENALIZED (charter Sec.1.7; [ref] 2026-07-12 -- the
retraction was caused by minimising a penalized objective and never checking the
unpenalized gradient).  There is no penalty term anywhere in this file.  The only constraint is
the coordinate BOX, imposed by L-BFGS-B's own bounds, and every reported point states whether it
sits on a wall.

Real coordinates: x = [Re z (262), Im z (262)], the same packing as `hessian.realify`.
Gradient packing (verified against central differences in the transcript):
    dV/dRe z^I = 2 Re (dV/dz^I),   dV/dIm z^I = -2 Im (dV/dz^I).

Two box regimes are run over the SAME 216 starts:
  * `boxD4`  -- |Re Phi|, |Im Phi| <= 0.0706, i.e. max_I |Phi_I|^2 <= 1e-2, the D4 truncation gate;
  * `boxEXT` -- <= 0.30, DELIBERATELY OUTSIDE D4, so that a wall in `boxD4` can be told apart from
    a genuine interior minimum.  Every `boxEXT` result carries its measured D4 status.

Usage:  python numerics/code/stage5/stage5_search_B.py [--box boxD4|boxEXT|both] [--workers 6]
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
IMPL_B = os.path.normpath(os.path.join(HERE, "..", "stage4_impl_B"))
sys.path.insert(0, IMPL_B)
DATA5 = os.path.normpath(os.path.join(HERE, "..", "..", "data", "stage5"))

from frozen_inputs import IDX_PHI0, N_COORD, N_FIELDS, load_spectrum   # noqa: E402
from potential import Model, Params, Point                             # noqa: E402

RE_S_LIM, IM_S_LO, IM_S_HI = 3.0, 0.60, 6.00
RE_T_LIM, IM_T_LO, IM_T_HI = 1.60, 0.90, 4.00
BOXES = {"boxD4": 0.0706, "boxEXT": 0.30}
_G = {}


def _init(kscale_list):
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"
    spec = load_spectrum(adopted_rule="W4")
    _G["spec"] = spec
    _G["models"] = {float(k): Model(spec, Params(kappa_scale=float(k))) for k in kscale_list}


def bounds_vec(phi_box):
    lo = np.empty(2 * N_COORD)
    hi = np.empty(2 * N_COORD)
    lo[:N_COORD] = -RE_T_LIM
    hi[:N_COORD] = RE_T_LIM
    lo[0], hi[0] = -RE_S_LIM, RE_S_LIM
    lo[IDX_PHI0:N_COORD], hi[IDX_PHI0:N_COORD] = -phi_box, phi_box
    lo[N_COORD:] = IM_T_LO
    hi[N_COORD:] = IM_T_HI
    lo[N_COORD], hi[N_COORD] = IM_S_LO, IM_S_HI
    lo[N_COORD + IDX_PHI0:], hi[N_COORD + IDX_PHI0:] = -phi_box, phi_box
    return lo, hi


def pack(S, T, Phi):
    z = np.empty(N_COORD, dtype=complex)
    z[0], z[1:4], z[4:] = S, T, Phi
    return np.concatenate([z.real, z.imag])


def unpack(x):
    return x[:N_COORD] + 1j * x[N_COORD:]


def grad_real(g):
    return np.concatenate([2.0 * g.real, -2.0 * g.imag])


def canonical_grad_norm(model, ev, g):
    """||grad V||_can = sqrt( 2 K^{I Jb} d_I V conj(d_J V) ) -- the metric-invariant gradient norm."""
    u = ev.Kinv @ g
    return float(np.sqrt(max(0.0, 2.0 * np.real(np.vdot(g, u)))))


def run_one(job):
    try:
        return _run_one(job)
    except Exception as exc:                    # never let one start kill the campaign
        (i, S, T, Phi, kscale, patch, kind, tag, boxname, free_mask, maxiter) = job
        z = np.empty(N_COORD, dtype=complex)
        z[0], z[1:4], z[4:] = S, T, Phi
        return (dict(i=int(i), kind=str(kind), tag=str(tag), patch=str(patch), box=boxname,
                     kscale=float(kscale), V=float("nan"), V_F=float("nan"), V_D=float("nan"),
                     grad_real_norm=float("nan"), grad_proj_norm=float("nan"),
                     grad_can_norm=float("nan"), grad_full_norm=float("nan"),
                     n_at_wall=-1, n_push_out=-1, ImS=float(S.imag), ReS=float(S.real),
                     ImT=[float(t.imag) for t in T], ReT=[float(t.real) for t in T],
                     max_absPhi2=float(np.max(np.abs(Phi) ** 2)),
                     sum_absPhi2=float(np.sum(np.abs(Phi) ** 2)), n_active=-1,
                     maxD_abelian=float("nan"), maxD_na=float("nan"), kappa_FI=float("nan"),
                     nit=-1, nfev=-1, status=-99, exit_reason="hard_failure:%s" % type(exc).__name__,
                     seconds=0.0, minK=None), z)


def _run_one(job):
    (i, S, T, Phi, kscale, patch, kind, tag, boxname, free_mask, maxiter) = job
    model = _G["models"][float(kscale)]
    phi_box = BOXES[boxname]
    lo, hi = bounds_vec(phi_box)
    x0 = np.clip(pack(S, T, Phi), lo, hi)
    free = free_mask
    xfix = x0.copy()

    n_ev = [0]
    last_ok = [x0[free].copy()]

    class DomainExit(Exception):
        pass

    def fg(xf):
        x = xfix.copy()
        x[free] = xf
        try:
            ev = model.evaluate(Point.from_vector(unpack(x)))
            g = model.grad_V(ev)
        except Exception:
            # V is not DEFINED here (K_{I Jb} singular / D7 fails).  No penalty is invented:
            # the trajectory has left the domain and the run terminates as a DOMAIN EXIT at the
            # last point where V existed.  Charter Sec.1.7 -- unpenalized objective only.
            raise DomainExit()
        n_ev[0] += 1
        last_ok[0] = xf.copy()
        return ev.V, grad_real(g)[free]

    t0 = time.perf_counter()
    exit_reason = "converged_or_maxiter"
    try:
        res = minimize(fg, x0[free], jac=True, method="L-BFGS-B",
                       bounds=list(zip(lo[free], hi[free])),
                       options=dict(maxiter=maxiter, maxfun=4 * maxiter, ftol=1e-18, gtol=1e-16,
                                    maxcor=20))
        xstar, nit, status = res.x, int(res.nit), int(res.status)
    except DomainExit:
        exit_reason = "domain_exit_D7"
        xstar, nit, status = last_ok[0], -1, -9
    dt = time.perf_counter() - t0
    x = xfix.copy()
    x[free] = xstar
    z = unpack(x)
    ev = model.evaluate(Point.from_vector(z))
    g = model.grad_V(ev)
    gr = grad_real(g)

    # wall diagnosis: which FREE coordinates sit on a bound, and does the gradient push outward?
    tolw = 1e-9
    at_lo = free & (x <= lo + tolw)
    at_hi = free & (x >= hi - tolw)
    push_out = float(np.sum((at_lo & (gr > 0)) | (at_hi & (gr < 0))))
    gr_int = gr.copy()
    gr_int[~free] = 0.0
    gr_int[(at_lo & (gr > 0)) | (at_hi & (gr < 0))] = 0.0     # projected (KKT) gradient

    out = dict(
        i=int(i), kind=str(kind), tag=str(tag), patch=str(patch), box=boxname,
        kscale=float(kscale), V=float(ev.V), V_F=float(ev.V_F), V_D=float(ev.V_D),
        grad_real_norm=float(np.linalg.norm(gr[free])),
        grad_proj_norm=float(np.linalg.norm(gr_int)),
        grad_can_norm=canonical_grad_norm(model, ev, g),
        grad_full_norm=float(np.linalg.norm(gr)),          # incl. FIXED (off-patch) components
        n_at_wall=int(at_lo.sum() + at_hi.sum()), n_push_out=int(push_out),
        ImS=float(z[0].imag), ReS=float(z[0].real),
        ImT=[float(t.imag) for t in z[1:4]], ReT=[float(t.real) for t in z[1:4]],
        max_absPhi2=float(np.max(np.abs(z[4:]) ** 2)),
        sum_absPhi2=float(np.sum(np.abs(z[4:]) ** 2)),
        n_active=int(np.sum(np.abs(z[4:]) > 1e-8)),
        maxD_abelian=float(np.max(np.abs(ev.D_abelian))),
        maxD_na=float(max(np.max(np.abs(v)) if v.size else 0.0
                          for v in ev.D_nonabelian.values())),
        kappa_FI=float(ev.kappa_FI), nit=nit, nfev=int(n_ev[0]),
        status=status, exit_reason=exit_reason, seconds=float(dt),
    )
    try:
        out["minK"] = float(np.linalg.eigvalsh(ev.K_metric).min())
    except Exception:
        out["minK"] = None
    return out, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--box", default="both")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--maxiter", type=int, default=3000)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    d = np.load(os.path.join(DATA5, "starts.npz"), allow_pickle=True)
    singlet = d["singlet"]
    n = len(d["S"]) if not args.limit else args.limit

    free_patch = np.zeros(2 * N_COORD, dtype=bool)
    free_full = np.ones(2 * N_COORD, dtype=bool)
    keep = np.zeros(N_COORD, dtype=bool)
    keep[:IDX_PHI0] = True
    keep[IDX_PHI0:] = singlet
    free_patch[:N_COORD] = keep
    free_patch[N_COORD:] = keep

    boxes = list(BOXES) if args.box == "both" else [args.box]
    jobs = []
    for bn in boxes:
        for i in range(n):
            patch = str(d["patch"][i])
            jobs.append((i, complex(d["S"][i]), d["T"][i], d["Phi"][i], float(d["kscale"][i]),
                         patch, str(d["kind"][i]), str(d["tag"][i]), bn,
                         free_patch if patch == "patch" else free_full, args.maxiter))

    kscales = sorted(set(float(x) for x in d["kscale"]))
    print("launching %d runs on %d workers" % (len(jobs), args.workers), flush=True)
    t0 = time.perf_counter()
    results, endpoints = [], []
    with mp.Pool(args.workers, initializer=_init, initargs=(kscales,)) as pool:
        for k, (r, z) in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1)):
            results.append(r)
            endpoints.append(z)
            if (k + 1) % 20 == 0:
                print("  %d/%d  (%.0f s)" % (k + 1, len(jobs), time.perf_counter() - t0),
                      flush=True)
                with open(os.path.join(DATA5, "search_B_partial.json"), "w") as fh:
                    json.dump(results, fh)
    print("done in %.0f s" % (time.perf_counter() - t0))

    order = np.argsort([r["i"] + 1e6 * (r["box"] == "boxEXT") for r in results])
    results = [results[j] for j in order]
    endpoints = [endpoints[j] for j in order]
    with open(os.path.join(DATA5, "search_B.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1)
    np.savez_compressed(os.path.join(DATA5, "search_B_endpoints.npz"),
                        z=np.array(endpoints),
                        kscale=np.array([r["kscale"] for r in results]),
                        box=np.array([r["box"] for r in results]),
                        kind=np.array([r["kind"] for r in results]),
                        patch=np.array([r["patch"] for r in results]),
                        idx=np.array([r["i"] for r in results]))
    print("wrote search_B.json (%d runs) and search_B_endpoints.npz" % len(results))


if __name__ == "__main__":
    mp.freeze_support()
    main()
