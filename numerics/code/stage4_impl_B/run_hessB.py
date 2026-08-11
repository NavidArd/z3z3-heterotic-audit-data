"""
Stage 5 -- Implementation B.  Verification driver for the analytic Hessian of V = V_F + V_D.

Runs, and writes data/stage5_hessB_results.json:

  1. LEVEL-2 CONVENTION GATE.  The Hessian's own v-jet engine re-derives K_I, K_{IJb}, K_{IJ}
     and they are compared to the FROZEN evaluator's independently-coded versions.  A convention
     slip [ref] clause (i)) shows up here before it can reach a spectrum.

  2. FINITE-DIFFERENCE VERIFICATION at the 3 sealed points + 12 self-generated admissible points,
     separately for V, V_F and V_D.  EVERY finite difference is taken of the FROZEN evaluator's
     `Model.evaluate`, never of a re-implementation of V -- the point of the exercise is to verify
     the Hessian against the frozen potential, not against a second opinion about it.
       (a) directional, 5-point stencil (O(h^4)), h scanned -- the headline residual;
       (b) directional, 3-point stencil (O(h^2)), h ladder -- reported so the TRUNCATION error can
           be seen to fall as h^2 until the roundoff floor, which is the actual evidence that the
           analytic object is the derivative and not merely close to it;
       (c) component-wise on a probe set, via the 4-point mixed stencil, in the REAL 524 basis --
           the only test that sees individual off-diagonal entries.

     WHY THE SELF-GENERATED POINTS CARRY NON-ZERO delta_GS AND c_a^{(j)}.  The frozen fixture F-A
     sets delta_GS^a = 0 and c_a^{(j)} = 0.  At those values the Green-Schwarz mixing in Y, the
     entire eta-threshold sector of Re f_a, and hence dg^2, ddg^2 and dd-bar g^2 are IDENTICALLY
     ZERO -- every one of those code paths would go untested by any battery run only at the
     fixture.  That is precisely the shape of the failure mode [ref] records (a wrong
     branch that survives because the number it multiplies is zero), so points G9-G12 switch them
     on.  These are PARAMETER PROBES of the derivative code, NOT physics: delta_GS^a and c_a^{(j)}
     remain U4/U13 open parameters and nothing here rules on their values.

  3. P1 SPECTRUM CHECK against the frozen v2 record: K_{IJb} min eig and the 66/1/195 degeneracy
     structure, plus the raw and canonically normalized Hessian spectra.

  4. COST per Hessian call.

Run:  python numerics/code/stage4_impl_B/run_hessB.py
"""

from __future__ import annotations

import os

# BLAS threads MUST be pinned before numpy is imported in the parent AND set explicitly (not
# setdefault) in every worker -- [ref], the Test-5 v2 oversubscription lesson.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json                                                                   # noqa: E402
import multiprocessing as mp                                                  # noqa: E402
import time                                                                   # noqa: E402

import numpy as np                                                            # noqa: E402

from frozen_inputs import IDX_PHI0, N_COORD, load_spectrum                    # noqa: E402
from hessian import HessianB, kahler_jets, realify                            # noqa: E402
from potential import Model, Params, Point                                    # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "data", "stage5_hessB_results.json"))

# frozen Stage-4 v2 record at P1 [ref] and Sec.5.1)
P1_MIN_EIG_K = 0.062175518946627574
P1_SPECTRUM = [(0.0621755189466, 66), (0.0631654547459, 1), (0.2493501933960, 195)]

# 8 real-basis probe indices: Re S, Re T1, Re T2, Re Phi_1, Re Phi_78, Im S, Im T3, Im Phi_141.
# Chosen to cover moduli-moduli, moduli-matter, matter-matter and Re/Im mixed entries.
PROBE = [0, 1, 2, IDX_PHI0 + 0, IDX_PHI0 + 77,
         N_COORD + 0, N_COORD + 3, N_COORD + IDX_PHI0 + 140]


# ----------------------------------------------------------------------------------------------
# points
# ----------------------------------------------------------------------------------------------

def sealed_points(sp3):
    out = []
    for tp in sp3["assembly_contract"]["test_points"]:
        S = complex(tp["S"].replace(" i", "j").replace(" ", ""))
        out.append((tp["name"], Point.from_fixture(S, tp["Re_T"], tp["Im_T"], tp["Phi_scale"]),
                    Params(), "sealed"))
    return out


def generated_points(seed=20260803, n=12):
    """Self-generated admissible configurations.  G9-G12 switch on delta_GS and c_thresh."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        S = complex(rng.uniform(-0.5, 0.5), rng.uniform(1.6, 3.0))
        ReT = rng.uniform(-0.5, 0.5, 3)
        ImT = rng.uniform(1.25, 2.4, 3)
        scale = 10 ** rng.uniform(-2.6, -1.4)
        r = scale * rng.uniform(0.4, 1.6, 258)
        th = rng.uniform(0, 2 * np.pi, 258)
        pt = Point(S, ReT + 1j * ImT, r * np.exp(1j * th))
        p = Params()
        tag = "generated, fixture params"
        if i >= 8:
            p.delta_GS = rng.uniform(-30.0, 30.0, 3)
            p.c_thresh = rng.uniform(-4.0, 4.0, (12, 3))
            p.kappa_scale = float(10 ** rng.uniform(-1, 0))
            tag = "generated, PARAMETER PROBE (delta_GS != 0, c_thresh != 0, kappa_scale != 1)"
        out.append((f"G{i+1}", pt, p, tag))
    return out


# ----------------------------------------------------------------------------------------------
# finite-difference machinery
# ----------------------------------------------------------------------------------------------

def _val(model, v, which):
    e = model.evaluate(Point.from_vector(v))
    return {"V": e.V, "V_F": e.V_F, "V_D": e.V_D}[which]


def fd_directional(model, v0, Hr, which, rng, scale, n_dir=3):
    """(a) 5-point O(h^4) best-of-scan  and  (b) 3-point O(h^2) ladder, along random directions."""
    best5, ladders = 0.0, []
    for _ in range(n_dir):
        dx = rng.normal(size=N_COORD) * scale
        dy = rng.normal(size=N_COORD) * scale
        nn = np.sqrt((dx ** 2).sum() + (dy ** 2).sum())
        dx, dy = dx / nn, dy / nn
        d = dx + 1j * dy
        u = np.concatenate([dx, dy])
        an = float(u @ Hr @ u)

        b5 = np.inf
        for h in (3e-3, 1e-3, 3e-4, 1e-4, 3e-5):
            f = [_val(model, v0 + k * h * d, which) for k in (-2, -1, 0, 1, 2)]
            fd = (-f[0] + 16 * f[1] - 30 * f[2] + 16 * f[3] - f[4]) / (12 * h * h)
            den = max(abs(fd), abs(an), 1e-300)
            b5 = min(b5, abs(fd - an) / den)
        best5 = max(best5, b5)

        lad = {}
        for h in (1.6e-2, 8e-3, 4e-3, 2e-3, 1e-3):
            f = [_val(model, v0 + k * h * d, which) for k in (-1, 0, 1)]
            fd = (f[0] - 2 * f[1] + f[2]) / (h * h)
            lad[f"{h:.1e}"] = abs(fd - an) / max(abs(an), 1e-300)
        ladders.append(lad)
    return best5, ladders


def fd_componentwise(model, v0, Hr, which, scale):
    """(c) individual entries of the REAL 524x524 Hessian via the 4-point mixed stencil.

    TWO metrics are reported, and the reason is the one `run_implB.py::grad_check` already records
    for the gradient: a per-ENTRY relative comparison is meaningless when the entry is a vanishing
    fraction of the matrix.  Several probed entries here are STRUCTURALLY zero -- V_D does not
    depend on Re S at all (S enters only through Im S in Re f_a and through Y in kappa_FI), and at
    c_a^{(j)} = 0 it does not depend on Re T_a either -- so both analytic and FD return exactly
    0.0, while other entries sit at ~1e-17 against a matrix of scale ~1e-3, far below the FD noise
    floor eps*|V|/h^2.  Dividing by such an entry manufactures a "relative error" of order 1 that
    says nothing about the analytic derivative.  So:

      abs_over_norm   = max |fd - analytic| / max|H_real|   -- the honest accuracy statement,
                        valid for every entry including the structurally-zero ones;
      rel_significant = max |fd - analytic| / |analytic|, restricted to entries carrying at least
                        1e-8 of the matrix scale -- the entries for which a relative error exists.
    """
    nrm = max(float(np.max(np.abs(Hr))), 1e-300)
    n = N_COORD
    worst_abs, worst_rel, n_sig, detail = 0.0, 0.0, 0, {}
    for a in PROBE:
        for b in PROBE:
            if b < a:
                continue
            ia, ib = a % n, b % n
            ua = (1.0 + 0j) if a < n else 1j
            ub = (1.0 + 0j) if b < n else 1j
            an = float(Hr[a, b])
            best = np.inf
            for hh in (1e-3, 3e-4, 1e-4):
                ha, hb = hh * scale[ia], hh * scale[ib]
                acc = 0.0
                for sa in (1, -1):
                    for sb in (1, -1):
                        v = v0.copy()
                        v[ia] += sa * ha * ua
                        v[ib] += sb * hb * ub
                        acc += sa * sb * _val(model, v, which)
                best = min(best, abs(acc / (4 * ha * hb) - an))
            worst_abs = max(worst_abs, best / nrm)
            sig = abs(an) >= 1e-8 * nrm
            if sig:
                n_sig += 1
                worst_rel = max(worst_rel, best / abs(an))
            detail[f"({a},{b})"] = dict(analytic=an, abs_dev=best,
                                        abs_over_norm=best / nrm, significant=bool(sig))
    return dict(abs_over_norm=worst_abs, rel_significant=worst_rel,
                n_significant=n_sig, n_probed=len(detail), matrix_norm=nrm, detail=detail)


# ----------------------------------------------------------------------------------------------
# per-point worker
# ----------------------------------------------------------------------------------------------

_SPEC = None


def _init():
    global _SPEC
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    _SPEC = load_spectrum()


def _work(arg):
    nm, pt, params, tag = arg
    model = Model(_SPEC, params)
    H = HessianB(model)
    ev = model.evaluate(pt)
    J = kahler_jets(model, pt)
    lvl2 = H.selfcheck_level2(ev, J)

    t_hess = np.inf
    for _ in range(2):
        t0 = time.perf_counter()
        he = H.hessian(ev)
        t_hess = min(t_hess, time.perf_counter() - t0)

    v0 = pt.as_vector()
    scale = np.maximum(np.abs(v0), 1.0)
    rng = np.random.default_rng(abs(hash(nm)) % (2 ** 31))

    fd = {}
    for which, (A, B) in (("V", (he.A, he.B)), ("V_F", (he.A_F, he.B_F)),
                          ("V_D", (he.A_D, he.B_D))):
        Hr = realify(A, B)
        b5, lad = fd_directional(model, v0, Hr, which, rng, scale)
        fd[which] = dict(directional_best5_worst_rel=b5, directional_h2_ladder=lad,
                         componentwise=fd_componentwise(model, v0, Hr, which, scale))

    raw = HessianB.raw_spectrum(he)
    can = HessianB.canonical_spectrum(he)
    row = dict(tag=tag,
               params=dict(delta_GS=list(params.delta_GS),
                           c_thresh_nonzero=bool(np.any(params.c_thresh != 0)),
                           kappa_scale=params.kappa_scale),
               domain=he.domain, level2_selfcheck=lvl2,
               sym_residual=he.sym_residual, herm_residual=he.herm_residual,
               fd=fd, hessian_seconds=t_hess, V=ev.V, V_F=ev.V_F, V_D=ev.V_D,
               spectrum=dict(raw_min=float(raw.min()), raw_max=float(raw.max()),
                             canonical_min=float(can.min()), canonical_max=float(can.max()),
                             canonical_n_negative=int((can < 0).sum()),
                             g_real_min_eig=float(np.linalg.eigvalsh(he.g_real).min())))
    return nm, row


# ----------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------

def main(workers=6):
    t_start = time.time()
    sp = load_spectrum()
    pts = sealed_points(sp.sp3) + generated_points()

    with mp.Pool(workers, initializer=_init) as pool:
        got = pool.map(_work, pts, chunksize=1)
    results = dict(got)
    for nm, row in got:
        print(f"{nm:24s} dom={'PASS' if row['domain']['all_pass'] else row['domain']['failed']} "
              f"FD(V)={row['fd']['V']['directional_best5_worst_rel']:.2e} "
              f"cmp/|H|={row['fd']['V']['componentwise']['abs_over_norm']:.2e} "
              f"{row['hessian_seconds']*1e3:.0f} ms", flush=True)

    # ---- P1 K-metric spectrum, against the frozen v2 record
    model = Model(sp, Params())
    p1 = [p for p in pts if p[0] == "P1_isotropic_origin"][0][1]
    ev1 = model.evaluate(p1)
    kv = np.linalg.eigvalsh(ev1.K_metric)
    clusters = HessianB.degeneracy(kv, tol=1e-12)
    ok = (len(clusters) == len(P1_SPECTRUM)
          and all(abs(c[0] - r[0]) < 5e-12 and c[1] == r[1]
                  for c, r in zip(clusters, P1_SPECTRUM)))
    he1 = HessianB(model).hessian(ev1)
    results["_P1_spectrum_check"] = dict(
        min_eig_K=float(kv.min()), frozen_min_eig_K=P1_MIN_EIG_K,
        min_eig_abs_dev=abs(float(kv.min()) - P1_MIN_EIG_K),
        clusters=[[v, m] for v, m in clusters], frozen_clusters=[list(x) for x in P1_SPECTRUM],
        structure_reproduced=bool(ok), total=int(sum(m for _, m in clusters)),
        V_F_hessian_is_identically_zero=bool(np.max(np.abs(he1.A_F)) == 0.0
                                             and np.max(np.abs(he1.B_F)) == 0.0),
        hessian_raw_extremes=[float(HessianB.raw_spectrum(he1).min()),
                              float(HessianB.raw_spectrum(he1).max())],
        hessian_canonical_extremes=[float(HessianB.canonical_spectrum(he1).min()),
                                    float(HessianB.canonical_spectrum(he1).max())])

    tim = [r["hessian_seconds"] for _, r in got]
    results["_meta"] = dict(
        implementation="Stage 5 -- Implementation B (analytic Hessian)",
        produced="2026-08-03", sp3_sha256_16=sp.sp3_sha16,
        adopted_weight_rule=sp.weight_rule["contract_tag"], convention="M",
        chiral_coordinates=N_COORD, real_dimension=2 * N_COORD, points=len(pts),
        probe_indices=PROBE, workers=workers,
        hessian_seconds_median=float(np.median(tim)), hessian_seconds_min=float(np.min(tim)),
        hessian_seconds_max=float(np.max(tim)), total_runtime_s=time.time() - t_start)

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1, default=_enc)
    print("\nP1 spectrum reproduced:", ok, clusters)
    print("wrote", OUT, f"({results['_meta']['total_runtime_s']:.1f} s)")


def _enc(o):
    if isinstance(o, complex):
        return {"re": o.real, "im": o.imag}
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, tuple):
        return list(o)
    return str(o)


if __name__ == "__main__":
    mp.freeze_support()
    main()
