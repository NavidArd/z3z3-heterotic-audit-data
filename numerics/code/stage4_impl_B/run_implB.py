"""
Stage 4 -- Implementation B.  Driver: evaluates the three sealed test points, runs the 12 domain
gates, the seven-gate battery, the 10 required cross-checks, the Sec.10.4 W_ADS fixture arithmetic
and the analytic-gradient verification, and writes data/stage4_implB_results.json.

CONTRACT v2 REFRESH 2026-08-03.  Re-pointed EXPLICITLY at data/sp3_vf_terms.json
sha256(16) = 3f69014d59c5db8e and at the ADOPTED weight rule W4 (marker WEIGHT_RULE_W4_ADOPTED),
both taken as command-line switches so a re-point is never silent (A-7.8 step 1).

Run:  python numerics/code/stage4_impl_B/run_implB.py [--rule W4] [--sha 3f69014d59c5db8e]
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from checks import (TOL_GATED, V_F_at_constant_W, cross_checks, domain_gates, noscale)
from frozen_inputs import (ADOPTED_RULE_DEFAULT, EXPECTED_SP3_SHA16, IDX_PHI0, N_COORD,
                           load_spectrum)
from potential import THRESHOLD_ROW_LABELS, Model, Params, Point

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "data", "stage4_implB_results.json"))


def build_points(sp3):
    pts = {}
    for tp in sp3["assembly_contract"]["test_points"]:
        S = complex(tp["S"].replace(" i", "j").replace(" ", ""))
        pts[tp["name"]] = (Point.from_fixture(S, tp["Re_T"], tp["Im_T"], tp["Phi_scale"]),
                           tp["reference"])
    return pts


def grad_check(model: Model, pt: Point, which="V", n_dir=4, seed=20260803):
    """Verify the analytic gradient against finite differences.

    V is real, so with g_L = dV/dz^L the real-coordinate derivatives are
        dV/dx_L = 2 Re g_L,   dV/d(Im z_L) = -2 Im g_L.

    Two independent tests:
      (a) DIRECTIONAL, over random unit directions in the full 524-real-dimensional tangent
          space, with a 5-point stencil -- immune to the per-component cancellation that makes a
          component-wise relative comparison meaningless when one component is ~1e-11 of the norm;
      (b) COMPONENT-WISE over a probe set, with the FD step chosen as the best of a scan, so that
          the reported number is the analytic error and not the FD noise floor.
    """
    ev = model.evaluate(pt)
    g = model.grad_V(ev) if which == "V" else (
        model.grad_V_F(ev) if which == "V_F" else model.grad_V_D(ev))

    def val(v):
        e = model.evaluate(Point.from_vector(v))
        return e.V if which == "V" else (e.V_F if which == "V_F" else e.V_D)

    v0 = pt.as_vector()
    scale = np.maximum(np.abs(v0), 1.0)
    rng = np.random.default_rng(seed)

    # (a) directional
    worst_dir = 0.0
    for _ in range(n_dir):
        dx = rng.normal(size=N_COORD) * scale
        dy = rng.normal(size=N_COORD) * scale
        nrm = np.sqrt((dx ** 2).sum() + (dy ** 2).sum())
        dx, dy = dx / nrm, dy / nrm
        d = dx + 1j * dy
        an = float(np.dot(2.0 * g.real, dx) - np.dot(2.0 * g.imag, dy))
        h = 1e-5
        f = [val(v0 + k * h * d) for k in (-2, -1, 1, 2)]
        fd = (f[0] - 8 * f[1] + 8 * f[2] - f[3]) / (12 * h)
        den = max(abs(fd), abs(an))
        worst_dir = max(worst_dir, 0.0 if den < 1e-18 else abs(fd - an) / den)

    # (b) component-wise, best step of a scan
    probe = [0, 1, 2, 3] + [IDX_PHI0 + k for k in (0, 5, 40, 111, 200, 257)]
    worst_cmp = 0.0
    detail = {}
    for I in probe:
        for j, unit in enumerate((1.0 + 0j, 1j)):
            an = 2.0 * g[I].real if j == 0 else -2.0 * g[I].imag
            best = np.inf

            def _fd(h):
                vp, vm = v0.copy(), v0.copy()
                vp[I] += unit * h
                vm[I] -= unit * h
                return (val(vp) - val(vm)) / (2 * h)

            for hh in (1e-3, 1e-4, 1e-5, 1e-6):
                h = hh * scale[I]
                # Richardson: the central difference is O(h^2), so (4 f'(h/2) - f'(h))/3 is O(h^4)
                fd = (4.0 * _fd(h / 2.0) - _fd(h)) / 3.0
                den = max(abs(fd), abs(an))
                best = min(best, 0.0 if den < 1e-18 else abs(fd - an) / den)
            worst_cmp = max(worst_cmp, best)
            detail[f"z{I}_{'Re' if j == 0 else 'Im'}"] = dict(analytic=an, best_rel=best)
    return dict(directional_worst_rel=worst_dir, componentwise_worst_rel=worst_cmp,
                detail=detail)


def main(adopted_rule: str = ADOPTED_RULE_DEFAULT, sha16: str = EXPECTED_SP3_SHA16):
    t0 = time.time()
    sp = load_spectrum(adopted_rule=adopted_rule, expect_sha16=sha16)
    model = Model(sp, Params())          # C-9a is asserted inside Model.__init__
    pts = build_points(sp.sp3)

    evs, rows = {}, {}
    for nm, (pt, ref) in pts.items():
        ev = model.evaluate(pt)
        evs[nm] = ev
        ns = noscale(ev)
        mine = dict(Y=ev.Y, K=ev.K, exp_K=float(np.exp(ev.K)), W=ev.W, abs_W=abs(ev.W),
                    Kinv_DW_DWbar=ev.G, V_F=ev.V_F,
                    min_eig_K_IJbar=float(np.linalg.eigvalsh(ev.K_metric).min()),
                    max_abs_Phi_sq=float(np.max(np.abs(pt.Phi) ** 2)),
                    noscale_C1a_4x4_SandT_subblock=ns["C1a"],
                    noscale_C1T_3x3_T_subblock=ns["C1T"],
                    noscale_C1c_full_262_contraction=ns["C1c"],
                    reading_b_NOT_the_contract=ns["reading_b"],
                    # MF-3: relabelled. Superseded key, quoted in place: V_F_at_constant_W_equals_1
                    V_F_at_constant_W_equals_1_C1c_based=V_F_at_constant_W(ev),
                    V_D=ev.V_D, V=ev.V, kappa_FI=ev.kappa_FI)
        dev = {}
        for k, v in ref.items():
            if k in ("noscale_note",):
                continue
            if k == "W":
                m = mine["W"]
                r = complex(str(v).replace(" ", ""))
                dev[k] = abs(m - r) / max(abs(r), 1e-300) if abs(r) else abs(m - r)
            elif k in mine:
                m, r = mine[k], float(v)
                dev[k] = abs(m - r) / max(abs(r), 1e-300) if abs(r) else abs(m - r)
        rows[nm] = dict(mine=mine, reference=ref, rel_dev=dev,
                        max_rel_dev_gated=max(v for k, v in dev.items()
                                              if k != "noscale_C1c_full_262_contraction"))

    gates = {nm: domain_gates(model, ev) for nm, ev in evs.items()}
    published = {nm: ref for nm, (pt, ref) in pts.items()}
    xchecks = cross_checks(model, evs, published)

    # Sec.10.4 W_ADS fixture arithmetic (checked even at s_ADS = 0)
    ads = {}
    for nm, S in (("S=1.989437i", 1.989437j), ("S=0.05+1.989437i", 0.05 + 1.989437j)):
        w = model.W_ADS(Point(S, np.array([2.005212j] * 3), np.zeros(258, dtype=complex)),
                        det_M=1e-3)
        ads[nm] = dict(W_ADS=w, abs_W_ADS=abs(w))

    # analytic-gradient verification
    grads = {}
    for nm, (pt, _ref) in pts.items():
        grads[nm] = {w: grad_check(model, pt, w) for w in ("V", "V_F", "V_D")}

    result = dict(
        meta=dict(implementation="Stage 4 -- Implementation B", produced="2026-08-03",
                  contract="v2 -- W4 [ref] A-7)",
                  sp3_sha256_16=sp.sp3_sha16, adopted_weight_rule=adopted_rule,
                  threshold_row_order=list(THRESHOLD_ROW_LABELS),
                  convention="M", coordinates=N_COORD, fields=258, terms_live=len(model.live),
                  fixture="TEST FIXTURE F-A", s_ADS=model.p.s_ADS,
                  markers_asserted=["W_EXC_ABSENT_IN_REGIME_O",
                                    "KAHLER_CONE_WALLS_NOT_TESTABLE_IN_REGIME_O",
                                    sp.weight_rule["MARKER"]],
                  tolerance_gated=TOL_GATED,
                  runtime_s=None),
        test_points=rows, domain_gates=gates, cross_checks=xchecks,
        W_ADS_fixture=ads, gradient_verification=grads)
    result["meta"]["runtime_s"] = time.time() - t0

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, default=_enc)
    print(json.dumps(_summary(result), indent=1, default=_enc))
    print("\nwrote", OUT, f"({result['meta']['runtime_s']:.1f} s)")


def _enc(o):
    if isinstance(o, complex):
        return {"re": o.real, "im": o.imag}
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    return str(o)


def _summary(r):
    s = {"test_points": {k: dict(V_F=v["mine"]["V_F"], ref=v["reference"]["V_F"],
                                 max_rel_dev=v["max_rel_dev_gated"], V_D=v["mine"]["V_D"])
                         for k, v in r["test_points"].items()},
         "cross_checks": {k: (v[0] if isinstance(v, (list, tuple)) else v)
                          for k, v in r["cross_checks"].items()},
         "gradient": {nm: {w: dict(dir=d["directional_worst_rel"],
                                   cmp=d["componentwise_worst_rel"])
                           for w, d in v.items()}
                      for nm, v in r["gradient_verification"].items()}}
    s["gates"] = {}
    for nm, g in r["domain_gates"].items():
        s["gates"][nm] = {k: (v[0] if isinstance(v, (list, tuple)) else "see json")
                          for k, v in g.items() if k != "D8_seven_gate_battery"}
        s["gates"][nm]["D8_battery"] = {k: (v[0] if isinstance(v, (list, tuple)) else v)
                                        for k, v in g["D8_seven_gate_battery"].items()}
    return s


if __name__ == "__main__":
    _ap = argparse.ArgumentParser()
    _ap.add_argument("--rule", default=ADOPTED_RULE_DEFAULT,
                     help="adopted weight rule tag (C-10; asserted against the contract)")
    _ap.add_argument("--sha", default=EXPECTED_SP3_SHA16,
                     help="expected sha256(16) of data/sp3_vf_terms.json")
    _a = _ap.parse_args()
    main(adopted_rule=_a.rule, sha16=_a.sha)
