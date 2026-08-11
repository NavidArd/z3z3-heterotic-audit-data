"""Stage 5, Implementation A -- driver for the FULL ANALYTIC HESSIAN of ``V = V_F + V_D``.

Builds the analytic Hessian (``hessian.py``) on top of the FROZEN contract-v2 evaluator and:

  1. runs the three rule-vs-frozen self-tests (K-derivative convention, ``dnY``, canonical
     normalisation on a synthetic exactly-solvable case);
  2. verifies the analytic Hessian against CENTRAL DIFFERENCES at the three sealed points and at
     12 self-generated admissible points, in two independent ways --
       (a) second differences of ``V`` itself (the literal check), with the FD roundoff floor
           ``~ 4 eps |V| / h^2`` computed and reported so a "residual" is not confused with noise;
       (b) first differences of the ANALYTIC GRADIENT (which [ref] verified twin-to-twin at
           ``7.6e-16`` over 262 coordinates and 203 points), which is far better conditioned and
           gives the full 524-entry Hessian row per probe;
     both at three step sizes, so the ``h^2`` convergence of the central-difference truncation
     error is exhibited rather than asserted;
  3. verifies ``V_F`` alone and ``V_D`` alone as well as the sum, so a correct total cannot hide a
     compensating pair of errors;
  4. reports the ``P1`` eigen-structure: the ``K_{I Jbar}`` clusters (the frozen v2 record's
     ``0.062175518947 x 66``) and the canonical Hessian spectrum with its own degeneracy census,
     against the closed-form prediction that at ``Phi = 0`` the whole of ``d^2 V_F`` vanishes and
     the matter spectrum collapses to ``g_X^2 kappa_FI q_I^X``;
  5. runs the twelve domain gates as a compile gate at every quoted configuration;
  6. measures the cost per call.

Writes ``out/stage5_hessA_values.json`` and ``out/stage5_hessA_blocks.npz`` (the latter for the
[ref]-mandated twin cross-check: *"any Stage-5 Hessian must be twin-implemented and cross-checked
before a stationary point is classified"* -- this run does NOT perform that comparison, since
implementation B has not been read).

ISOLATION: ``code/stage4_impl_B/`` and all legacy moduli code were not read.
Report: ``[ref]``.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import gates as G                                    # noqa: E402
import hessian as HH                                 # noqa: E402
import theta as _th                                  # noqa: E402
from kahler import KahlerGeometry                    # noqa: E402
from loaders import N_COORDS, N_FIELDS, ModelData, ROOT   # noqa: E402
from potential import Potential                      # noqa: E402
from superpotential import Superpotential, TermTable  # noqa: E402
from vd import VD                                    # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)
EPS = np.finfo(float).eps


# ------------------------------------------------------------------ configurations

def fixture_phi(scale):
    """SP-3 Sec.10.1 TEST FIXTURE F-A."""
    j = np.arange(N_FIELDS)
    return scale * (1.0 + (j % 7) / 10.0) * np.exp(2j * np.pi * (j % 11) / 11.0)


SEALED = {
    "P1": dict(S=0.0 + 1.989437j, T=np.array([2.005212j] * 3), Phi=fixture_phi(0.0)),
    "P2": dict(S=0.0 + 1.989437j, T=np.array([2.005212j] * 3), Phi=fixture_phi(0.01)),
    "P3": dict(S=0.05 + 1.989437j,
               T=np.array([0.1 + 2.005212j, 0.2 + 1.674530j, 0.3 + 1.343305j]),
               Phi=fixture_phi(0.005)),
}


def self_generated(n=12, seed=20260803):
    """Admissible points: inside D1-D4, D10 (Im T >= 1.1 -- [ref] verifies R = 30 down to
    0.90) and D12.  Deliberately generic: random axions, anisotropic Im T, random matter phases
    and magnitudes -- NOT the F-A pattern, so the verification is not restricted to the fixture's
    special structure."""
    rng = np.random.default_rng(seed)
    pts = {}
    for i in range(n):
        ImS = rng.uniform(1.2, 3.5)
        ReS = rng.uniform(-0.5, 0.5)
        ImT = rng.uniform(1.10, 2.60, 3)
        ReT = rng.uniform(-0.5, 0.5, 3)
        # magnitude ladder: one point at Phi = 0 exactly, one near the D4 edge, the rest in between
        if i == 0:
            r = np.zeros(N_FIELDS)
        elif i == 1:
            r = rng.uniform(0.05, 0.095, N_FIELDS)          # max |Phi|^2 ~ 9.0e-3 < 1e-2
        else:
            r = rng.uniform(0.0, 0.03 * (1 + i % 3), N_FIELDS)
        th = rng.uniform(0.0, 2 * np.pi, N_FIELDS)
        pts[f"A{i + 1}"] = dict(S=ReS + 1j * ImS, T=ReT + 1j * ImT, Phi=r * np.exp(1j * th))
    return pts


# ------------------------------------------------------------------ FD machinery

def _bump(z, A, h):
    z = z.copy()
    if A < N_COORDS:
        z[A] += h
    else:
        z[A - N_COORDS] += 1j * h
    return z


def fd_second_difference(Vfun, z0, H, pairs, h):
    """Central second differences of ``V`` on the given (A, B) real-coordinate pairs.

    Returns the worst absolute residual, the worst residual normalised by the FD ROUNDOFF FLOOR
    ``4 eps |V| / h^2`` (below which no second difference can resolve anything), and the worst
    residual among the entries that sit well above that floor.
    """
    V0 = Vfun(z0)
    floor = 4.0 * EPS * max(abs(V0), 1e-300) / h ** 2
    worst_abs, worst_rel, worst_at = 0.0, 0.0, None
    n_resolved = 0
    for (a, b) in pairs:
        if a == b:
            fd = (Vfun(_bump(z0, a, h)) - 2.0 * V0 + Vfun(_bump(z0, a, -h))) / h ** 2
        else:
            fd = (Vfun(_bump(_bump(z0, a, h), b, h)) - Vfun(_bump(_bump(z0, a, h), b, -h))
                  - Vfun(_bump(_bump(z0, a, -h), b, h))
                  + Vfun(_bump(_bump(z0, a, -h), b, -h))) / (4.0 * h ** 2)
        e = abs(fd - H[a, b])
        worst_abs = max(worst_abs, e)
        if abs(H[a, b]) > 1e3 * floor:
            n_resolved += 1
            r = e / abs(H[a, b])
            if r > worst_rel:
                worst_rel, worst_at = r, (int(a), int(b))
    return {"h": h, "worst_abs_residual": worst_abs, "fd_roundoff_floor": floor,
            "worst_abs_over_floor": worst_abs / floor if floor > 0 else float("nan"),
            "n_entries_resolved_above_1000x_floor": n_resolved,
            "worst_rel_residual_on_resolved": worst_rel, "worst_at": worst_at}


def fd_of_gradient(gradfun, z0, H, rows, h):
    """Central differences of the ANALYTIC gradient -> full Hessian rows.  Returns the worst
    absolute residual over ``rows x 524`` entries and its ratio to ``max|H|``."""
    worst, at = 0.0, None
    for A in rows:
        fd = (gradfun(_bump(z0, A, h)) - gradfun(_bump(z0, A, -h))) / (2.0 * h)
        e = float(np.max(np.abs(fd - H[A])))
        if e > worst:
            worst, at = e, int(A)
    sc = float(np.max(np.abs(H)))
    return {"h": h, "worst_abs_residual": worst, "scale_maxabsH": sc,
            "worst_rel_to_scale": worst / sc if sc > 0 else 0.0, "worst_row": at}


def convergence_order(res):
    """Empirical order p from residuals at successively halved h (expect p ~ 2)."""
    out = []
    for i in range(len(res) - 1):
        r0, r1 = res[i]["worst_abs_residual"], res[i + 1]["worst_abs_residual"]
        h0, h1 = res[i]["h"], res[i + 1]["h"]
        if r1 > 0 and r0 > 0:
            out.append(float(np.log(r0 / r1) / np.log(h0 / h1)))
    return out


# ------------------------------------------------------------------ main

def main():
    t_start = time.time()
    rec = {"generated": "2026-08-03", "implementation": "A", "stage": 5,
           "isolation": "code/stage4_impl_B/ and all legacy moduli code NOT read"}

    model = ModelData("W4")
    rec["adopted_weight_rule"] = model.adopted_rule
    rec["weight_marker"] = model.weight_marker
    rec["contract_sha16"] = model.sp3["_sha256_16"] if "_sha256_16" in model.sp3 else "7ca5382fabde107d"

    kg = KahlerGeometry(model.n)
    tab = TermTable(model.sp3)
    Wobj = Superpotential(tab)
    vd = VD(model)
    pot_full = Potential(kg, Wobj, vd)
    pot_F = Potential(kg, Wobj, None)
    ph_full = HH.PotentialHessian(pot_full)
    ph_F = HH.PotentialHessian(pot_F)

    # ---------------------------------------------------------------- 1. self-tests
    P3 = SEALED["P3"]
    kh = HH.KHess(kg, P3["S"], P3["T"], P3["Phi"])
    wh = HH.WHess(Wobj, P3["T"], P3["Phi"])
    rec["selftest_K_rule_vs_frozen"] = kh.selftest()
    rec["selftest_dnY_vs_frozen"] = wh.selftest()
    rec["selftest_canonical_normalisation"] = ph_full.selftest_canonical()

    # ---------------------------------------------------------------- 2. per-point verification
    points = dict(SEALED)
    points.update(self_generated())
    rec["n_points"] = len(points)
    rec["points"] = {}

    HS = [2e-4, 1e-4, 5e-5]              # second-difference-of-V steps
    #: ``V_F`` alone is 1-3 orders SMALLER than ``V_D`` at every admissible point here, so its own
    #: second-difference hits the roundoff floor sooner; the ladder is coarsened so that the
    #: TRUNCATION error (the thing that must scale as h^2) is what is being measured.
    HS_F = [1e-3, 5e-4, 2.5e-4]
    HG = [2e-5, 1e-5, 5e-6]              # gradient-difference steps
    rng = np.random.default_rng(11)
    N_REAL = HH.N_REAL

    cost = {"blocks_VF_s": [], "blocks_total_s": [], "real_hessian_s": [],
            "canonical_eig_s": [], "full_call_s": []}

    for name, cfg in points.items():
        S, T, Phi = cfg["S"], np.asarray(cfg["T"]), np.asarray(cfg["Phi"])
        z0 = np.concatenate(([S], T, Phi)).astype(complex)
        entry = {"S": [S.real, S.imag],
                 "T": [[float(t.real), float(t.imag)] for t in T],
                 "max_abs_Phi_sq": float(np.max(np.abs(Phi) ** 2))}

        # ---- domain gates as a compile gate --------------------------------------------
        # SCOPE, and see the [H1] flag in the report: ``run_domain_gates`` returns the twelve
        # PHYSICS gates ``D1..D12`` AND the ``C-9b`` row-order probe.  The probe injects the
        # TEST-ONLY ``C_PROBE`` thresholds at ``k_a = 1`` -- ``vd.py`` states in terms that it is
        # "NOT a value of U4 and NEVER physics" -- and its ``pass`` flag includes the probe's OWN
        # ``D3``.  A physics configuration is admissible iff the twelve ``D*`` gates pass; the
        # probe's ``D3`` is a diagnostic about the probe, not about the configuration.  Both are
        # recorded separately here and NOTHING FROZEN IS EDITED.
        rep = G.run_domain_gates(model, kg, Wobj, pot_full, S, T, Phi, vd)
        failed_all = [k for k, v in rep.items() if isinstance(v, dict) and not v.get("pass", True)]
        failed_D = [k for k in failed_all if k.startswith("D")]
        entry["domain_gates_D1_D12_pass"] = (len(failed_D) == 0)
        entry["domain_gates_failed"] = failed_D
        entry["C9b_probe_pass"] = "C9_c_a_row_order_probe" not in failed_all
        entry["domain_gates_pass"] = entry["domain_gates_D1_D12_pass"]
        if not entry["domain_gates_D1_D12_pass"]:
            entry["SKIPPED"] = f"physics domain gates failed: {failed_D}"
            rec["points"][name] = entry
            continue

        # ---- analytic blocks
        t0 = time.time(); PF, QF, auxF = ph_F.blocks(S, T, Phi); cost["blocks_VF_s"].append(time.time() - t0)
        t0 = time.time(); PT, QT, auxT = ph_full.blocks(S, T, Phi); cost["blocks_total_s"].append(time.time() - t0)
        t0 = time.time(); Htot = HH.PotentialHessian.real_hessian(PT, QT); cost["real_hessian_s"].append(time.time() - t0)
        HF = HH.PotentialHessian.real_hessian(PF, QF)
        HD = Htot - HF

        entry["symmetry_of_P_total"] = float(np.max(np.abs(PT - PT.T)))
        entry["hermiticity_of_Q_total"] = float(np.max(np.abs(QT - QT.conj().T)))
        entry["symmetry_of_H_total"] = float(np.max(np.abs(Htot - Htot.T)))
        entry["max_abs_H_total"] = float(np.max(np.abs(Htot)))
        entry["max_abs_H_VF"] = float(np.max(np.abs(HF)))
        entry["max_abs_H_VD"] = float(np.max(np.abs(HD)))
        #: closed-form identity at s_ADS = 0: V is EXACTLY independent of Re S (W_Y carries no S,
        #: K carries Im S, Re f_a = k_a Im S), so the Re S row and column of H must be machine zero.
        entry["max_abs_H_on_the_ReS_row_and_column"] = float(
            max(np.max(np.abs(Htot[0])), np.max(np.abs(Htot[:, 0]))))
        entry["VF_share_of_max_abs_H"] = float(entry["max_abs_H_VF"] / entry["max_abs_H_total"])
        entry["V_F"] = float(pot_F.V_F(S, T, Phi))
        entry["V_D"] = float(vd.V(S, T, Phi))

        # ---- FD probes ------------------------------------------------------------------
        pairs = [(a, a) for a in [0, 1, 2, 3, 4, 5, 130, 261, 262, 263, 264, 265, 266, 400, 523]]
        for _ in range(25):
            pairs.append((int(rng.integers(0, N_REAL)), int(rng.integers(0, N_REAL))))
        rows = [1, 2, 3, 4, 130, 261, 262, 263, 264, 265, 400, 523]

        def Vtot(z):
            return pot_full.V(z[0], z[1:4], z[4:])

        def VFonly(z):
            return pot_F.V_F(z[0], z[1:4], z[4:])

        def gtot(z):
            g = pot_full.grad(z[0], z[1:4], z[4:])
            return np.concatenate([2 * g.real, -2 * g.imag])

        def gF(z):
            g = pot_F.grad_V_F(z[0], z[1:4], z[4:])
            return np.concatenate([2 * g.real, -2 * g.imag])

        entry["fd2_total"] = [fd_second_difference(Vtot, z0, Htot, pairs, h) for h in HS]
        entry["fd2_total_order"] = convergence_order(entry["fd2_total"])
        entry["fdgrad_total"] = [fd_of_gradient(gtot, z0, Htot, rows, h) for h in HG]
        entry["fdgrad_total_order"] = convergence_order(entry["fdgrad_total"])

        if entry["max_abs_H_VF"] == 0.0:
            entry["VF_block_is_exactly_zero"] = True
            entry["fd2_VF"] = "not run: d^2 V_F vanishes IDENTICALLY here (Phi = 0); see the P1 note"
            entry["fdgrad_VF"] = entry["fd2_VF"]
        else:
            entry["VF_block_is_exactly_zero"] = False
            entry["fd2_VF"] = [fd_second_difference(VFonly, z0, HF, pairs, h) for h in HS_F]
            entry["fd2_VF_order"] = convergence_order(entry["fd2_VF"])
            entry["fdgrad_VF"] = [fd_of_gradient(gF, z0, HF, rows, h) for h in HG]
            entry["fdgrad_VF_order"] = convergence_order(entry["fdgrad_VF"])

        # ---- canonical spectrum -----------------------------------------------------------
        from scipy.linalg import eigh
        Gm = HH.PotentialHessian.real_metric(auxT["A"])
        t0 = time.time()
        ev = eigh(0.5 * (Htot + Htot.T), 0.5 * (Gm + Gm.T), eigvals_only=True)
        cost["canonical_eig_s"].append(time.time() - t0)
        raw = np.linalg.eigvalsh(0.5 * (Htot + Htot.T))
        entry["canonical_spectrum"] = {
            "n": int(ev.size), "min": float(ev.min()), "max": float(ev.max()),
            "n_negative": int(np.sum(ev < -1e-18)), "n_zero_1e-18": int(np.sum(np.abs(ev) <= 1e-18)),
            "n_positive": int(np.sum(ev > 1e-18)),
            "n_distinct_round14": int(len(np.unique(np.round(ev, 14)))),
        }
        entry["raw_spectrum"] = {"min": float(raw.min()), "max": float(raw.max()),
                                 "n_negative": int(np.sum(raw < -1e-30))}
        # kinetic metric structure at this point
        Aev = np.linalg.eigvalsh(auxT["A"])
        u, c = np.unique(np.round(Aev, 12), return_counts=True)
        entry["K_metric_clusters"] = [[float(x), int(n)] for x, n in zip(u, c)]

        rec["points"][name] = entry
        _th.clear_cache()
        print(f"  {name}: D1-D12 {entry['domain_gates_D1_D12_pass']} "
              f"C9b-probe {entry['C9b_probe_pass']}, "
              f"fd2 worst-resolved {entry['fd2_total'][-1]['worst_rel_residual_on_resolved']:.2e}, "
              f"fdgrad worst {entry['fdgrad_total'][-1]['worst_rel_to_scale']:.2e}")

    # ---------------------------------------------------------------- 3. P1 structure
    S, T, Phi = SEALED["P1"]["S"], SEALED["P1"]["T"], SEALED["P1"]["Phi"]
    A = kg.metric(S, T, Phi)
    w = np.linalg.eigvalsh(A)
    u, c = np.unique(np.round(w, 12), return_counts=True)
    PF, QF, _ = ph_F.blocks(S, T, Phi)
    PT, QT, auxT = ph_full.blocks(S, T, Phi)
    Htot = HH.PotentialHessian.real_hessian(PT, QT)
    from scipy.linalg import eigh
    Gm = HH.PotentialHessian.real_metric(auxT["A"])
    ev = eigh(0.5 * (Htot + Htot.T), 0.5 * (Gm + Gm.T), eigvals_only=True)

    y = kg.y(S, T)
    kap, Yv = vd.kappa_FI(y)
    rf = vd.Re_f(y, T)
    g2X = 1.0 / rf[0]
    pred = np.sort(np.concatenate([g2X * kap * model.q[:, 0]] * 2))
    qX = model.q[:, 0]
    nzero_q = int(np.sum(qX == 0))

    uu, cc = np.unique(np.round(ev, 14), return_counts=True)
    order = np.argsort(-cc)
    rec["P1_structure"] = {
        "K_metric_clusters": [[float(x), int(n)] for x, n in zip(u, c)],
        "K_min_eig_12sf": f"{float(w.min()):.12g}",
        "frozen_v2_record": {"clusters": [[0.062175518947, 66], [0.063165454746, 1],
                                          [0.249350193396, 195]],
                             "source": "[ref]"},
        "K_clusters_reproduce_frozen_v2": (
            [[round(float(x), 12), int(n)] for x, n in zip(u, c)]
            == [[0.062175518947, 66], [0.063165454746, 1], [0.249350193396, 195]]),
        "d2_V_F_max_abs_P": float(np.max(np.abs(PF))),
        "d2_V_F_max_abs_Q": float(np.max(np.abs(QF))),
        "d2_V_F_is_exactly_zero": bool(np.max(np.abs(PF)) == 0.0 and np.max(np.abs(QF)) == 0.0),
        "canonical_spectrum": {
            "n": int(ev.size), "min": float(ev.min()), "max": float(ev.max()),
            "n_distinct_round14": int(len(uu)),
            "n_zero": int(np.sum(np.abs(ev) <= 1e-18)),
            "n_negative": int(np.sum(ev < -1e-18)),
            "top_multiplicities": [[float(uu[o]), int(cc[o])] for o in order[:14]],
        },
        "closed_form_matter_prediction": {
            "formula": "m^2_I = g_X^2 kappa_FI q_I^X  (twice each; Z_I cancels)",
            "g_X^2": float(g2X), "kappa_FI": float(kap), "Y": float(Yv),
            "predicted_min": float(pred.min()), "predicted_max": float(pred.max()),
            "n_fields_with_qX_zero": nzero_q,
            "expected_zero_modes": 4 + 3 + 2 * nzero_q,
            "expected_zero_modes_breakdown": (
                "4 axions (Re S, Re T_1..3: V has no Re-dependence at Phi = 0) + 3 Im T saxions "
                "(at Phi = 0, V_D depends on y_S alone, so V_yy has rank 1) + 2 per q_X = 0 field"),
        },
    }
    # exact comparison of the matter sub-spectrum against the closed form:
    # the 516 matter modes should be the 258 predicted values twice; the remaining 8 are the
    # moduli block (4 axions at 0, 3 Im T at 0, 1 Im S saxion).
    ev_sorted = np.sort(ev)
    matter_pred = np.sort(np.concatenate([g2X * kap * qX, g2X * kap * qX]))
    # strip the 8 moduli eigenvalues by matching multiset difference on rounded values
    rec["P1_structure"]["matter_submultiset_check"] = _matter_check(ev_sorted, matter_pred)

    # ---------------------------------------------------------------- 3b. flag [H1]
    h1 = {"where": "gates.run_domain_gates -> rep['C9_c_a_row_order_probe']['pass']",
          "claim": ("the TEST-ONLY C-9b probe's own D3 is folded into a gate that is applied to "
                    "PHYSICS configurations.  The probe runs at k_a = 1 with the fictional "
                    "C_PROBE[a][j] = 3a + j + 1, so Re f_probe = Im S + (C_PROBE. Lambda)/8 pi^2 "
                    "goes negative at moderate Im S, while the PRODUCTION D3 (k_X = 80,...) is "
                    "positive for every Im S > 0.  It survived because all three sealed points "
                    "sit at Im S = 1.989437, just above the false-fire threshold."),
          "thresholds_in_Im_S": {}, "production_D3_requires": "Im S > 0 only"}
    for ImT in (1.343305, 1.674530, 2.005212, 2.5, 2.6):
        Tp = np.array([1j * ImT] * 3)
        shift = (vd.C_PROBE @ vd.Lambda(Tp)) / (8.0 * np.pi ** 2)
        h1["thresholds_in_Im_S"][f"Im T = {ImT}"] = float(-shift.min())
    h1["example"] = ("self-generated point A12 (Im S = 1.2471, Im T = (1.658, 2.597, 2.512)): "
                     "D1-D12 all PASS, production min Re f_a = 1.2471 > 0, and only the probe's "
                     "own D3 fails.")
    h1["disposition"] = ("FLAGGED, not fixed: no frozen file is edited by this run.  The owning "
                         "document is [ref] A-7.2 / the C-9b wiring in gates.py.  "
                         "This report separates the twelve D* gates from the probe and gates only "
                         "on the former.")
    rec["flag_H1_C9b_probe_used_as_a_physics_gate"] = h1

    # ---------------------------------------------------------------- 4. cost + export
    rec["cost_per_call_seconds_over_the_15_points"] = {
        k: {"n": len(v), "mean": float(np.mean(v)) if v else None,
            "min": float(np.min(v)) if v else None, "max": float(np.max(v)) if v else None}
        for k, v in cost.items() if v}

    # ---- clean steady-state timing at P3, after the Theta cache is warm --------------------
    S3, T3v, Ph3 = SEALED["P3"]["S"], SEALED["P3"]["T"], SEALED["P3"]["Phi"]
    ph_full.blocks(S3, T3v, Ph3)                              # warm-up
    tim = {}

    def _time(label, fn, n=12):
        """min-of-n and median-of-n in ms.  The MIN is the quotable cost (it is the least
        contaminated by OS scheduling); the median is reported beside it."""
        fn()
        ts = []
        for _ in range(n):
            t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
        ts = np.array(ts)
        tim[label] = {"min_ms": float(1e3 * ts.min()), "median_ms": float(1e3 * np.median(ts)),
                      "n": n}

    _time("V_frozen", lambda: pot_full.V(S3, T3v, Ph3))
    _time("analytic_gradient_frozen", lambda: pot_full.grad(S3, T3v, Ph3))
    _time("KHess_build_4th_order_tensors", lambda: HH.KHess(kg, S3, T3v, Ph3))
    _time("WHess_build_d3Y", lambda: HH.WHess(Wobj, T3v, Ph3))
    _time("blocks_VF_only", lambda: ph_F.blocks(S3, T3v, Ph3))
    _time("blocks_total_P_and_Q", lambda: ph_full.blocks(S3, T3v, Ph3))
    Pb, Qb, auxb = ph_full.blocks(S3, T3v, Ph3)
    Hb = HH.PotentialHessian.real_hessian(Pb, Qb)
    Gb = HH.PotentialHessian.real_metric(auxb["A"])
    _time("real_hessian_524x524_assembly", lambda: HH.PotentialHessian.real_hessian(Pb, Qb))
    _time("canonical_generalised_eig_524", lambda: eigh(Hb, Gb, eigvals_only=True))
    _time("full_hessian_call_no_gates",
          lambda: ph_full.hessian(S3, T3v, Ph3, gates=False), n=8)
    _time("full_hessian_call_with_D1_D12",
          lambda: ph_full.hessian(S3, T3v, Ph3, gates=True, model=model), n=6)
    rec["cost_per_call_seconds_steady_state_at_P3"] = tim
    rec["runtime_seconds"] = time.time() - t_start

    export = {}
    for n in ("P1", "P2", "P3"):
        Pb, Qb, _aux = ph_full.blocks(SEALED[n]["S"], SEALED[n]["T"], SEALED[n]["Phi"])
        export[f"P_{n}"] = Pb
        export[f"Q_{n}"] = Qb
        export[f"H_{n}"] = HH.PotentialHessian.real_hessian(Pb, Qb)
    np.savez_compressed(os.path.join(OUT, "stage5_hessA_blocks.npz"), **export)
    with open(os.path.join(OUT, "stage5_hessA_values.json"), "w") as fh:
        json.dump(rec, fh, indent=1, default=float)
    print("\nwrote out/stage5_hessA_values.json  and  out/stage5_hessA_blocks.npz")
    print("runtime %.1f s" % rec["runtime_seconds"])
    return rec


def _matter_check(ev_sorted, matter_pred):
    """Are the 258 x 2 closed-form matter modes a sub-multiset of the 524 canonical eigenvalues?"""
    ev = list(np.round(ev_sorted, 12))
    ok, worst = True, 0.0
    from collections import Counter
    cnt = Counter(ev)
    for v in np.round(matter_pred, 12):
        if cnt.get(v, 0) <= 0:
            ok = False
        else:
            cnt[v] -= 1
    # residual measure: nearest-neighbour distance of each predicted value in the spectrum
    for v in matter_pred:
        worst = max(worst, float(np.min(np.abs(ev_sorted - v))))
    return {"is_submultiset_at_1e-12": bool(ok), "worst_nearest_neighbour_distance": worst,
            "n_predicted": int(matter_pred.size)}


if __name__ == "__main__":
    main()
