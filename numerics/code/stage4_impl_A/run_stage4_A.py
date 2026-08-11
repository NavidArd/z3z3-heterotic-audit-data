"""Stage-4 Implementation A -- driver.

REFRESHED 2026-08-03 to ``[ref]`` addendum **A-7 -- contract v2, W4**
(``data/sp3_vf_terms.json`` sha256(16) ``7ca5382fabde107d``).

Builds the evaluator of ``V = V_F + V_D`` over the 262 regime-O coordinates from the frozen
Stage-0..3 documents alone, then runs:

  * the loader self-test against the frozen invariants, now including the ``W4`` ``Sum_a n``
    census and the third-partition ``Z_I`` collapse;
  * the **ten** required cross-checks (``[ref]`` Sec.9.6 as amended: ``C-1`` pinned to
    ``C-1a`` by ``[A1]``, ``C-3`` restated at period 3 by [ref], ``C-9`` and ``C-10`` new);
  * the twelve domain gates at every quoted configuration, plus the ``C-9b`` ordering probe;
  * the three **re-sealed** test points of TEST FIXTURE F-A, read from the contract itself rather
    than transcribed, so a re-point cannot silently change what is being compared against;
  * an analytic-gradient verification against central differences.

Writes ``[ref]`` and
``numerics/code/stage4_impl_A/out/stage4_implA_v2_values.json`` (+ the C-8 metric export).

FROZEN 2026-08-03 -- [ref](``[ref]``).  REFRESHED 2026-08-03 to
``[ref]`` addendum **A-7 -- contract v2 (W4)**, per A-7.8 item 1, as a
dated addendum with superseded wording quoted in place (``[ref]`` Sec.8.6).
Record: ``[ref]``.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

import crosschecks as CC
import gates as G
import theta as _th
from kahler import KahlerGeometry
from loaders import IDX_PHI0, N_COORDS, N_FIELDS, ModelData, ROOT
from potential import Potential
from superpotential import ADSTerm, Superpotential, TermTable
from vd import VD

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)


# ------------------------------------------------------------------ TEST FIXTURE F-A

def fixture_phi(scale):
    """SP-3 Sec.10.1: for F_i, i = 1..258, j = i-1:  Phi = r e^{i theta},
    r = scale (1 + (j mod 7)/10),  theta = 2 pi (j mod 11)/11."""
    j = np.arange(N_FIELDS)
    r = scale * (1.0 + (j % 7) / 10.0)
    th = 2.0 * np.pi * (j % 11) / 11.0
    return r * np.exp(1j * th)


TEST_POINTS = {
    "P1": dict(S=0.0 + 1.989437j,
               T=np.array([2.005212j, 2.005212j, 2.005212j]),
               scale=0.0),
    "P2": dict(S=0.0 + 1.989437j,
               T=np.array([2.005212j, 2.005212j, 2.005212j]),
               scale=0.01),
    "P3": dict(S=0.05 + 1.989437j,
               T=np.array([0.1 + 2.005212j, 0.2 + 1.674530j, 0.3 + 1.343305j]),
               scale=0.005),
}

#: mapping from the contract's reference key names to this driver's row names.
#: ``V_F at constant W = 1`` is relabelled ``..._C1c_based`` by [ref] **MF-3** -- the row uses the
#: full-262 (``C-1c``) contraction and the frozen contract did not say so.  Third instance of the
#: same under-labelling pattern (after ``[A1]`` on ``C-1`` and ``C-3``'s wording).
REF_KEY_MAP = {
    "K": "K", "exp_K": "eK", "abs_W": "absW", "Kinv_DW_DWbar": "G", "V_F": "V_F",
    "min_eig_K_IJbar": "min_eig", "max_abs_Phi_sq": "max_phi2",
    "noscale_C1a_4x4_SandT_subblock": "C-1a",
    "noscale_C1T_3x3_T_subblock": "C-1T",
    "noscale_C1c_full_262_contraction": "C-1c",
    "V_F_at_constant_W_equals_1_C1c_based": "V_F_at_W_eq_1",
}


def load_reference(sp3):
    """Re-sealed contract-v2 reference values, READ FROM THE CONTRACT, not transcribed.

    SUPERSEDED, QUOTED IN PLACE (``[ref]`` Sec.8.6): this driver previously carried a hand-
    transcribed ``REFERENCE`` dict of the contract-v1 numbers.  A transcription is a second place
    for the contract to live, and A-7.8 requires the twins to be re-pointed deliberately, not
    silently -- so the numbers are now read from ``sp3_vf_terms.json`` (whose sha is asserted in
    ``loaders.load_sp3``) and the v1 values are carried alongside for the diff.
    """
    ref, ref_v1, moved = {}, {}, {}
    for blk in sp3["assembly_contract"]["test_points"]:
        name = blk["name"].split("_")[0]
        r = {}
        for k, v in blk["reference"].items():
            if k in REF_KEY_MAP:
                r[REF_KEY_MAP[k]] = v
        w = blk["reference"]["W"].replace(" ", "").replace("i", "j")
        r["W"] = complex(w)
        ref[name] = r
        if "reference_v1_SUPERSEDED" in blk:
            ref_v1[name] = blk["reference_v1_SUPERSEDED"]
            moved[name] = blk["relative_change_v1_to_v2"]
        else:
            ref_v1[name] = None
            moved[name] = {"note": blk.get("why_nothing_moves_here", "")}
    return ref, ref_v1, moved

THETA_REFERENCE = [
    ("2.005212 i", 2.005212j, 1.00002024993231, 0.04500010173727),
    ("1.674530 i", 1.674530j, 1.00016172344317, 0.0899511811807958),
    ("1.343305 i", 1.343305j, 1.00129599735342, 0.180038771360994),
    ("0.3 + 1.343305 i", 0.3 + 1.343305j,
     complex(0.999599514860738, 0.00123256663502579),
     complex(0.145591497912565, 0.105824108800343)),
]

W_ADS_REFERENCE = [
    (1.989437j, complex(6.041921252134077e-72, 0.0), 6.041921252134077e-72),
    (0.05 + 1.989437j, complex(-4.182280122791052e-72, -4.360429496218952e-72),
     6.041921252134077e-72),
]

TOL = 1e-10


def reldev(a, b):
    a = complex(a); b = complex(b)
    d = abs(a - b)
    s = max(abs(a), abs(b))
    return d if s == 0.0 else d / s


# ------------------------------------------------------------------ main

def main():
    t0 = time.time()
    log = {}
    model = ModelData(adopted_rule="W4")           # C-10: EXPLICIT switch, asserted at load time
    log["contract"] = {
        "file": "operators/sp3_vf_terms.json",
        "sha256_16": model.sp3["_sha256_16"],
        "tag": "contract v2 -- W4 (SP-3 addendum A-7)",
        "adopted_weight_rule": model.adopted_rule,
        "marker": model.weight_marker,
    }
    log["loader_selftest"] = model.selftest()

    table = TermTable(model.sp3)
    log["term_table_selftest"] = table.selftest(model.sp3)

    REFERENCE, REFERENCE_V1, MOVED = load_reference(model.sp3)
    log["reference_provenance"] = {
        "source": "read from data/sp3_vf_terms.json::assembly_contract.test_points (contract v2)",
        "v1_carried_for_the_diff": True,
        "relative_change_v1_to_v2": MOVED,
    }

    # delta_GS^a = 0 and c_a^{(j)} = 0 are FIXTURE values (U4 parameters), never physics.
    kg = KahlerGeometry(model.n, delta_GS=(0.0, 0.0, 0.0))
    Wobj = Superpotential(table, s_ADS=0, ads=ADSTerm(k4=1.0, c4=(0, 0, 0), M_s=1.0, mfrak=1e-3))
    vdobj = VD(model, delta_GS=(0.0, 0.0, 0.0), u12="M_P")
    pot = Potential(kg, Wobj, vdobj)
    log["s_ADS"] = {"value": Wobj.s_ADS, "reason": Wobj.s_ADS_reason}

    pts = {k: (v["S"], v["T"], fixture_phi(v["scale"])) for k, v in TEST_POINTS.items()}

    # ---------------- test points ----------------
    tp = {}
    for name, (S, T, Phi) in pts.items():
        c = pot.pieces(S, T, Phi)
        A = c["A"]
        row = {
            "K": c["K"], "eK": c["eK"], "W": c["W"], "absW": abs(c["W"]),
            "G": c["G"], "V_F": c["V_F"],
            # MF-4: D7 is gated on min eig > 0 and the value is REPORTED to 12 significant
            # figures, never compared bit-exactly -- at the isotropic point the minimum has a
            # 246-fold cluster (v1 measurement; re-measured below under W4) and LAPACK's last
            # digits on such a cluster are path-dependent.
            "min_eig": float(np.linalg.eigvalsh(A).min()),
            "max_phi2": float(np.max(np.abs(Phi) ** 2)),
            "V_D": vdobj.V(S, T, Phi),
            "V_total": c["V_F"] + vdobj.V(S, T, Phi),
        }
        row["min_eig_12sf"] = f"{row['min_eig']:.12g}"
        # MF-4: re-measure the eigenvalue degeneracy structure under W4 -- the v1 diagnosis
        # (3 distinct values, minimum of multiplicity 246) was a contract-v1 measurement and the
        # bimodal Z_I collapse acquires a THIRD partition under W4.
        ev = np.linalg.eigvalsh(A)
        clusters, tol_c = [], 1e-9
        for e in ev:
            if clusters and abs(e - clusters[-1][0]) < tol_c * max(1.0, abs(e)):
                clusters[-1][1] += 1
            else:
                clusters.append([float(e), 1])
        row["D7_n_distinct_eigenvalues"] = len(clusters)
        row["D7_min_eig_multiplicity"] = clusters[0][1]
        row["D7_cluster_sizes"] = [c_[1] for c_ in clusters[:6]]
        # V_F at constant W = 1 -- MF-3: this row is the FULL-262 (C-1c) contraction.
        Kg = c["Kg"]
        p = np.linalg.solve(A, Kg)
        row["V_F_at_W_eq_1"] = float(c["eK"] * (float(np.real(np.vdot(Kg, p))) - 3.0))
        row["V_F_at_W_eq_1_label"] = "C1c-based (full-262 contraction) -- [ref] MF-3"
        row.update(CC.C1(kg, S, T, Phi))
        row["reading_b"] = row.pop("reading_b_NOT_the_contract")
        tp[name] = row
    log["test_points"] = tp

    # deviations against the RE-SEALED contract-v2 references, and against the superseded v1 set
    dev, dev_v1 = {}, {}
    for name, row in tp.items():
        ref = REFERENCE[name]
        dev[name] = {k: reldev(row[k], ref[k]) for k in ref if k in row}
        if REFERENCE_V1[name]:
            dev_v1[name] = {REF_KEY_MAP.get(k, k): reldev(row[REF_KEY_MAP[k]], v)
                            for k, v in REFERENCE_V1[name].items()
                            if k in REF_KEY_MAP and REF_KEY_MAP[k] in row}
    log["test_point_deviations"] = dev
    log["deviation_against_SUPERSEDED_v1"] = dev_v1

    # ---------------- theta + W_ADS reference tables ----------------
    th = []
    for label, T, r0, rc in THETA_REFERENCE:
        v0, vc = _th.theta0(T), _th.thetac(T)
        th.append({"T": label, "Theta_0": v0, "Theta_0_ref": r0, "dev_0": reldev(v0, r0),
                   "Theta_c": vc, "Theta_c_ref": rc, "dev_c": reldev(vc, rc)})
    log["theta_reference"] = th

    ads = ADSTerm(k4=1.0, c4=(0, 0, 0), M_s=1.0, mfrak=1e-3)
    wads = []
    for S, ref, refabs in W_ADS_REFERENCE:
        v = ads.W(S, np.array([2.005212j] * 3))
        wads.append({"S": str(S), "W_ADS": v, "ref": ref, "dev": reldev(v, ref),
                     "abs": abs(v), "abs_ref": refabs, "dev_abs": reldev(abs(v), refabs)})
    log["W_ADS_fixture_arithmetic"] = {"lambda_S": ads.lambda_S, "rows": wads}

    # ---------------- cross-checks ----------------
    S3, T3, P3 = pts["P3"]
    S2, T2, P2 = pts["P2"]
    checks = {}
    checks["C-1"] = {
        "rule": "PINNED to C-1a (4x4 {S,T} sub-block) by [ref] blocking amendment [A1]",
        "per_point": {n: {k: tp[n][k] for k in ("C-1a", "C-1T", "C-1c", "reading_b")}
                      for n in tp},
        "max_dev_C-1a": max(dev[n]["C-1a"] for n in dev),
        "max_dev_C-1T": max(dev[n]["C-1T"] for n in dev),
        "max_dev_C-1c_DIAGNOSTIC": max(dev[n]["C-1c"] for n in dev),
        "reading_b_note": ("NOT the contract, and contract v2 deliberately does NOT republish it "
                           "(it was named in v1 only to be excluded).  The values are computed "
                           "here and reported, never gated."),
    }
    checks["C-1"]["pass"] = (checks["C-1"]["max_dev_C-1a"] < TOL
                             and checks["C-1"]["max_dev_C-1T"] < TOL)
    checks["C-2"] = CC.C2(Wobj, S3, T3, P3)
    checks["C-3"] = CC.C3(Wobj, S3, T3, P3)
    checks["C-3_at_P2"] = CC.C3(Wobj, S2, T2, P2)
    checks["C-3_structure"] = CC.C3_structural_explanation(Wobj, S3, T3, P3)
    checks["C-4_C-5"] = CC.C45(kg, Wobj, S3, T3, P3)
    checks["C-5_two_grade"] = CC.C5_two_grade(kg, Wobj, S3, T3, P3)
    checks["C-6"] = CC.C6(model, Wobj, vdobj=vdobj, pts=pts)      # MF-7: NA-1 marker asserted
    checks["C-7"] = CC.C7()
    checks["C-8"] = CC.C8_export(kg, pts, os.path.join(OUT, "K_metrics_implA_v2.npz"))
    checks["C-9"] = CC.C9(model, vdobj, pts)
    checks["C-10"] = CC.C10(model)
    log["cross_checks"] = checks

    # ---------------- domain gates at every quoted configuration ----------------
    gts = {}
    for name, (S, T, Phi) in pts.items():
        gts[name] = G.run_domain_gates(model, kg, Wobj, pot, S, T, Phi, vdobj=vdobj)
    log["domain_gates"] = gts

    # ---------------- gradient verification ----------------
    gr = {}
    for name in ("P2", "P3"):
        S, T, Phi = pts[name]
        ga = pot.grad(S, T, Phi)
        rows = {"gradient_norm": float(np.linalg.norm(ga))}
        # full 262-coordinate sweep, two step sizes -- the ratio exhibits the O(h^2) scaling of a
        # central difference against a CORRECT analytic gradient
        errs = {}
        for h in (1e-5, 1e-6):
            gf = pot.grad_fd(S, T, Phi, h=h)
            e = np.array([abs(ga[k] - gf[k]) / max(abs(gf[k]), 1e-30)
                          for k in range(N_COORDS)])
            errs[h] = e
            rows[f"max_rel_all262_h={h:g}"] = float(e.max())
            rows[f"median_rel_all262_h={h:g}"] = float(np.median(e))
            # scaled by the gradient's own scale: the max-relative outliers are components
            # four orders below the largest, where a relative measure is meaningless
            rows[f"max_absdiff_over_max|g|_h={h:g}"] = float(
                np.max(np.abs(ga - gf)) / np.max(np.abs(ga)))
        rows["O(h^2)_ratio_median"] = float(
            np.median(errs[1e-5]) / max(np.median(errs[1e-6]), 1e-300))
        # Richardson extrapolation on the 15 worst coordinates removes the truncation error
        worst = list(np.argsort(-errs[1e-6])[:15])
        rich = []
        for k in worst:
            d1 = pot.grad_fd(S, T, Phi, h=1e-5, which=[k])[k]
            d2 = pot.grad_fd(S, T, Phi, h=2e-5, which=[k])[k]
            r = (4.0 * d1 - d2) / 3.0
            rich.append(abs(ga[k] - r) / max(abs(r), 1e-30))
        rows["max_rel_after_Richardson"] = float(max(rich))
        # V_F alone
        ga_f = pot.grad_V_F(S, T, Phi)
        gf_f = pot.grad_fd(S, T, Phi, h=1e-6, which=range(N_COORDS), use_VD=False)
        rows["V_F_only_max_rel_h=1e-6"] = float(max(
            abs(ga_f[k] - gf_f[k]) / max(abs(gf_f[k]), 1e-30) for k in range(N_COORDS)))
        gr[name] = rows
    log["gradient_verification"] = gr

    log["runtime_seconds"] = time.time() - t0
    with open(os.path.join(OUT, "stage4_implA_v2_values.json"), "w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=1, default=_enc)
    return log, tp, dev, checks, gts, gr


def _enc(o):
    if isinstance(o, complex):
        return {"re": o.real, "im": o.imag}
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


if __name__ == "__main__":
    log, tp, dev, checks, gts, gr = main()
    print(f"runtime {log['runtime_seconds']:.1f}s")
    for n in tp:
        print(n, "V_F=%.15g" % tp[n]["V_F"], "dev=%.3e" % dev[n]["V_F"])
    for k, v in checks.items():
        if isinstance(v, dict) and "pass" in v:
            print(f"{k:16s} pass={v['pass']}")
    for n, rep in gts.items():
        print(n, "gates ok =", rep.ok())
    print("gradient", gr)
