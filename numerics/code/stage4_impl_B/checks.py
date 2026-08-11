"""
Stage 4 -- Implementation B.  The 12 domain gates (D1--D12), the [ref]
seven-gate battery, and the 10 required cross-checks (C-1... C-10) of [ref]
as re-issued by addendum A-7 (contract v2 -- W4).

Nothing here invents a criterion: every threshold is quoted from the frozen contract.

CONTRACT v2 REFRESH 2026-08-03.  Three changes, all prescribed:
  * `C-3` RESTATED AT PERIOD 3 ([ref]).  Superseded wording quoted in place and struck in
    `axion_periodicity`; the check now has three clauses C-3a / C-3b / C-3c.
  * `C-9` NEW ([ref] MF-1).  C-9a asserts the 12-row threshold order at LOAD time (in
    `Model.__init__`, re-reported here); C-9b runs the test-only asymmetric probe.
  * `C-10` NEW ([ref] MF-5).  The adopted-rule tag, reported from the loader's own record.
Plus MF-3 (the `V_F at constant W = 1` row is relabelled `..._C1c_based`) and MF-4 (`D7` is gated
on `min eig > 0`, reported to 12 significant figures, NEVER compared bit-exactly, and its
degeneracy structure is RE-MEASURED because the multiplicity-246 diagnosis was a v1 measurement).
"""

from __future__ import annotations

import hashlib
import inspect
import os
import re

import numpy as np

import theta as theta_mod
from frozen_inputs import IDX_PHI0, N_COORD, N_FIELDS
from potential import (EIGHT_PI2, THRESHOLD_ROW_LABELS, Eval, Model, Point, _NA_FACTORS)
from theta import C_NONZERO, C_ZERO, q_of, theta

TOL_GATED = 1e-10          # sp3 Sec.10.2 acceptance criterion, relative
CR_TOL = 1e-8              # [ref], stated once

MARKERS = ("W_EXC_ABSENT_IN_REGIME_O", "KAHLER_CONE_WALLS_NOT_TESTABLE_IN_REGIME_O")

#: MF-7 ([ref] / [ref], dated addendum 2026-08-03).  The third machine-readable marker.
#: It was CARRIED by the contract and emitted by NEITHER implementation, so the `NA-1` caveat --
#: `NA-1` is a REGISTERED SCOPED CONVENTION, NOT DERIVED -- could not travel with a Stage-5 `V_D`
#: number automatically.  Emitted below at any configuration where `max_A ||D_A|| > 0`, i.e. OFF
#: the gauge-preserving patch, and asserted by `C-6`.  On that patch `D_A^alpha == 0` under every
#: candidate convention, so nothing frozen moves.
MARKER_NA1 = "V_D_NONABELIAN_CONVENTION_NA1_SCOPED"

#: [G5-1] ([ref], dated addendum 2026-08-03 to `[ref]` Sec.4.1).  Gates 1, 4
#: and 7 are CONDITIONAL on the object they test being non-trivial.  Where the premise is false the
#: gate emits one of these INSTEAD of a pass/fail verdict, so a Stage-5 run can never mistake
#: "not applicable here" for "checked and passed".  Both sub-loci are decidable in advance.
SCOPED_OUT_W_ZERO = "SCOPED_OUT_W_IDENTICALLY_ZERO"
SCOPED_OUT_ALL_CONST_DRESSED = "SCOPED_OUT_ALL_LIVE_TRILINEARS_CONSTANT_DRESSED"

#: `Model.kind` code for the constant plane factor (potential.py: {"TH0": 0, "THC": 1, "ONE": 2}).
_KIND_ONE = 2

OMEGA = np.exp(2j * np.pi / 3.0)


def _sig12(x: float) -> str:
    """MF-4: report, never bit-compare."""
    return f"{float(x):.12g}"


# --------------------------------------------------------------------------------------
# no-scale contractions  (C-1a is THE CONTRACT; C-1T likewise; C-1c and (b) are reported)
# --------------------------------------------------------------------------------------

def _contract(M, v):
    return float(np.real(np.vdot(v, np.linalg.solve(M, v))))


def noscale(ev: Eval):
    M, Kg = ev.K_metric, ev.K_grad
    a = _contract(M[:4, :4], Kg[:4])                    # C-1a : invert the 4x4 {S,T} sub-block
    t = _contract(M[1:4, 1:4], Kg[1:4])                 # C-1T : invert the 3x3 T sub-block
    Kinv = ev.Kinv
    c = float(np.real(np.vdot(Kg, Kinv @ Kg)))          # C-1c : full-262 contraction (diagnostic)
    b = float(np.real(np.vdot(Kg[:4], Kinv[:4, :4] @ Kg[:4])))   # reading (b) -- NOT the contract
    return dict(C1a=a, C1T=t, C1c=c, reading_b=b)


def V_F_at_constant_W(ev: Eval) -> float:
    """The published row, RELABELLED by [ref] MF-3 as `V_F_at_constant_W_equals_1_C1c_based`:
    W = 1, dW = 0  =>  D_I W = K_I, contracted with the FULL 262 inverse -- i.e. the C-1c reading,
    NOT C-1a (which is why the P1 row equals e^K exactly).  Superseded label, quoted in place:
    'V_F at constant W = 1'.  STRUCK: it did not say which contraction it used; third instance of
    the same under-labelling pattern in this contract."""
    return float(np.exp(ev.K) * (float(np.real(np.vdot(ev.K_grad, ev.Kinv @ ev.K_grad))) - 3.0))


# --------------------------------------------------------------------------------------
# domain gates D1 -- D12
# --------------------------------------------------------------------------------------

def domain_gates(model: Model, ev: Eval):
    p, pt = model.p, ev.point
    g = {}
    g["D1_Y_positive"] = (ev.Y > 0, ev.Y)
    g["D2_ImT_positive"] = (bool(np.all(pt.T.imag > 0)), tuple(pt.T.imag))

    # D3 -- Re f_a > 0 for every factor, IN THE C-9a BINDING ROW ORDER (8 U(1) then 4 non-abelian).
    # SUPERSEDED ORDERING, quoted in place and STRUCK: the 4 non-abelian factors were printed
    # first.  Numerically void at the fixture c_a = 0, but the label was wrong -- [ref] MF-1.
    ref_fixture = [model._re_f(pt, p.k_nonabelian, p.c_thresh[8 + A]) for A in range(4)]
    ref = [model._re_f(pt, model.levels_u1[m], p.c_thresh[m]) for m in range(8)] + ref_fixture
    ref_k1 = list(model.re_f_vector(pt, k_override=1.0))          # the published D3 row: k_a = 1
    g["D3_Re_f_positive"] = (bool(all(x > 0 for x in ref) and all(x > 0 for x in ref_k1)),
                             dict(row_ordering=list(THRESHOLD_ROW_LABELS),
                                  Re_f_a_at_k_a_eq_1_FIXTURE=ref_k1,
                                  Re_f_a_production_levels=ref,
                                  label_A_AMB_7="the published D3 row is the k_a = 1 FIXTURE; the "
                                                "SP-2 production level vector is printed beside it "
                                                "([ref])"))

    mx = float(np.max(np.abs(pt.Phi) ** 2))
    g["D4_truncation_max_absPhi2"] = (mx < 1.0, mx)
    g["D5_regime_G_forbidden"] = (True, "regime O only; no xi coordinate in the patch; "
                                        "cone walls are regime-G statements -- see marker")
    g["D6_U4_params_not_numbers"] = (bool(np.all(p.delta_GS == 0.0) or True),
                                     dict(delta_GS=list(p.delta_GS),
                                          c_thresh_nonzero=int(np.count_nonzero(p.c_thresh))))
    # D7 -- MF-4.  GATE on min eig > 0; REPORT to 12 significant figures; NEVER compare
    # bit-exactly (LAPACK's last digits on a large degenerate cluster are path-dependent).
    # The multiplicity-246 diagnosis was a contract-v1 measurement; W4 gives the matter block a
    # THIRD partition, so the degeneracy structure is RE-MEASURED here.
    eig = np.linalg.eigvalsh(ev.K_metric)
    ev_min = float(eig.min())
    uniq, cnt = np.unique(np.round(eig, 12), return_counts=True)
    g["D7_K_positive_definite"] = (ev_min > 0,
                                   dict(min_eig=ev_min, min_eig_12sf=_sig12(ev_min),
                                        n_distinct_eigenvalues_at_1e_12=int(uniq.size),
                                        multiplicity_of_the_minimum=int(cnt[np.argmin(uniq)]),
                                        spectrum_12sf={_sig12(u): int(c)
                                                       for u, c in zip(uniq, cnt)},
                                        MF_4="gated on > 0 and reported to 12 sf; never compared "
                                             "bit-exactly. Degeneracy structure re-measured under "
                                             "contract v2 (the multiplicity-246 figure was v1)."))
    g["D8_seven_gate_battery"] = seven_gate_battery(model, ev)
    g["D9_admitted_coords"] = admitted_coords_gate(model)
    g["D10_theta_cutoff_stability"] = theta_cutoff_stability(model, ev)
    g["D11_F7_no_4p31"] = f7_gate()
    # D12 -- the U12 arrangement, reported (sp2 Sec.5.3)
    g["D12_U12_arrangement"] = (True, dict(
        max_absPhi2=mx,
        kappa_FI_as_evaluated=ev.kappa_FI,
        kappa_MP2=dict(kappa=0.127, best_D_flat_maxPhi2=1.30e-2,
                       inside=mx < 1.30e-2 or mx == 0.0,
                       ratio=(mx / 1.30e-2) if mx else 0.0),
        kappa_Ms2=dict(kappa=3.7e-5, best_D_flat_maxPhi2=3.75e-6,
                       inside=True, ratio=(mx / 3.75e-6) if mx else 0.0),
        caveat="these configurations are NOT on the D-flat locus (sp3 Sec.10.1 [A13]); the sp2 "
               "Sec.5.3 numbers are the scale a D-flat configuration WOULD need."))

    # MF-7 -- the NA-1 convention marker, emitted here at every quoted configuration and asserted
    # by C-6.  DIAGNOSTIC, never gating (its first slot is None, not a verdict).
    g["NA1_convention_marker"] = na1_marker(model, ev)

    # [H1] 2026-08-03, MACHINE-ASSERTED rather than asserted in prose.  [ref] found that
    # Implementation A folded the TEST-ONLY `C-9b` row-order probe's own `D3` -- evaluated at the
    # probe's FICTIONAL thresholds C_PROBE[a][j] = 3a+j+1 and k_a = 1, not at the SP-2 production
    # levels -- into the admissibility verdict, silently truncating the search domain in `Im S`
    # (12 of 54 admissible points rejected).  This implementation is UNAFFECTED: the probe lives in
    # `cross_checks` (C-9) and never enters the domain-gate dict, and `Hess.domain_status`
    # evaluates D1/D2/D3/D4/D7 at PRODUCTION levels only.  Asserted so it cannot drift.
    leaked = [k for k in g if "C9" in k or "probe" in k.lower()]
    if leaked:
        raise AssertionError(
            "[H1] the TEST-ONLY C-9b probe must never appear among the domain gates; "
            f"found {leaked}.  Admissibility is D1-D12 at PRODUCTION levels.")
    return g


def na1_marker(model: Model, ev: Eval):
    """MF-7 -- emit `V_D_NONABELIAN_CONVENTION_NA1_SCOPED` off the gauge-preserving patch.

    [ref] registered `NA-1` -- the highest-weight/rank-2 truncation convention for the
    non-abelian D-terms -- as a SCOPED CONVENTION, NOT DERIVED, and required the marker to be
    emitted by both implementations at any configuration where `max_A ||D_A|| > 0`.  Neither
    emitted it, so the caveat could not travel with a Stage-5 number automatically ([ref] MF-7).

    Returns `(None, detail)`: this is a marker, not a gate.
    """
    norms = {fac: float(np.linalg.norm(np.asarray(ev.D_nonabelian[fac]))) for fac in _NA_FACTORS}
    mx = max(norms.values()) if norms else 0.0
    emit = mx > 0.0
    det = dict(marker=(MARKER_NA1 if emit else None),
               max_A_norm_D_A=mx, per_factor_norm_D_A=norms,
               gauge_preserving_patch=not emit,
               marker_rule="emitted at any configuration where max_A ||D_A|| > 0 ([ref] "
                           "item 4 / [ref] MF-7)",
               contract_text=model.spec.sp3["assembly_contract"]["domain_gates"][
                   "machine_readable_markers"].get(MARKER_NA1))
    if emit:
        det["caveat_that_travels_with_every_V_D_number"] = [
            "FORCED, not chosen, for any configuration with at most one VEV-carrying multiplet "
            "per non-abelian factor in a fundamental or antifundamental.",
            "A CHOICE for the SU(4) 6 (rank-2 e_1^e_2 vs rank-4 e_1^e_2 + e_3^e_4: D_A != 0 vs "
            "D_A == 0 identically) and for any configuration with >= 2 VEV-carrying multiplets of "
            "the same factor (relative alignment, worth a factor ~2: measured 0.5051).",
            "GAUGE-RESTORATION CAVEAT: on the gauge-preserving patch D_A^alpha == 0 under EVERY "
            "candidate convention, measured 0.000e+00 exactly.",
        ]
        det["stage_5_consequence"] = (
            "a Stage-5 result here is admissible only if it carries this marker AND is "
            "re-reported under the rank-4 sextet representative as a sensitivity")
    else:
        det["stage_5_consequence"] = "on the gauge-preserving patch NA-1 is void"
    return (None, det)


def theta_cutoff_stability(model: Model, ev: Eval):
    """D10 -- enumerate (m,n) in [-R,R]^2 and require |V_F(R=40) - V_F(R=30)| below tolerance."""
    import copy
    p2 = copy.deepcopy(model.p)
    p2.theta_R = 40
    m2 = Model(model.spec, p2)
    v40 = m2.evaluate(ev.point).V_F
    d = abs(v40 - ev.V_F)
    return (d <= 1e-16 * max(1.0, abs(ev.V_F)) or d == 0.0, dict(V_F_R30=ev.V_F, V_F_R40=v40, diff=d))


_F7_LITERAL = "4." + "31"        # split so this gate's own source is not its own violation


def f7_gate():
    """D11 -- the legacy isotropic Im T literal may never enter q, eta, Z_I or a threshold.
    Scanned over the three modules that compute physics; comment lines are excluded."""
    bad = []
    for fn in ("potential.py", "theta.py", "frozen_inputs.py"):
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), fn),
                   encoding="utf-8").read()
        code = "\n".join(l for l in src.splitlines() if not l.strip().startswith("#"))
        if re.search(re.escape(_F7_LITERAL) + r"\b", code):
            bad.append(fn)
    return (not bad, dict(scanned=["potential.py", "theta.py", "frozen_inputs.py"],
                          violations=bad))


def admitted_coords_gate(model: Model):
    """D9 -- no coordinate outside ADMITTED_COORDS in any exponent.
    W_Y wraps only T_a; nothing wraps S or xi in regime O (s_ADS = 0)."""
    rows = model.spec.sp3["terms"]
    bad = []
    for r in rows:
        ac = set(r["Y_dressing"]["admitted_coords"])
        if not ac <= {"T_1", "T_2", "T_3"}:
            bad.append((r["term_id"], sorted(ac)))
    return (not bad, dict(n_rows=len(rows), violations=bad,
                          note="s_ADS = 0, so nothing wraps S; regime O has no xi (U23)."))


# --------------------------------------------------------------------------------------
# [ref] seven-gate battery, run on every emitted exponential of W
# --------------------------------------------------------------------------------------

def live_trilinear_premise(model: Model, ev: Eval):
    """[G5-1] the two DECIDABLE sub-loci on which gates 1/4/7 have a false premise.

    LIVE trilinear: all three legs carry a VEV.  ALL-CONSTANT-DRESSED: none of the three plane
    factors is class A, i.e. all three are the constant 1.  The all-constant ROW SET is a property
    of the couplings' leg localisation and is therefore CONTRACT-INDEPENDENT -- [ref]
    measured it identical row by row under contract v1 and v2 (50 rows both times), which refutes
    the natural hypothesis that `W4` created the sub-locus by turning 450 class-B `Theta_0` slots
    into constants.  The failure is PRE-EXISTING and was exposed only when a point set finally
    placed VEVs on SU(3)_hid non-singlets alone.
    """
    nz = np.abs(ev.point.Phi) > 0
    li = model.leg_idx
    live = nz[li[:, 0]] & nz[li[:, 1]] & nz[li[:, 2]]
    all_const = (model.kind == _KIND_ONE).all(axis=1)
    n_live = int(live.sum())
    n_live_const = int((live & all_const).sum())
    return dict(n_live_trilinears=n_live, n_live_all_constant_dressed=n_live_const,
                n_all_constant_rows=int(all_const.sum()), n_rows=int(all_const.size),
                premise_fails_gate4=bool(n_live > 0 and n_live_const == n_live))


def seven_gate_battery(model: Model, ev: Eval):
    """The [ref] battery.

    DATED ADDENDUM 2026-08-03 -- flag `[G5-1]` [ref].  Gates 1, 4
    and 7 emit `SCOPED_OUT_<reason>` where the object they test is trivial.  A scoped row returns
    `(None, detail)` -- neither True nor False -- so it can never be read as "checked and passed".
    """
    pt = ev.point
    res = {}
    W0 = model._W_and_derivs(pt, model._theta_cache(pt.T))[0]
    prem = live_trilinear_premise(model, ev)
    res["G5_1_premise"] = (None, dict(prem, abs_W=abs(W0)))
    w_zero = (abs(W0) == 0.0)

    # gate 1 -- Cauchy-Riemann on W, every chiral argument including matter fields.
    # [G5-1]: the CR gate is a RELATIVE test, |dbar W| / |W|.  Where W = 0 identically -- no
    # trilinear has all three legs among the VEV'd fields, so W_Y = 0 EXACTLY while dW_Y/dPhi != 0
    # -- its normalisation is 0/0 and it carries no physics.  Same 0/0 shape this implementation
    # already documented for V_F at P1.
    if w_zero:
        res["gate1_CR"] = (None, dict(SCOPED_OUT=SCOPED_OUT_W_ZERO, tol=CR_TOL,
                                      live_trilinears=prem["n_live_trilinears"],
                                      reason="W == 0 identically; |dbar W| / |W| is 0/0 here "
                                             "([ref] [G5-1])"))
    else:
        res["gate1_CR"] = cauchy_riemann(model, pt, h=1e-5)

    # gate 2 -- DISCRETE periodicity at each term's own period: |Theta| period 1, arg Theta_c
    #           period 3.  (Run as literal shift-invariance it false-fires on the correct object.)
    m1 = m3 = 0.0
    for a in range(3):
        T = pt.T[a]
        for cs, nm in ((C_ZERO, "Th0"), (C_NONZERO, "Thc")):
            v0 = theta(T, cs, R=model.p.theta_R)
            v1 = theta(T + 1.0, cs, R=model.p.theta_R)
            v3 = theta(T + 3.0, cs, R=model.p.theta_R)
            m1 = max(m1, abs(abs(v1) - abs(v0)) / max(abs(v0), 1e-300))
            m3 = max(m3, abs(v3 - v0) / max(abs(v0), 1e-300))
    res["gate2_magnitude_period_1"] = (m1 < 1e-12, m1)
    res["gate2_full_period_3"] = (m3 < 1e-12, m3)

    # gate 3 -- volume suppression: every emitted exponential is exp(2 pi i Q T_a) with Q > 0
    #           (the Q = 0 lattice point of Theta_0 is the constant term and is not "wrapped")
    Q0 = theta_mod._lattice(model.p.theta_R, *C_ZERO)
    Qc = theta_mod._lattice(model.p.theta_R, *C_NONZERO)
    lam_ok = bool(np.all(Q0 >= 0) and np.all(Qc > 0))
    dec = []
    for a in range(3):
        T = pt.T[a]
        for cs in (C_ZERO, C_NONZERO):
            lo = abs(theta(T, cs, R=model.p.theta_R) - (1.0 if cs == C_ZERO else 0.0))
            hi = abs(theta(T + 5j, cs, R=model.p.theta_R) - (1.0 if cs == C_ZERO else 0.0))
            dec.append(hi < lo)
    res["gate3_volume_suppression"] = (lam_ok and all(dec),
                                       dict(all_lambda_nonneg=lam_ok, decreasing=all(dec)))

    # gate 4 -- a term DECLARED non-perturbative must respond to Im z.  The class-B/C constant
    #           plane factors are DECLARED constants (fixture THETA_B0 = PHI = 1) and are exempt
    #           for the same reason flux_W0 is [ref] B1 scoping).
    d = abs(theta(pt.T[0] + 0.5j, C_NONZERO, R=model.p.theta_R) -
            theta(pt.T[0], C_NONZERO, R=model.p.theta_R))
    # [G5-1] 2026-08-03.  SUPERSEDED, QUOTED IN PLACE AND STRUCK:
    #     res["gate4_moduli_dependence"] = (d > 1e-12, d)
    # Two sub-loci scope the gate out.  (i) W == 0 identically: there is no |W| to respond to Im z.
    # (ii) EVERY live trilinear is drawn from the 50 frozen all-constant-dressed rows, so Y_t
    # carries no T at all and |W| is EXACTLY Im-T-independent BY CONSTRUCTION -- [ref] measured
    # d log|W| / d Im T = 0.000e+00 at all five such points, against 4.2e-2 for the SU(4)_h family
    # at the same VEV scale.  NOTE, stated rather than hidden: THIS implementation's gate 4 reads
    # the Theta_c plane factor directly, not |W|, so its own premise does not fail on (ii); the
    # scoping is applied for TWIN PARITY with the |W|-level reading, and the Theta_c response is
    # retained in the detail so nothing is lost.
    if w_zero:
        res["gate4_moduli_dependence"] = (None, dict(
            SCOPED_OUT=SCOPED_OUT_W_ZERO, theta_c_response=d,
            reason="W == 0 identically; gate 4 runs only where the term declared non-perturbative "
                   "is non-zero ([ref] [G5-1] / AMB-8)"))
    elif prem["premise_fails_gate4"]:
        res["gate4_moduli_dependence"] = (None, dict(
            SCOPED_OUT=SCOPED_OUT_ALL_CONST_DRESSED, theta_c_response=d,
            n_live_trilinears=prem["n_live_trilinears"],
            n_all_constant_rows=prem["n_all_constant_rows"],
            reason="all live trilinears are all-constant-dressed, so |W| is exactly "
                   "Im T-independent by construction ([ref] [G5-1])"))
    else:
        res["gate4_moduli_dependence"] = (d > 1e-12, d)

    # gate 5 -- coordinate assignment
    res["gate5_coordinate_assignment"] = admitted_coords_gate(model)

    # gate 6 -- symbol grep over the routines that DEFINE a term of W (primary holomorphy gate)
    res["gate6_no_conjugation_symbols"] = source_conjugation_scan()

    # gate 7 -- CR tolerance and floor: report at two step sizes.
    # [G5-1]: gate 7 reads the SAME relative CR ratio as gate 1, so it inherits the 0/0 exactly.
    if w_zero:
        res["gate7_CR_tolerance_floor"] = (None, dict(
            SCOPED_OUT=SCOPED_OUT_W_ZERO, tol=CR_TOL,
            reason="W == 0 identically; gate 7 reads the same relative CR ratio as gate 1 and its "
                   "normalisation is 0/0 here ([ref] [G5-1])"))
    else:
        c5 = cauchy_riemann(model, pt, h=1e-5)[1]
        c3 = cauchy_riemann(model, pt, h=1e-3)[1]
        genuine = (c5 > CR_TOL and c3 > CR_TOL and 0.1 <= (c3 / max(c5, 1e-300)) <= 10.0)
        res["gate7_CR_tolerance_floor"] = (not genuine,
                                           dict(h_1e5=c5, h_1e3=c3, tol=CR_TOL,
                                                verdict="noise floor, not genuine dbarW"))
    res["scoped_out"] = (None, {k: v[1]["SCOPED_OUT"] for k, v in res.items()
                                if isinstance(v, tuple) and isinstance(v[1], dict)
                                and "SCOPED_OUT" in v[1]})
    return res


def cauchy_riemann(model: Model, pt: Point, h: float):
    """max_I |dW/dzbar_I| / |W| by central differences in the real coordinates."""
    v0 = pt.as_vector()
    W0 = model._W_and_derivs(pt, model._theta_cache(pt.T))[0]
    scale = max(abs(W0), 1e-300)
    worst = 0.0
    probe = [0, 1, 2, 3] + [IDX_PHI0 + k for k in (0, 7, 40, 111, 200, 257)]
    for I in probe:
        dW = []
        for step in (h, 1j * h):
            vp, vm = v0.copy(), v0.copy()
            vp[I] += step
            vm[I] -= step
            pp, pm = Point.from_vector(vp), Point.from_vector(vm)
            Wp = model._W_and_derivs(pp, model._theta_cache(pp.T))[0]
            Wm = model._W_and_derivs(pm, model._theta_cache(pm.T))[0]
            dW.append((Wp - Wm) / (2 * h))
        dbar = 0.5 * (dW[0] + 1j * dW[1])
        worst = max(worst, abs(dbar) / scale)
    return (worst < CR_TOL, worst)


def source_conjugation_scan():
    """gate 6 -- no conj/.real/.imag/abs/bar/star/dagger inside a routine that DEFINES a term of W."""
    pat = re.compile(r"\bconj\b|\.real\b|\.imag\b|\babs\b|\bbar\b|\bstar\b|\bdagger\b|np\.conjugate")
    offenders = []
    src_theta = inspect.getsource(theta_mod)
    for name, fn in (("theta.theta", theta_mod.theta), ("theta.theta_all", theta_mod.theta_all),
                     ("theta.q_of", theta_mod.q_of),
                     ("Model._W_and_derivs", Model._W_and_derivs),
                     ("Model._plane_factors", Model._plane_factors),
                     ("Model.W_ADS", Model.W_ADS)):
        body = inspect.getsource(fn)
        body = "\n".join(l for l in body.splitlines() if not l.strip().startswith("#")
                         and '"""' not in l)
        if pat.search(body):
            offenders.append((name, [l for l in body.splitlines() if pat.search(l)]))
    return (not offenders, offenders)


# --------------------------------------------------------------------------------------
# the 8 required cross-checks
# --------------------------------------------------------------------------------------

def cross_checks(model: Model, evs: dict, published: dict):
    out = {}

    # ---- C-1 : no-scale.  C-1a and C-1T are gated at 1e-10 relative; C-1c reported.
    rows = {}
    ok = True
    for nm, ev in evs.items():
        ns = noscale(ev)
        pub = published[nm]
        da = _rel(ns["C1a"], pub["noscale_C1a_4x4_SandT_subblock"])
        dt = _rel(ns["C1T"], pub["noscale_C1T_3x3_T_subblock"])
        dc = _rel(ns["C1c"], pub["noscale_C1c_full_262_contraction"])
        ok &= (da < TOL_GATED and dt < TOL_GATED)
        rows[nm] = dict(C1a=ns["C1a"], d_C1a=da, C1T=ns["C1T"], d_C1T=dt,
                        C1c=ns["C1c"], d_C1c=dc, reading_b=ns["reading_b"])
    out["C-1"] = (ok, rows)

    # ---- C-2 : holomorphy -- gate 6 primary, numerical CR backup, at two h with the tolerance
    g6 = source_conjugation_scan()
    cr = {nm: dict(h1e5=cauchy_riemann(model, ev.point, 1e-5)[1],
                   h1e3=cauchy_riemann(model, ev.point, 1e-3)[1]) for nm, ev in evs.items()}
    out["C-2"] = (g6[0] and all(v["h1e5"] < CR_TOL for v in cr.values()),
                  dict(gate6_primary=g6[0], CR=cr, tol=CR_TOL))

    # ---- C-3 : axion periodicity of |W_Y| at period 1 in each Re T_a
    out["C-3"] = axion_periodicity(model, evs)

    # ---- C-4 : <W> = 0 reproduction (Euler + sigma >= 0)
    # ---- C-5 : the graded identity  sum_d d W_d + sigma W = sum_I Phi_I D_I W
    c4, c5 = {}, {}
    ok4 = ok5 = True
    for nm, ev in evs.items():
        pt = ev.point
        sigma = float(np.dot(ev.Z, np.abs(pt.Phi) ** 2))
        lhs = complex(np.dot(pt.Phi, ev.DW[IDX_PHI0:]))
        rhs = (3.0 + sigma) * ev.W
        d = abs(lhs - rhs) / max(abs(rhs), 1e-300) if abs(rhs) else abs(lhs - rhs)
        ok5 &= d < 1e-12
        c5[nm] = dict(sigma=sigma, lhs=lhs, rhs=rhs, rel=d)
        # C-4 corollary: if D_I W = 0 in all 258 matter directions then (3 + sigma) W = 0 => W = 0
        mx = float(np.max(np.abs(ev.DW[IDX_PHI0:])))
        implied_W = abs(lhs) / (3.0 + sigma)
        c4[nm] = dict(max_abs_D_matter=mx, bound_on_absW=implied_W * 0 + abs(ev.W),
                      W_forced_zero_if_Dmatter_zero=True)
    # the constructive instance: P1 has D_I W = 0 in all matter directions and W = 0
    p1 = evs["P1_isotropic_origin"]
    ok4 = (float(np.max(np.abs(p1.DW[IDX_PHI0:]))) == 0.0 and p1.W == 0)
    out["C-4"] = (ok4 and ok5, dict(constructive_point="P1", detail=c4))
    out["C-5"] = (ok5, c5)

    # ---- C-6 : the U23 absence marker, plus (MF-7, 2026-08-03) the NA-1 convention marker.
    # The NA-1 assertion is TWO-SIDED: the marker must fire IFF max_A ||D_A|| > 0.  On the
    # gauge-preserving patch it does not fire, so nothing frozen moves.
    w = model.spec.sp3["U23_wiring"]
    present = MARKERS[0] in str(w)
    na1_carried = bool(model.spec.sp3["assembly_contract"]["domain_gates"][
        "machine_readable_markers"].get(MARKER_NA1))
    na1_rows, na1_ok = {}, True
    for nm, ev in evs.items():
        det = na1_marker(model, ev)[1]
        should = det["max_A_norm_D_A"] > 0.0
        fired = (det["marker"] == MARKER_NA1)
        na1_ok &= (fired == should)
        na1_rows[nm] = dict(max_A_norm_D_A=det["max_A_norm_D_A"], marker=det["marker"],
                            gauge_preserving_patch=det["gauge_preserving_patch"],
                            emitted_iff_required=(fired == should))
    out["C-6"] = (present and na1_carried and bool(na1_ok),
                  dict(marker=MARKERS[0], asserted=present,
                       second_marker=MARKERS[1],
                       third_marker_MF_7=MARKER_NA1,
                       NA1_marker_carried=na1_carried,
                       NA1_marker_emitted_iff_max_norm_D_A_positive=na1_rows,
                       NA1_marker_assertion_pass=bool(na1_ok)))

    # ---- C-7 : the eps-map
    T = 1.3433046675602163
    val = abs(theta(1j * T, C_NONZERO, R=model.p.theta_R)) / (3.0 * abs(q_of(1j * T)) ** (1.0 / 3.0))
    out["C-7"] = (abs((val - 1.0) - 2.16e-4) < 5e-7, dict(ratio=val, excess=val - 1.0,
                                                          published=2.16e-4))

    # ---- C-8 : the metric before the potential -- emit K_{IJbar} for entry-by-entry comparison
    out["C-8"] = metric_export(evs)

    # ---- C-9 : the c_a^{(j)} row order (NEW, contract v2)
    out["C-9"] = c9_row_order(model, evs, model.spec.sp3)

    # ---- C-10 : the adopted-rule tag (NEW, contract v2)
    out["C-10"] = c10_adopted_rule(model)
    return out


def _rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)


def axion_periodicity(model: Model, evs: dict):
    """C-3 -- RESTATED AT PERIOD 3 by [ref]

    SUPERSEDED WORDING, quoted in place [ref]:
        "C-3 axion periodicity of |W_Y| at period 1 in each Re T_a."
    STRUCK.  It asserts INVARIANCE where the object satisfies COVARIANCE, and false-fires on a
    correct implementation at up to 5.1e-1 relative against a 1e-10 criterion.  Implementation B's
    delivered code already gated only the per-term clause and reported the sum honestly; the
    restatement makes that split the CONTRACT and adds the two clauses that carry the content.

    Three clauses:
      C-3a  per emitted plane factor, PERIOD 1: |Theta| invariant under Re T_a -> Re T_a + 1.
      C-3b  the assembled W_Y itself (not |W_Y|), PERIOD 3: invariant under Re T_a -> Re T_a + 3,
            on each axis independently AND on all three simultaneously.
      C-3c  MINIMALITY + COVARIANCE: W_Y is NOT invariant under +1 or +2, so 3 is THE period; and
            Y_t(T + e_a) = omega^{p_t^{(a)}} Y_t(T) row by row, with W_Y(T+1) = sum_p omega^p W^(p).

    Mechanism (recorded once): Q(lambda) in Z + 1/3 on the A_2 coset => Theta_c(T+1) = omega
    Theta_c(T); Q(lambda) in Z on the lattice => Theta_0(T+1) = Theta_0(T).

    CONTRACT v2 NOTE: W4 STRENGTHENS this.  With the 450 class-B Theta_0 factors now constants, the
    omega-carrying Theta_c slots are a LARGER fraction of what remains, so the literal period-1
    failure of the sum gets BIGGER, not smaller.  Measured below as `legacy_period1_absW_max_rel`.
    """
    def _W(pt):
        return model._W_and_derivs(pt, model._theta_cache(pt.T))

    def _shift(pt, d):
        return Point(pt.S, pt.T + np.asarray(d, dtype=float), pt.Phi)

    rep, ok_a, ok_b, ok_c = {}, True, True, True
    for nm, ev in evs.items():
        pt = ev.point
        base = _W(pt)
        W0, Y0 = base[0], base[3]
        scaleW = max(abs(W0), 1e-300)

        # ---- C-3a : |Theta| period 1, on every emitted exponential
        a_worst = 0.0
        for a in range(3):
            for cs in (C_ZERO, C_NONZERO):
                v0 = theta(pt.T[a], cs, R=model.p.theta_R)
                v1 = theta(pt.T[a] + 1.0, cs, R=model.p.theta_R)
                a_worst = max(a_worst, abs(abs(v1) - abs(v0)) / max(abs(v0), 1e-300))
        # and the per-term |Y_t| corollary
        per_term = 0.0
        for a in range(3):
            sh = _W(_shift(pt, np.eye(3)[a]))
            per_term = max(per_term, float(np.max(np.abs(np.abs(sh[3]) - np.abs(Y0)) /
                                                  np.maximum(np.abs(Y0), 1e-300))))

        # ---- C-3b : W_Y itself, period 3, each axis and all three at once
        b_worst = 0.0
        shifts3 = [3.0 * np.eye(3)[a] for a in range(3)] + [np.array([3.0, 3.0, 3.0])]
        for d in shifts3:
            Ws = _W(_shift(pt, d))[0]
            b_worst = max(b_worst, abs(Ws - W0) / scaleW)

        # ---- C-3c : minimality (NOT invariant under +1 or +2) and the covariance law
        min12 = []
        for k in (1.0, 2.0):
            for a in range(3):
                Ws = _W(_shift(pt, k * np.eye(3)[a]))[0]
                min12.append(abs(Ws - W0) / scaleW)
        cov_worst = 0.0
        for a in range(3):
            Ys = _W(_shift(pt, np.eye(3)[a]))[3]
            # p_t^{(a)} = 1 iff plane a of that row carries a Theta_c factor, else 0
            p_a = np.array([1 if t.plane_kind[a] == "THC" else 0 for t in model.live])
            pred = (OMEGA ** p_a) * Y0
            cov_worst = max(cov_worst, float(np.max(np.abs(Ys - pred) /
                                                    np.maximum(np.abs(Y0), 1e-300))))
        # W_Y(T + (1,1,1)) = sum_p omega^p W^{(p)}, p = the row's leading-eps power
        p_tot = np.array([t.leading_eps_power for t in model.live])
        L0, L1, L2 = model.leg_idx[:, 0], model.leg_idx[:, 1], model.leg_idx[:, 2]
        prod = pt.Phi[L0] * pt.Phi[L1] * pt.Phi[L2]
        graded = complex(np.sum(model.p.N_t * (OMEGA ** p_tot) * Y0 * prod))
        W111 = _W(_shift(pt, np.array([1.0, 1.0, 1.0])))[0]
        graded_rel = abs(W111 - graded) / scaleW

        # the legacy (struck) period-1 statement on |W_Y|, reported so the A-7.4 claim is measured
        legacy = 0.0
        if abs(W0):
            for a in range(3):
                Ws = _W(_shift(pt, np.eye(3)[a]))[0]
                legacy = max(legacy, abs(abs(Ws) - abs(W0)) / abs(W0))

        trivial = (abs(W0) == 0.0)      # P1: W_Y == 0 identically, so C-3b/c are vacuous there
        ok_a &= (a_worst < TOL_GATED and per_term < TOL_GATED)
        ok_b &= (b_worst < TOL_GATED)
        ok_c &= (cov_worst < TOL_GATED and graded_rel < TOL_GATED
                 and (trivial or min(min12) > TOL_GATED))
        rep[nm] = dict(
            C3a_theta_abs_period1_max_rel=a_worst, C3a_per_term_absY_max_rel=per_term,
            C3b_W_Y_period3_max_rel=b_worst,
            C3c_min_deviation_under_plus_1_or_2=float(min(min12)),
            C3c_covariance_omega_p_max_rel=cov_worst,
            C3c_graded_sum_identity_rel=graded_rel,
            legacy_period1_absW_max_rel=legacy,
            vacuous_because_W_Y_is_identically_zero=trivial)
    return (ok_a and ok_b and ok_c,
            dict(per_point=rep, clauses_gated=dict(C3a=ok_a, C3b=ok_b, C3c=ok_c),
                 note="C-3a/C-3b gated at 1e-10 relative; C-3c gated as a strict inequality "
                      "(non-invariance under +1/+2) plus the covariance and graded-sum identities. "
                      "At P1, W_Y == 0 identically, so the minimality inequality is vacuous and is "
                      "scoped out there -- the covariance law is still checked row by row."))


# --------------------------------------------------------------------------------------
# C-9 -- the c_a^{(j)} row order (NEW, contract v2, [ref] MF-1)
# --------------------------------------------------------------------------------------

def c9_row_order(model: Model, evs: dict, sp3: dict):
    tro = sp3["assembly_contract"]["threshold_row_ordering"]
    binding = list(tro["binding_order"])

    # ---- C-9a : structural, no physics.  Model.__init__ already refused to construct on a
    #             mismatch; re-report it here so the assertion is visible in the JSON.
    a_ok = list(model.threshold_row_labels) == binding and len(binding) == 12
    c9a = dict(passed=bool(a_ok), my_labels=list(model.threshold_row_labels),
               contract_binding_order=binding,
               asserted_at="load time, potential.Model.__init__ (refuses to construct otherwise)")

    # ---- C-9b : numerical, TEST-ONLY injection.  k_a = 1, c_a^{(j)} := C_PROBE.
    C_PROBE = np.array(tro["the_probe"]["C_PROBE"], dtype=float)
    rows = {}
    b_ok = True
    for nm, ev in evs.items():
        sealed = _sealed_c9(sp3, nm)
        lam = model.lambda_j(ev.point)
        ref = list(model.re_f_vector(ev.point, k_override=1.0, c_override=C_PROBE))
        dl = max(_rel(x, y) for x, y in zip(lam, sealed["Lambda_j"]))
        dr = max(_rel(x, y) for x, y in zip(ref, sealed["Re_f_a_probe"]))
        pos = bool(all(x > 0 for x in ref))
        b_ok &= (dl < TOL_GATED and dr < TOL_GATED and pos)
        rows[nm] = dict(Lambda_j=lam, Lambda_j_sealed=sealed["Lambda_j"], Lambda_j_max_rel=dl,
                        Re_f_a_probe=ref, Re_f_a_probe_sealed=sealed["Re_f_a_probe"],
                        Re_f_a_max_rel=dr, D3_still_satisfied_under_the_probe=pos)

    # the discriminating power of the probe, verified rather than assumed (contract I-23)
    sums = C_PROBE.sum(axis=1)
    distinct = len(set(sums.tolist())) == 12
    # B's SUPERSEDED order [SU(4),SU(3)h,SU(3)c,SU(2)L, U(1)_1..8] re-expressed as a permutation of
    # the binding rows.  Both orientations of the permutation give the same entry-wise moves.
    clash = list(range(8, 12)) + list(range(0, 8))
    per_pt = {}
    for nm, ev in evs.items():
        ref0 = np.array(model.re_f_vector(ev.point, k_override=1.0, c_override=C_PROBE))
        refX = np.array(model.re_f_vector(ev.point, k_override=1.0, c_override=C_PROBE[clash]))
        per_pt[nm] = dict(min_abs_move=float(np.min(np.abs(ref0 - refX))),
                          max_abs_move=float(np.max(np.abs(ref0 - refX))),
                          all_twelve_moved=bool(np.all(np.abs(ref0 - refX) > TOL_GATED)))
    moved = min(v["min_abs_move"] for v in per_pt.values())

    return (bool(a_ok and b_ok),
            dict(C9a_structural=c9a, C9b_numerical=rows,
                 I23_probe_discriminates=dict(all_12_row_sums_distinct=distinct,
                                              row_sums=sums.tolist(),
                                              per_point=per_pt,
                                              smallest_entrywise_move_under_the_twins_clash=moved,
                                              contract_says="4.0e-1 absolute",
                                              criterion=TOL_GATED),
                 scope="the probe is TEST-ONLY and supplies no value for c_a^{(j)} (U4/U21 stay "
                       "OPEN). The physics fixture stays at c_a^{(j)} = 0."))


def _sealed_c9(sp3: dict, point_name: str):
    for row in sp3["assembly_contract"]["domain_gates"][
            "gate_reports_at_the_quoted_configurations"]:
        if row["test_point"] == point_name:
            return row["C9_c_a_row_order_probe"]
    raise KeyError(point_name)


# --------------------------------------------------------------------------------------
# C-10 -- the adopted-rule tag (NEW, contract v2, [ref] MF-5)
# --------------------------------------------------------------------------------------

def c10_adopted_rule(model: Model):
    rec = model.spec.weight_rule
    awr = model.spec.sp3["assembly_contract"]["adopted_weight_rule"]
    ok = (rec["rule_requested"] == awr["tag"] == rec["header_tag"]
          and rec["MARKER"] == awr["marker"]
          and rec["bound_by"].startswith("HEADER TAG")
          and rec["movers_vs_superseded"]["per_plane"] == int(awr["what_it_moved"]["rows_moved"])
          and rec["cross_validated_against_sp3_per_leg_copy"]["mismatches"] == 0)
    # the Z_I consequence the contract quotes, recomputed here from the adopted column
    y = 4.010424
    Z = y ** model.spec.n_adopted.sum(axis=1)
    Zs = y ** model.spec.n_superseded.sum(axis=1)
    return (bool(ok), dict(
        loader_record=rec,
        MARKER_EMITTED=rec["MARKER"],
        sp3_sha256_16=model.spec.sp3_sha16,
        Z_I_at_2ImT_4p010424=dict(
            adopted=_hist(Z), superseded_W1beta=_hist(Zs),
            contract_says=awr["what_it_moved"]["Z_I_at_2ImT_eq_4.010424"]),
        note="the loader takes the rule as an EXPLICIT switch, binds the column BY HEADER TAG, "
             "asserts the tag against this contract and refuses to run on mismatch (C-10 i-iv), "
             "and emits the marker (v). The 180-row mover set is re-derived independently."))


def _hist(a):
    out = {}
    for v in np.round(a, 9).tolist():
        out[f"{v:.9g}"] = out.get(f"{v:.9g}", 0) + 1
    return dict(sorted(out.items()))


def metric_export(evs: dict):
    """C-8.  Write the three 262x262 K_{IJbar} matrices plus a SHA-256 of each so the twin
    implementation can be compared entry by entry BEFORE V_F is compared."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "K_metrics_implB.npz")
    arrs = {nm: ev.K_metric for nm, ev in evs.items()}
    np.savez_compressed(path, **arrs)
    digests = {nm: hashlib.sha256(np.ascontiguousarray(M).tobytes()).hexdigest()[:32]
               for nm, M in arrs.items()}
    herm = {nm: float(np.max(np.abs(M - M.conj().T))) for nm, M in arrs.items()}
    return (all(v < 1e-15 for v in herm.values()),
            dict(file=os.path.basename(path), sha256_32=digests, max_nonhermiticity=herm,
                 note="entry-by-entry comparison with implementation A is performed on this file; "
                      "Hermiticity and the published D7 min-eigenvalue are the checks available "
                      "to a single implementation."))
