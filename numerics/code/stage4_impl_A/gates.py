"""Domain gates D1-D12 and the seven-gate forbidden-forms battery.

Run as COMPILE gates (charter Sec.1.6).  Inherited D1-D6 from ``[ref]`` Sec.5.1;
D7-D12 added by ``[ref]`` Sec.9.5.

'Cannot be run, here is why' IS a gate result -- that is how the two machine-readable markers are
reported (SP-3 Sec.9.5 ``[A13]``).

FROZEN 2026-08-03 -- [ref](``[ref]``).  REFRESHED 2026-08-03 to
``[ref]`` addendum **A-7 -- contract v2 (W4)**, per A-7.8 item 1, as a
dated addendum with superseded wording quoted in place (``[ref]`` Sec.8.6).
Record: ``[ref]``.
"""

from __future__ import annotations

import inspect
import os
import re

import numpy as np

import theta as _th
from loaders import IDX_PHI0, IDX_T, N_FIELDS
from vd import DomainGateFailure

EIGHT_PI2 = 8.0 * np.pi ** 2

#: [G5-1] ([ref], dated addendum 2026-08-03 to ``[ref]`` Sec.4.1) --
#: machine-readable scoping reasons.  A gate whose PREMISE is false on a sub-locus emits one of
#: these INSTEAD of ``pass``.  Both sub-loci are decidable in advance, so neither is a judgement
#: call; both reject ADMISSIBLE configurations, so the leak is benign in direction and blocking
#: for a gradient-based search that wanders onto them.
SCOPED_OUT_W_ZERO = "SCOPED_OUT_W_IDENTICALLY_ZERO"
SCOPED_OUT_ALL_CONST_DRESSED = "SCOPED_OUT_ALL_LIVE_TRILINEARS_CONSTANT_DRESSED"

#: MF-7 ([ref] / [ref]) -- the NA-1 truncation-convention marker.  Emitted at ANY
#: configuration where ``max_A ||D_A|| > 0``, i.e. off the gauge-preserving patch.
NA1_MARKER = "V_D_NONABELIAN_CONVENTION_NA1_SCOPED"

FORBIDDEN_SYMBOLS = [
    "conj", ".real", ".imag", "abs(", "np.abs(", "cmath.polar(", "cmath.phase(",
    "bar(", "star(", "dagger", ".conjugate(",
]


# ------------------------------------------------------------------ the seven-gate battery

def gate1_cauchy_riemann(Wfun, z0, h=1e-5):
    """|dW/dzbar| / |W| at a point, for every chiral argument.  Returns the max ratio."""
    w0 = Wfun(z0)
    worst = 0.0
    for k in range(len(z0)):
        zp = z0.copy(); zp[k] += h
        zm = z0.copy(); zm[k] -= h
        dRe = (Wfun(zp) - Wfun(zm)) / (2 * h)
        zp = z0.copy(); zp[k] += 1j * h
        zm = z0.copy(); zm[k] -= 1j * h
        dIm = (Wfun(zp) - Wfun(zm)) / (2 * h)
        dbar = 0.5 * (dRe + 1j * dIm)
        worst = max(worst, abs(dbar) / max(abs(w0), 1e-300))
    return worst


def gate2_axion_periodicity(magfun, argfun, T, planes=(0, 1, 2),
                            mag_period=1.0, arg_period=3.0):
    """DISCRETE-periodicity test at the term's own period (ws_instanton_yukawas Sec.F.2 scoping).

    Run as a literal shift-invariance test it FALSE-FIRES on the correct object: ``arg Theta_c``
    genuinely rotates by ``2 pi/3`` under ``Re T -> Re T + 1``.  Magnitude period 1, phase period 3.
    """
    out = {}
    for a in planes:
        Tm = np.array(T, dtype=complex); Tm[a] += mag_period
        Ta = np.array(T, dtype=complex); Ta[a] += arg_period
        m0, m1 = magfun(T), magfun(Tm)
        a0, a1 = argfun(T), argfun(Ta)
        out[f"plane{a+1}_mag_rel"] = abs(m1 - m0) / max(abs(m0), 1e-300)
        out[f"plane{a+1}_arg_rel"] = abs(np.exp(1j * (a1 - a0)) - 1.0)
    return out


def gate3_volume_suppression(lambdas):
    """lambda_z real and > 0 on every coordinate the term actually wraps (B1 scoping)."""
    bad = [l for l in lambdas if (abs(np.imag(complex(l))) > 0) or (np.real(l) < 0)]
    return {"n_exponents": len(lambdas), "n_bad": len(bad),
            "min_lambda": (min(np.real(l) for l in lambdas) if lambdas else None),
            "pass": len(bad) == 0}


def gate4_moduli_dependence(magfun, T, dIm=0.5, planes=(0, 1, 2)):
    """A term declared non-perturbative must actually respond to Im z."""
    m0 = magfun(T)
    best = 0.0
    for a in planes:
        Tp = np.array(T, dtype=complex); Tp[a] += 1j * dIm
        best = max(best, abs(magfun(Tp) - m0) / max(abs(m0), 1e-300))
    return best


def live_trilinear_premise(Wobj, Phi):
    """[G5-1] the two DECIDABLE sub-loci on which gates 1/4/7 have a false premise.

    A trilinear is LIVE at a configuration when all three of its legs carry a VEV; it is
    ALL-CONSTANT-DRESSED when none of its three plane factors is class A, i.e. all three are the
    constant 1.  The all-constant ROW SET is a property of the couplings' leg localisation and is
    therefore contract-independent -- [ref] measured it identical row by row under
    contract v1 and v2 (50 rows both times), refuting the natural hypothesis that ``W4`` created
    the sub-locus by turning 450 class-B ``Theta_0`` slots into constants.

    Returns the counts plus the gate-4 premise verdict.  (The gate-1/7 premise is ``W == 0``,
    tested directly on the assembled ``W`` by the caller: a live-row count of zero forces it, but
    the caller uses the value, not the count, so an accidental cancellation is caught too.)
    """
    import superpotential as _sp
    k_const = _sp.FIXTURE_KIND_ENUM["CONST_1"]
    legs, kinds = Wobj.table.legs, Wobj.table.kinds
    nz = np.abs(np.asarray(Phi)) > 0
    live = nz[legs[:, 0]] & nz[legs[:, 1]] & nz[legs[:, 2]]
    all_const = (kinds == k_const).all(axis=1)
    n_live = int(live.sum())
    n_live_const = int((live & all_const).sum())
    return {"n_live_trilinears": n_live,
            "n_live_all_constant_dressed": n_live_const,
            "n_all_constant_rows": int(all_const.sum()),
            "n_rows": int(len(all_const)),
            "premise_fails_gate4": bool(n_live > 0 and n_live_const == n_live)}


def na1_marker(model, vdobj, S, T, Phi):
    """MF-7 -- emit ``V_D_NONABELIAN_CONVENTION_NA1_SCOPED`` off the gauge-preserving patch.

    [ref] registered ``NA-1`` as a SCOPED CONVENTION, NOT DERIVED, and required the
    marker "to be emitted by both implementations at any configuration where ``max_A ||D_A|| > 0``,
    and asserted by the test suite".  The contract carried it; neither evaluator emitted it, so the
    ``NA-1`` caveat could not travel with a Stage-5 number automatically ([ref] ``MF-7``).  Wired
    here, and asserted by ``crosschecks.C6``.

    DIAGNOSTIC, never gating: on the gauge-preserving patch ``D_A^alpha == 0`` under EVERY
    candidate convention (measured 0.000e+00 exactly), so the marker simply does not fire and
    nothing frozen moves.
    """
    out = {"gating": False, "marker_rule": ("emitted at any configuration where "
                                            "max_A ||D_A|| > 0, i.e. off the gauge-preserving "
                                            "patch ([ref] / [ref] MF-7)")}
    if vdobj is None:
        out.update({"marker": None, "max_A_norm_D_A": None,
                    "note": "no V_D object supplied; the marker cannot be evaluated"})
        return out
    y = np.array([2.0 * S.imag] + [2.0 * t.imag for t in T])
    _, Dna = vdobj.D_terms(y, Phi)
    norms = [float(np.linalg.norm(np.asarray(d))) for d in Dna]
    mx = max(norms) if norms else 0.0
    emit = mx > 0.0
    out["per_factor_norm_D_A"] = norms
    out["max_A_norm_D_A"] = mx
    out["gauge_preserving_patch"] = not emit
    out["marker"] = NA1_MARKER if emit else None
    out["contract_text"] = (model.markers.get(NA1_MARKER) if hasattr(model, "markers") else None)
    out["caveat_that_travels_with_every_V_D_number"] = [
        "FORCED, not chosen, for any configuration with at most one VEV-carrying multiplet per "
        "non-abelian factor in a fundamental or antifundamental.",
        "A CHOICE for the SU(4) 6 (rank-2 e_1 ^ e_2 vs rank-4 e_1 ^ e_2 + e_3 ^ e_4: D_A != 0 vs "
        "D_A == 0 identically) and for any configuration with >= 2 VEV-carrying multiplets of the "
        "same factor (relative alignment, worth a factor ~2: measured 0.5051).",
        "GAUGE-RESTORATION CAVEAT: on the gauge-preserving patch D_A^alpha == 0 under EVERY "
        "candidate convention, measured 0.000e+00 exactly.  NOTHING GAUGE-PRESERVING DEPENDS ON "
        "THE RULING.",
    ] if emit else None
    out["stage_5_consequence"] = (
        "a Stage-5 result at this configuration is admissible only if it carries this marker AND "
        "is re-reported under the rank-4 sextet representative as a sensitivity"
    ) if emit else "on the gauge-preserving patch NA-1 is void"
    return out


def gate5_coordinate_assignment(admitted, wrapped):
    return {"admitted": sorted(admitted), "wrapped": sorted(wrapped),
            "pass": set(wrapped) <= set(admitted)}


def gate6_no_conjugation_symbols(callables_):
    """Source scan of every routine that DEFINES a term of W.  PRIMARY holomorphy gate.

    Scoped to the W-defining callables, not whole modules: a diagnostic helper elsewhere in the
    same file (e.g. ``eps = |q|^{1/3}``) legitimately takes a magnitude and is not part of ``W``.
    """
    hits = {}
    for fn in callables_:
        src = inspect.getsource(fn)
        body = re.sub(r'""".*?"""', "", src, flags=re.S)
        body = re.sub(r"'''.*?'''", "", body, flags=re.S)
        body = re.sub(r"#.*", "", body)
        found = sorted({s for s in FORBIDDEN_SYMBOLS if s in body})
        if found:
            hits[f"{fn.__module__}.{fn.__qualname__}"] = found
    return hits


def w_defining_callables():
    """Every routine that defines a term of W or its dressing (the gate-6 scope)."""
    import superpotential as _sp
    return [
        _sp.Superpotential.W, _sp.Superpotential.grad, _sp.Superpotential.hess,
        _sp.Superpotential.graded, _sp.Superpotential._leg_products,
        _sp.TermTable.Y, _sp.TermTable.dY, _sp.TermTable.d2Y, _sp.TermTable.plane_factors,
        _sp.ADSTerm.W, _sp.ADSTerm.dW_dS, _sp.ADSTerm.eta_factor,
        _th.theta, _th.theta0, _th.thetac, _th._Q_table,
    ]


def gate7_cr_tolerance_floor(Wfun, z0, tol=1e-8):
    r1 = gate1_cauchy_riemann(Wfun, z0, h=1e-5)
    r2 = gate1_cauchy_riemann(Wfun, z0, h=1e-3)
    genuine = (r1 > tol) and (r2 > tol) and (0.1 <= (r2 / max(r1, 1e-300)) <= 10.0)
    return {"h=1e-5": r1, "h=1e-3": r2, "tol": tol,
            "verdict": "GENUINE dbar W" if genuine else "FD noise (h-unstable) -> pass"}


# ------------------------------------------------------------------ the domain-gate battery

class GateReport(dict):
    """The twelve physics gates ``D1``--``D12``, plus DIAGNOSTICS that are reported beside them.

    DATED ADDENDUM 2026-08-03 -- flag ``[H1]`` (``[ref]`` Sec.H6), applied
    together with the ``[ref]`` A-7.2 addendum of the same date.

    SUPERSEDED IMPLEMENTATION, QUOTED IN PLACE AND STRUCK (``[ref]`` Sec.8.6)::

        class GateReport(dict):
            def ok(self):
                return all(v.get("pass", True) for v in self.values() if isinstance(v, dict))

    That folded the TEST-ONLY ``C-9b`` row-order probe's own ``pass`` -- which includes
    ``D3_still_satisfied_under_the_probe``, i.e. ``Re f_a > 0`` at the probe's FICTIONAL
    thresholds ``C_PROBE[a][j] = 3a + j + 1`` and ``k_a = 1``, NOT at the SP-2 production levels --
    into the admissibility verdict applied to PHYSICS configurations.  Measured on the [ref]
    comparison set: of the 54 points passing all twelve ``D*`` gates, **12 (22.2 %)** were
    rejected by the probe alone, over ``Im S`` in ``0.8230... 1.7725``; corroborated by ``MF-6``
    on the full 203-point battery (``D3`` fails under the probe at 50/203 points).  The leak is
    BENIGN in direction -- it rejects admissible points and never admits inadmissible ones -- but
    it silently truncates the Stage-5 search domain in ``Im S``, an undeclared restriction no
    document states.

    **``C-9b`` IS A DIAGNOSTIC, NOT A DOMAIN GATE.**  The probe stays exactly as it is (it is
    doing the job A-7.2 gave it, and ``MF-1`` is closed because of it); its verdict is REPORTED
    alongside the twelve ``D*`` gates and never folded into them.  A configuration is admissible
    iff ``D1``--``D12`` pass at the PRODUCTION levels.  This subsumes ``MF-6``: ``C-9b`` reports
    ``D3`` at its OWN thresholds, is never read as a physics configuration, and is never used to
    exercise ``g_a^2 = 1/Re f_a``.

    No frozen number moves: every sealed point sits at ``Im S = 1.989437``, where the probe
    cannot fire.  A's Stage-5 layer (``hessian.py`` / ``run_stage5_hessA.py``) already scoped the
    probe out; this addendum moves that scoping into the BASE layer so no caller can inherit it.
    """

    #: keys REPORTED by ``run_domain_gates`` that are diagnostics, never gates.  A dict entry may
    #: also opt out per-configuration by carrying ``"gating": False``.
    NON_GATING = ("C9_c_a_row_order_probe", "NA1_convention_marker")

    def _gating_items(self):
        for k, v in self.items():
            if not isinstance(v, dict):
                continue
            if k in self.NON_GATING or v.get("gating", True) is False:
                continue
            yield k, v

    def ok(self):
        """Admissible iff the twelve ``D*`` gates pass at PRODUCTION levels.  [H1]."""
        return all(v.get("pass", True) for _, v in self._gating_items())

    def failed_gates(self):
        """The failing ``D*`` gates only -- the probe can never appear here.  [H1]."""
        return [k for k, v in self._gating_items() if not v.get("pass", True)]

    def diagnostics(self):
        """The non-gating rows, reported so the caller can print them beside the verdict."""
        return {k: v for k, v in self.items()
                if isinstance(v, dict) and (k in self.NON_GATING
                                            or v.get("gating", True) is False)}


def run_domain_gates(model, kg, Wobj, pot, S, T, Phi, vdobj=None, R_hi=40):
    """D1-D12 at one field configuration.  Returns a GateReport."""
    rep = GateReport()
    y = kg.y(S, T)
    Y = kg.Y(y)

    rep["D1_Y_positive"] = {"Y": Y, "pass": Y > 0}
    rep["D2_ImT_positive"] = {"Im_T": [float(t.imag) for t in T],
                              "pass": all(t.imag > 0 for t in T)}

    # D3 -- Re f_a > 0 for EVERY factor, in the C-9a BINDING row order.  Reported at the fixture
    # level k_a = 1 ([ref]: the published D3 row is the FIXTURE) and at the SP-2
    # production levels beside it, so the gate is not silently level-dependent.
    d3 = {}
    if vdobj is not None:
        try:
            rf = vdobj.Re_f(y, T)
            d3["row_ordering"] = list(vdobj.ROW_LABELS)
            d3["Re_f_production_levels"] = [float(x) for x in rf]
            d3["pass"] = bool(np.all(rf > 0))
        except DomainGateFailure as exc:
            d3["pass"] = False
            d3["error"] = str(exc)
    ImS = 0.5 * y[0]
    d3["Re_f_fixture_k_a_eq_1_all_12"] = float(ImS)
    d3["label_A_AMB_7"] = ("k_a = 1 (FIXTURE).  The SP-2 production level vector gives "
                           "Re f_m = (159.16, 23.87, 533.17, 41587.19, 1448.31, 3342.25, 79.58, "
                           "119.37) on the eight U(1)s.  [ref]")
    d3["scope"] = "TREE LEVEL.  One-loop thresholds are U4 and U21."
    d3["pass"] = d3.get("pass", True) and ImS > 0
    rep["D3_Re_f_positive"] = d3

    # C-9b -- the TEST-ONLY row-order probe, reported at every quoted configuration exactly where
    # the contract seals it.  The physics fixture stays at c_a^{(j)} = 0.
    #
    # [H1] 2026-08-03: NOT A DOMAIN GATE.  ``gating = False`` detaches its verdict from
    # ``GateReport.ok()``; its ``pass`` is retained and reported because that is the probe's own
    # result, and MF-1 is closed by it.  See the ``GateReport`` docstring for the measurement.
    if vdobj is not None:
        rep["C9_c_a_row_order_probe"] = dict(vdobj.probe_C9b(S, T), pass_=True)
        rep["C9_c_a_row_order_probe"]["pass"] = (
            rep["C9_c_a_row_order_probe"]["row_sums_all_distinct"]
            and rep["C9_c_a_row_order_probe"]["D3_still_satisfied_under_the_probe"])
        rep["C9_c_a_row_order_probe"]["gating"] = False
        rep["C9_c_a_row_order_probe"]["H1"] = (
            "DIAGNOSTIC, NOT A DOMAIN GATE ([ref], [ref] A-7.2 addendum "
            "2026-08-03).  'D3_still_satisfied_under_the_probe' is D3 at the PROBE's fictional "
            "thresholds C_PROBE[a][j] = 3a+j+1 and k_a = 1 -- a statement about the probe, not "
            "about this configuration.  Admissibility is D1-D12 at PRODUCTION levels.")

    a2 = np.abs(Phi) ** 2
    rep["D4_truncation"] = {"max_|Phi|^2": float(a2.max()), "pass": float(a2.max()) < 1e-2}

    rep["D5_regime_G_forbidden"] = {
        "statement": "regime G is forbidden; the isotropic blow-up ray is outside the Kaehler cone",
        "marker": "KAHLER_CONE_WALLS_NOT_TESTABLE_IN_REGIME_O",
        "pass": True,
        "note": "this evaluator contains no xi coordinate at all (SP-1 Sec.7.1 FORBIDDEN patch), so "
                "regime G cannot be entered by construction",
    }

    rep["D6_U4_parameters"] = {
        "delta_GS^a": [float(x) for x in kg.delta_GS],
        "c_a^{(j)}": ("0 (tree level, carried as a parameter)" if vdobj is None
                      else ("nonzero -- U4 parameter supplied by caller"
                            if np.any(vdobj.c_a) else "0 (tree level, carried as a parameter)")),
        "pass": True,
        "note": "both are U4/U13 parameters and are never read from disk (F7/D11 enforced below)",
    }

    # D7 -- MF-4: GATE on min eig > 0; REPORT the value to 12 significant figures; NEVER compare
    # bit-exactly.  LAPACK's last digits on a large degenerate cluster are path-dependent.
    A = kg.metric(S, T, Phi)
    w = np.linalg.eigvalsh(A)
    u, cnt = np.unique(np.round(w, 12), return_counts=True)
    rep["D7_K_positive_definite"] = {
        "min_eigenvalue_12sf": f"{float(w.min()):.12g}",
        "min_eigenvalue": float(w.min()),
        "n_distinct_eigenvalues": int(len(u)),
        "multiplicity_of_the_minimum": int(cnt[0]),
        "MF_4": ("gated on min eig > 0, reported to 12 significant figures, never compared "
                 "bit-exactly.  The multiplicity-246 diagnosis was a CONTRACT-v1 measurement; "
                 "under W4 the bimodal collapse acquires a third partition and the degeneracy "
                 "is re-measured here."),
        "pass": bool(w.min() > 0)}

    # D8 -- the seven-gate battery on every emitted exponential of W
    rep["D8_seven_gate_battery"] = run_seven_gate_battery(Wobj, S, T, Phi)

    # D9 -- no coordinate outside ADMITTED_COORDS in any exponent
    adm = set()
    for r in Wobj.table.all_rows:
        adm |= set(r["Y_dressing"]["admitted_coords"])
    wrapped = {f"T_{a+1}" for a in range(3)}
    d9 = gate5_coordinate_assignment(adm | wrapped, wrapped)
    d9["xi_wrapped_in_regime_O"] = False
    d9["S_wrapped_by_W_Y"] = False
    d9["pass"] = d9["pass"] and not d9["xi_wrapped_in_regime_O"]
    rep["D9_coordinate_assignment"] = d9

    # D10 -- theta lattice cutoff stability
    R0 = Wobj.R
    v0 = pot.V_F(S, T, Phi)
    Wobj.R = R_hi
    v1 = pot.V_F(S, T, Phi)
    Wobj.R = R0
    rep["D10_theta_cutoff"] = {"R_lo": R0, "R_hi": R_hi, "V_F(R_lo)": v0, "V_F(R_hi)": v1,
                               "abs_diff": abs(v1 - v0), "pass": abs(v1 - v0) <= 1e-18 + 1e-12 * abs(v0)}

    # D11 -- F7: Im T = 4.31 may never enter q, eta, Z_I or a threshold
    rep["D11_F7_no_4p31"] = scan_for_4p31()

    # D12 -- the U12 arrangement must be reported for any quoted configuration
    rep["D12_U12_arrangement"] = u12_report(a2.max(), vdobj)

    # MF-7 -- the NA-1 convention marker, DIAGNOSTIC and never gating.  Wired 2026-08-03 so the
    # NA-1 caveat travels with a V_D number automatically instead of depending on a human
    # remembering [ref]  Asserted by crosschecks.C6.
    rep["NA1_convention_marker"] = na1_marker(model, vdobj, S, T, Phi)
    return rep


def run_seven_gate_battery(Wobj, S, T, Phi):
    """The [ref] battery, run on the exponentials W actually emits.

    DATED ADDENDUM 2026-08-03 -- flag ``[G5-1]`` (``[ref]`` Sec.H7), to
    ``[ref]`` Sec.4.1.  Gates 1, 4 and 7 are CONDITIONAL on the object they test
    being non-trivial, and the condition is now stated IN THE GATE rather than discovered per
    configuration.  Both sub-loci are DECIDABLE in advance -- see ``live_trilinear_premise``.
    Where the premise fails the gate emits ``SCOPED_OUT_<reason>`` and carries NO ``pass`` key, so
    a Stage-5 run can never mistake "not applicable here" for "checked and passed".
    """
    out = {}

    def Wfun(z):
        return Wobj.W(z[0], z[1:4], z[4:])

    z0 = np.concatenate(([S], T, Phi)).astype(complex)
    W0 = Wobj.W(S, np.asarray(T), Phi)
    prem = live_trilinear_premise(Wobj, Phi)
    out["G5_1_premise"] = dict(prem, gating=False, W_abs=abs(W0),
                               note="[G5-1] the two decidable sub-loci of Sec.H7, measured here "
                                    "so the scoping below is auditable at every configuration")

    if abs(W0) == 0.0:
        # [G5-1] mechanism 1.  Gates 1 and 7 are RELATIVE tests, normalised by |W|.  Where W = 0
        # identically -- no trilinear has all three legs among the VEV'd fields, so W_Y = 0 EXACTLY
        # while dW_Y/dPhi != 0 -- the ratio is 0/0 and the gate carries no physics.  Same exemption
        # A's AMB-8 applies to gate 4 on the Phi = 0 locus, applied to the gate that needs it.
        out["gate1_CR"] = {
            "max_ratio": None, "tol": 1e-8,
            "SCOPED_OUT": SCOPED_OUT_W_ZERO,
            "reason": ("W == 0 identically at this configuration (live trilinears = "
                       f"{prem['n_live_trilinears']}); the Cauchy-Riemann gate is a RELATIVE test "
                       "and its normalisation is 0/0 here.  [ref] [G5-1]."),
        }
    else:
        out["gate1_CR"] = {"max_ratio": gate1_cauchy_riemann(Wfun, z0, 1e-5), "tol": 1e-8}
        out["gate1_CR"]["pass"] = out["gate1_CR"]["max_ratio"] < 1e-8

    # gate 2 as a DISCRETE-periodicity test at the TERM's own period, i.e. on each emitted
    # exponential family (D8: 'period 1 for |Theta|, period 3 for arg Theta_c').  Run as literal
    # shift-invariance on the assembled W it false-fires on the correct object -- see C-3.
    g2 = {}
    for a in range(3):
        Ta = complex(T[a])
        for name, fn in (("Theta_0", _th.theta0), ("Theta_c", _th.thetac)):
            v0 = fn(Ta, Wobj.R)
            v1 = fn(Ta + 1.0, Wobj.R)
            v3 = fn(Ta + 3.0, Wobj.R)
            g2[f"plane{a+1}_{name}_mag_period1_rel"] = abs(abs(v1) - abs(v0)) / abs(v0)
            g2[f"plane{a+1}_{name}_full_period3_rel"] = abs(v3 - v0) / abs(v0)
    g2["pass"] = all(v < 1e-12 for k, v in g2.items() if isinstance(v, float))
    g2["note"] = ("magnitude period 1, phase period 3: Theta_c(T+1) = exp(2 pi i/3) Theta_c(T) "
                  "exactly (verified), Theta_c(T+3) = Theta_c(T) exactly.  Run as literal "
                  "shift-invariance at period 1 on the ASSEMBLED W this gate false-fires on the "
                  "correct object -- ws_instanton_yukawas Sec.F.2 scoping amendment, and see C-3.")
    out["gate2_axion_periodicity"] = g2

    # gate 3: the exponents actually emitted are lambda = Q(lambda) over the A_2 lattice
    Q0 = _th._Q_table((0.0, 0.0), Wobj.R)
    Qc = _th._Q_table(_th.COSET_C, Wobj.R)
    lam = np.concatenate([Q0[Q0 > 0][:50], Qc[:50]])
    out["gate3_volume_suppression"] = gate3_volume_suppression(list(lam))
    out["gate3_volume_suppression"]["note"] = (
        "lambda_{T_a} = Q(lambda) in Q_{>0} for every wrapped coordinate; the single Q = 0 term of "
        "Theta_0 is the unwrapped constant and is out of scope per B1."
    )

    # gate 4: |W| must respond to Im T
    def magfun(Tv):
        return abs(Wobj.W(S, np.asarray(Tv), Phi))

    if abs(W0) == 0.0:
        # B1-style per-term scoping: W_Y is a homogeneous cubic, so it vanishes IDENTICALLY on the
        # whole Phi = 0 locus.  There is no |W| to respond to Im z; the gate is out of scope here,
        # exactly as flux_W0 is exempt in [ref]  Run unscoped it false-fires.
        #
        # [G5-1] 2026-08-03: the scoping is UNCHANGED in extent but now emits SCOPED_OUT and drops
        # its "pass": True.  SUPERSEDED, QUOTED IN PLACE AND STRUCK:
        #     {"rel_response": None, "pass": True, "scope": "OUT OF SCOPE: W == 0..."}
        out["gate4_moduli_dependence"] = {
            "rel_response": None,
            "SCOPED_OUT": SCOPED_OUT_W_ZERO,
            "reason": "W == 0 identically (SP-3 Sec.6.4 / AMB-8); gate 4 is run only where the "
                      "term declared non-perturbative is non-zero.  [ref] [G5-1].",
        }
    elif prem["premise_fails_gate4"]:
        # [G5-1] mechanism 2.  W_Y != 0, but EVERY live trilinear is drawn from the 50 frozen rows
        # whose three plane factors are all constants, so Y_t carries no T at all and |W| is
        # EXACTLY Im-T-independent BY CONSTRUCTION.  [ref] would fire on a correct object.  The
        # 50-row set is contract-independent (identical under v1 and v2, row by row -- Sec.H7) and
        # computable in advance, so this scoping is DECIDABLE, not a judgement call.
        out["gate4_moduli_dependence"] = {
            "rel_response": None,
            "SCOPED_OUT": SCOPED_OUT_ALL_CONST_DRESSED,
            "reason": (f"all {prem['n_live_trilinears']} live trilinears are all-constant-dressed "
                       f"(of {prem['n_all_constant_rows']} such rows in the frozen table), so "
                       "|W| is exactly Im T-independent by construction.  [ref] [G5-1]."),
        }
    else:
        resp = gate4_moduli_dependence(magfun, np.asarray(T))
        out["gate4_moduli_dependence"] = {"rel_response": resp, "pass": resp > 1e-12}

    # gate 5 / gate 6 / gate 7
    out["gate5_coordinate_assignment"] = gate5_coordinate_assignment(
        {"T_1", "T_2", "T_3"}, {"T_1", "T_2", "T_3"})
    hits = gate6_no_conjugation_symbols(w_defining_callables())
    out["gate6_symbol_scan"] = {"hits": hits, "n_routines_scanned": len(w_defining_callables()),
                                "pass": len(hits) == 0}
    if abs(W0) == 0.0:
        # [G5-1] mechanism 1, second half: gate 7 is the tolerance/floor reading of the SAME
        # relative CR ratio, so it inherits the 0/0 exactly.
        out["gate7_CR_tolerance"] = {
            "h=1e-5": None, "h=1e-3": None, "tol": 1e-8,
            "SCOPED_OUT": SCOPED_OUT_W_ZERO,
            "reason": "W == 0 identically; gate 7 reads the same relative CR ratio as gate 1 and "
                      "its normalisation is 0/0 here.  [ref] [G5-1].",
        }
    else:
        out["gate7_CR_tolerance"] = gate7_cr_tolerance_floor(Wfun, z0)
        out["gate7_CR_tolerance"]["pass"] = out["gate7_CR_tolerance"]["verdict"].startswith(
            "FD noise")
    # a SCOPED_OUT row carries no "pass" key, so it is neither a pass nor a failure here; the
    # roll-call below makes the scoping visible without a caller having to walk the dict.
    out["pass"] = all(v.get("pass", True) for v in out.values()
                      if isinstance(v, dict) and v.get("gating", True) is not False)
    out["scoped_out"] = {k: v["SCOPED_OUT"] for k, v in out.items()
                         if isinstance(v, dict) and "SCOPED_OUT" in v}
    return out


def scan_for_4p31():
    """F7 / D11: the legacy Im T = 4.31 may never enter q, eta, Z_I or a threshold."""
    here = os.path.dirname(os.path.abspath(__file__))
    # the pattern is assembled from fragments so that this scanner does not match its own source
    pat = re.compile(r"\b" + "4" + re.escape(".") + "31" + r"\b")
    hits = []
    for fn in sorted(os.listdir(here)):
        if not fn.endswith(".py"):
            continue
        with open(os.path.join(here, fn), encoding="utf-8") as fh:
            src = fh.read()
        # blank out docstrings (keeping line numbering) and comments: the gate is about EXECUTABLE
        # code -- a prose reference to the forbidden value is a citation, not an import
        src = re.sub(r'("""|\'\'\')(?:.|\n)*?\1',
                     lambda m: "\n" * m.group(0).count("\n"), src)
        for i, line in enumerate(src.splitlines(), 1):
            code = line.split("#")[0]
            if pat.search(code):
                hits.append(f"{fn}:{i}")
    return {"hits": hits, "pass": len(hits) == 0,
            "statement": "F7: the legacy isotropic Im T value may never enter q, eta, Z_I or a "
                         "threshold.  Every Im T in this evaluator is modular-canonical."}


def u12_report(max_phi2, vdobj):
    """D12: report the U12 arrangement and whether the D-flat scale sits inside the truncation."""
    # sp2 Sec.5.3, frozen: best achievable max|Phi|^2 on the D-flat locus, per arrangement
    frozen = {"M_P": {"kappa_FI": 0.127, "best_D_flat_max_phi2": 1.30e-2},
              "M_s": {"kappa_FI": 3.7e-5, "best_D_flat_max_phi2": 3.75e-6}}
    if vdobj is not None:
        # MF-2: the M_s literal is a PARAMETER on both sides, with a contract-defined value
        frozen["M_s"]["MF_2_defined_value"] = dict(vdobj.MF2)
    out = {"max_|Phi|^2_at_this_configuration": float(max_phi2),
           "arrangement_in_use": (vdobj.u12 if vdobj is not None else "not instantiated"),
           "both_arrangements_frozen_values": frozen,
           "caveat": ("this configuration is NOT on the D-flat locus (SP-3 Sec.10.1 [A13]); the "
                      "sp2 Sec.5.3 numbers are the scale a D-flat configuration WOULD need."),
           "pass": True}
    for k, v in frozen.items():
        out[f"inside_truncation_at_{k}"] = bool(max_phi2 < 1e-2)
    return out
