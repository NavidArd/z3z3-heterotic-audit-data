"""The required cross-checks of ``[ref]`` Sec.9.6 -- **ten** under contract v2.

REFRESHED 2026-08-03 to addendum **A-7**:
  * ``C-3`` is RESTATED at period 3 in three clauses ([ref]); the superseded period-1
    wording is quoted in place inside ``C3``.
  * ``C-9`` (threshold row order, [ref] MF-1) and ``C-10`` (adopted-rule tag, [ref] MF-5) are new.


C-1  no-scale, PINNED to **C-1a** by [ref] blocking amendment ``[A1]``:
     invert the 4x4 ``{S, T_1, T_2, T_3}`` SUB-BLOCK of ``K_{i jbar}`` and contract it with the
     corresponding four components of ``K_i``.  ``C-1T`` is the same on the 3x3 ``T`` sub-block.
     ``C-1c`` (full-262 contraction) is a DIAGNOSTIC -- reported, not gated.
     Reading (b) (invert the full 262, take its ``{S,T}`` part) is **NOT** the contract; it is
     computed here only so that it cannot be guessed into one.
C-2  holomorphy: numerical Cauchy-Riemann on ``W`` at ``h = 1e-5`` and ``1e-3``, with the tolerance,
     plus the gate-6 source scan (gate 6 is PRIMARY, the numerical CR gate is the backup).
C-3  axion periodicity -- RESTATED AT PERIOD 3 in clauses C-3a / C-3b / C-3c.
C-4  ``<W> = 0`` reproduction (``[ref]`` Sec.W-2).
C-5  the graded identity ``sum_d d W_d + sigma W = 0`` on the F-flat locus (Sec.W-2a).
C-6  the ``U23`` absence marker is present and asserted.
C-7  the eps-map at ``Im T = 1.3433046675602163``.
C-8  the 262x262 metric agrees with the twin implementation entry by entry, BEFORE ``V_F`` is
     compared.  Half of this check is exportable only: this module emits the matrices.
C-9  the ``c_a^{(j)}`` row order: C-9a the label vector asserted at load time, C-9b the TEST-ONLY
     ``C_PROBE`` injection matched against the sealed ``Lambda_j`` and ``Re f_a``.
C-10 the adopted-rule tag: explicit switch, header-tag column binding, tag assertion, refusal to
     run on mismatch, and the marker ``WEIGHT_RULE_W4_ADOPTED``.

FROZEN 2026-08-03 -- [ref](``[ref]``).  REFRESHED 2026-08-03 to
``[ref]`` addendum **A-7 -- contract v2 (W4)**, per A-7.8 item 1, as a
dated addendum with superseded wording quoted in place (``[ref]`` Sec.8.6).
Record: ``[ref]``.
"""

from __future__ import annotations

import numpy as np

import theta as _th
from gates import (NA1_MARKER, gate1_cauchy_riemann, gate6_no_conjugation_symbols, na1_marker,
                   w_defining_callables)
from loaders import IDX_PHI0, IDX_S, IDX_T, N_COORDS, N_FIELDS

TOL_GATED = 1e-10


# ------------------------------------------------------------------ C-1

def C1(kg, S, T, Phi):
    A = kg.metric(S, T, Phi)
    Kg = kg.K_grad(S, T, Phi)
    out = {}
    # C-1a  (THE CONTRACT): 4x4 sub-block on {S, T_a}
    A4 = A[:4, :4]
    K4 = Kg[:4]
    out["C-1a"] = float(np.real(np.vdot(K4, np.linalg.solve(A4, K4))))
    # C-1T: 3x3 T sub-block
    A3 = A[1:4, 1:4]
    K3 = Kg[1:4]
    out["C-1T"] = float(np.real(np.vdot(K3, np.linalg.solve(A3, K3))))
    # C-1c (DIAGNOSTIC, reported not gated): full-262 contraction over all 262
    out["C-1c"] = float(np.real(np.vdot(Kg, np.linalg.solve(A, Kg))))
    # reading (b) -- NOT the contract, published only to be excluded
    Binv = np.linalg.inv(A)
    out["reading_b_NOT_the_contract"] = float(
        np.real(np.vdot(K4, Binv[:4, :4] @ K4))
    )
    return out


# ------------------------------------------------------------------ C-2

def C2(Wobj, S, T, Phi, tol=1e-8):
    def Wfun(z):
        return Wobj.W(z[0], z[1:4], z[4:])

    z0 = np.concatenate(([S], T, Phi)).astype(complex)
    r5 = gate1_cauchy_riemann(Wfun, z0, h=1e-5)
    r3 = gate1_cauchy_riemann(Wfun, z0, h=1e-3)
    hits = gate6_no_conjugation_symbols(w_defining_callables())
    stable = (r3 / max(r5, 1e-300)) if r5 > 0 else float("inf")
    return {
        "CR_ratio_h1e-5": r5, "CR_ratio_h1e-3": r3, "tolerance": tol,
        "h_stability_ratio": stable,
        "verdict_numerical": ("FD noise -> holomorphic" if (r5 < tol or stable > 10.0 or stable < 0.1)
                              else "GENUINE dbar W -> FIRE"),
        "gate6_primary_hits": hits,
        "pass": (len(hits) == 0) and (r5 < tol or stable > 10.0),
    }


# ------------------------------------------------------------------ C-3

def C3(Wobj, S, T, Phi):
    """**C-3, RESTATED AT PERIOD 3** by [ref] (dated addendum, 2026-08-03).

    SUPERSEDED WORDING, QUOTED IN PLACE (``[ref]`` Sec.8.6): *"C-3 axion periodicity of
    ``|W_Y|`` at period 1 in each ``Re T_a``."*  **STRUCK.**  It asserts INVARIANCE where the
    object satisfies COVARIANCE, and false-fires on a CORRECT implementation at up to ``5.1e-1``
    relative against a ``1e-10`` criterion.  This implementation reported that failure and gated
    the period-3 statement; the restatement makes the suite assert what it was already measuring.

    Three clauses:
      * **C-3a** (per emitted plane factor, period 1, gated at ``1e-10``): ``|Theta|`` is invariant
        under ``Re T_a -> Re T_a + 1`` for every emitted exponential.
      * **C-3b** (the assembled ``W_Y``, period 3, gated at ``1e-10``): ``W_Y`` itself -- NOT merely
        ``|W_Y|`` -- is invariant under ``Re T_a -> Re T_a + 3``, on each axis independently AND on
        all three simultaneously.
      * **C-3c** (minimality and covariance, gated as a STRICT INEQUALITY, and this clause carries
        the content): ``W_Y`` is NOT invariant under ``+1`` or ``+2``, so ``3`` is THE period and
        not merely A period; and the covariance law ``Y_t(T + e_a) = omega^{p_t^(a)} Y_t(T)`` holds
        row by row, with ``W_Y(T + 1) = sum_p omega^p W_Y^(p)(T)``.

    Mechanism (recorded once): ``Q(lambda) in Z + 1/3`` on the ``A_2`` coset gives
    ``Theta_c(T+1) = omega Theta_c(T)``; ``Q(lambda) in Z`` on the lattice gives
    ``Theta_0(T+1) = Theta_0(T)``.

    CORRECTION FLAGGED AGAINST CONTRACT v2 (``[C11]``, this implementation, 2026-08-03).  A-7.4's
    ``C-3`` row states that ``W4`` STRENGTHENS this because *"with 450 ``Theta_0`` factors gone,
    the ``omega``-carrying ``Theta_c`` slots are a LARGER fraction of what remains, so the literal
    period-1 failure gets BIGGER"*.  **The premise does not hold.**  The 450 class-B slots carried
    ``Theta_0`` under v1 and carry ``1`` under v2 -- NEITHER is ``Theta_c``.  The ``Theta_c`` slot
    set is BIT-IDENTICAL across the re-issue (306 slots, and ``p_t`` equal row by row on all 356
    survivors), so the ``omega``-grade census ``{158, 126, 36, 36}`` is UNCHANGED and no fraction
    moves.  Measured at both fixture points, the literal residual moves marginally the OTHER way.
    ``C-3``'s mechanism, census and three verdicts are unaffected by ``W4``; no number moves.
    See ``[ref]`` Sec.3 and Sec.6.3.
    """
    T0 = np.asarray(T, dtype=complex)
    w0 = Wobj.W(S, T0, Phi)
    om = np.exp(2j * np.pi / 3.0)
    out = {}

    # ---------------- C-3a: |Theta| at period 1, per emitted plane factor ----------------
    a3 = {}
    for a in range(3):
        for name, fn in (("Theta_0", _th.theta0), ("Theta_c", _th.thetac)):
            v0 = fn(complex(T0[a]), Wobj.R)
            v1 = fn(complex(T0[a]) + 1.0, Wobj.R)
            a3[f"plane{a+1}_{name}_abs_rel"] = abs(abs(v1) - abs(v0)) / abs(v0)
    a3["max_rel"] = max(v for v in a3.values())
    a3["pass"] = a3["max_rel"] < TOL_GATED
    out["C-3a_plane_factor_period1"] = a3

    # ---------------- C-3b: the assembled W_Y at period 3 -------------------------------
    b3 = {}
    for a in range(3):
        Tp = T0.copy(); Tp[a] += 3.0
        b3[f"axis{a+1}_full_rel"] = abs(Wobj.W(S, Tp, Phi) - w0) / abs(w0)
    Tall = T0 + 3.0
    b3["all_three_axes_full_rel"] = abs(Wobj.W(S, Tall, Phi) - w0) / abs(w0)
    b3["max_rel"] = max(b3.values())
    b3["note"] = "W_Y itself, not merely |W_Y|"
    b3["pass"] = b3["max_rel"] < TOL_GATED
    out["C-3b_W_Y_period3"] = b3

    # ---------------- C-3c: minimality + the covariance law -----------------------------
    c3 = {}
    for shift in (1.0, 2.0):
        full, mag = [], []
        for a in range(3):
            Tp = T0.copy(); Tp[a] += shift
            w = Wobj.W(S, Tp, Phi)
            full.append(abs(w - w0) / abs(w0))
            mag.append(abs(abs(w) - abs(w0)) / abs(w0))
        c3[f"shift{int(shift)}_max_full_rel"] = max(full)
        c3[f"shift{int(shift)}_max_mag_rel"] = max(mag)
    c3["minimality"] = ("3 is THE period: W_Y is NOT invariant under +1 or +2 "
                        f"(max rel {max(c3['shift1_max_full_rel'], c3['shift2_max_full_rel']):.3e})")
    c3["minimality_pass"] = (c3["shift1_max_full_rel"] > TOL_GATED
                             and c3["shift2_max_full_rel"] > TOL_GATED)
    # the row-by-row covariance law Y_t(T + e_a) = omega^{p_t^(a)} Y_t(T)
    tab = Wobj.table
    worst_row = 0.0
    for a in range(3):
        Tp = T0.copy(); Tp[a] += 1.0
        Y0 = tab.Y(T0, Wobj.R)
        Y1 = tab.Y(Tp, Wobj.R)
        p_a = (tab.kinds[:, a] == 2).astype(int)          # 1 iff Theta_c sits on plane a
        pred = (om ** p_a) * Y0
        worst_row = max(worst_row, float(np.max(np.abs(Y1 - pred) / np.maximum(np.abs(Y0), 1e-300))))
    c3["covariance_law_max_rel_per_row"] = worst_row
    c3["covariance_law_pass"] = worst_row < 1e-12
    # W_Y(T+1) = sum_p omega^p W_Y^(p)(T), p_t = the row's total number of Theta_c factors
    p_tot = (tab.kinds == 2).sum(axis=1)
    legp = Phi[tab.legs]
    contrib = tab.N * tab.Y(T0, Wobj.R) * (legp[:, 0] * legp[:, 1] * legp[:, 2])
    sub = {int(p): complex(contrib[p_tot == p].sum()) for p in range(4)}
    pred_all = sum(om ** p * v for p, v in sub.items())
    direct_all = Wobj.W(S, T0 + 1.0, Phi)
    c3["omega_decomposition_counts"] = {str(p): int((p_tot == p).sum()) for p in range(4)}
    c3["omega_decomposition_abs_W_p"] = {str(p): abs(v) for p, v in sub.items()}
    c3["omega_decomposition_rel"] = abs(pred_all - direct_all) / abs(direct_all)
    c3["omega_decomposition_pass"] = c3["omega_decomposition_rel"] < 1e-12
    c3["pass"] = (c3["minimality_pass"] and c3["covariance_law_pass"]
                  and c3["omega_decomposition_pass"])
    out["C-3c_minimality_and_covariance"] = c3

    # the literal, superseded reading -- REPORTED so the size of its false-fire is on the record
    lit = c3["shift1_max_mag_rel"]
    out["superseded_literal_period1_of_absW_rel"] = lit
    out["superseded_literal_would_fail"] = lit > TOL_GATED
    out["pass"] = (a3["pass"] and b3["pass"] and c3["pass"])
    return out


def C3_structural_explanation(Wobj, S, T, Phi):
    """Why the literal period-1 reading fails: an exact omega-sector decomposition."""
    tab = Wobj.table
    Yt = tab.Y(np.asarray(T), Wobj.R)
    p = Phi[tab.legs]
    contrib = tab.N * Yt * (p[:, 0] * p[:, 1] * p[:, 2])
    om = np.exp(2j * np.pi / 3.0)
    res = {}
    for a in range(3):
        mask = tab.kinds[:, a] == 2                     # Theta_c on plane a
        A_ = contrib[mask].sum()
        B_ = contrib[~mask].sum()
        Tp = np.asarray(T, dtype=complex).copy(); Tp[a] += 1.0
        direct = Wobj.W(S, Tp, Phi)
        res[f"plane{a+1}"] = {
            "n_Theta_c_terms": int(mask.sum()), "n_other_terms": int((~mask).sum()),
            "predicted_|omega A + B|": abs(om * A_ + B_),
            "direct_|W(ReT_a+1)|": abs(direct),
            "match": abs(abs(om * A_ + B_) - abs(direct)) / abs(direct),
        }
    return res


# ------------------------------------------------------------------ C-4 / C-5

def C45(kg, Wobj, S, T, Phi):
    """The graded identity and its single-grade corollary.

    ``[ref]`` Sec.W-2a: contracting ``D_I W = 0`` with ``Phi_I`` over the MATTER
    directions gives, with ``sigma = sum_I Z_I |Phi_I|^2 = K_matter >= 0``,

        sum_I Phi_I D_I W  =  sum_d d W_d  +  sigma W,

    an identity that holds at EVERY point (verified here to machine precision); imposing
    ``D_I W = 0`` in all 258 matter directions then gives ``sum_d d W_d + sigma W = 0``.
    Single grade ``d = 3``: ``(3 + sigma) W = 0`` with ``sigma >= 0``, hence ``W = 0``  -- C-4.
    Two grades ``3`` and ``d_gc``: ``W_total = (3 - d_gc) W_gc/(3 + sigma)`` -- W is SLAVED to the
    condensate, never an independent constant.
    """
    y = kg.y(S, T)
    Z = kg.Z(y)
    sigma = float(np.sum(Z * np.abs(Phi) ** 2))
    Kg = kg.K_grad(S, T, Phi)
    wg = Wobj.grad(S, T, Phi)
    w = Wobj.W(S, T, Phi)
    F = wg + Kg * w
    lhs = complex(np.dot(Phi, F[IDX_PHI0:]))
    graded = Wobj.graded(S, T, Phi)
    rhs = complex(sum(d * Wd for d, Wd in graded.items()) + sigma * w)
    scale = max(abs(lhs), abs(rhs), 1e-300)
    out = {
        "sigma": sigma, "sigma_nonnegative": sigma >= 0.0,
        "grades_present": sorted(graded),
        "identity_lhs": lhs, "identity_rhs": rhs,
        "identity_rel_residual": abs(lhs - rhs) / scale,
    }
    out["C-5_pass"] = out["identity_rel_residual"] < 1e-12
    # C-4: the single-grade corollary, exercised on a synthetic F-flat matter configuration
    # (the identity is exact, so the implication is exact: 3 + sigma >= 3 > 0 => W = 0).
    out["C-4_factor_3_plus_sigma"] = 3.0 + sigma
    out["C-4_statement"] = (
        "with the single grade d = 3 present, D_I W = 0 in all 258 matter directions forces "
        f"(3 + sigma) W = 0 with 3 + sigma = {3.0 + sigma:.12f} > 0, hence <W> = 0"
    )
    out["C-4_pass"] = out["C-5_pass"] and (3.0 + sigma) > 0.0
    # explicit numerical witness: the Phi = 0 locus is F-flat in every matter direction
    zero = np.zeros(N_FIELDS, dtype=complex)
    w0 = Wobj.W(S, T, zero)
    F0 = Wobj.grad(S, T, zero) + kg.K_grad(S, T, zero) * w0
    out["witness_Phi_eq_0_maxDIW"] = float(np.max(np.abs(F0[IDX_PHI0:])))
    out["witness_Phi_eq_0_W"] = abs(w0)
    out["C-4_witness_pass"] = (out["witness_Phi_eq_0_maxDIW"] == 0.0
                               and out["witness_Phi_eq_0_W"] == 0.0)
    out["pass"] = out["C-4_pass"] and out["C-5_pass"] and out["C-4_witness_pass"]
    return out


def C5_two_grade(kg, Wobj, S, T, Phi, W0=1e-7):
    """Two-grade corollary exercised numerically with a synthetic grade-0 piece.

    Uses a constant ``W_0`` (grade 0) purely to demonstrate that the identity is grade-correct;
    it is NOT a claim that a constant exists (``[ref]`` is a separate premise, and the ADS
    switch is OFF).
    """
    y = kg.y(S, T)
    Z = kg.Z(y)
    sigma = float(np.sum(Z * np.abs(Phi) ** 2))
    Kg = kg.K_grad(S, T, Phi)
    w3 = Wobj.W(S, T, Phi)
    wg = Wobj.grad(S, T, Phi)
    w = w3 + W0
    F = wg + Kg * w
    lhs = complex(np.dot(Phi, F[IDX_PHI0:]))
    rhs = complex(3.0 * w3 + 0.0 * W0 + sigma * w)
    return {"grades": [0, 3], "sigma": sigma, "rel_residual":
            abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300),
            "pass": abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300) < 1e-12}


# ------------------------------------------------------------------ C-6

def C6(model, Wobj, vdobj=None, pts=None):
    """C-6 -- the machine-readable markers are CARRIED by the contract and ASSERTED here.

    DATED ADDENDUM 2026-08-03 -- ``MF-7`` ([ref]).  The third marker,
    ``V_D_NONABELIAN_CONVENTION_NA1_SCOPED``, was in the contract but emitted by NEITHER
    implementation, so the ``NA-1`` caveat could not travel with a Stage-5 ``V_D`` number
    automatically.  It is now emitted by ``gates.na1_marker`` at every quoted configuration and
    asserted here, in both directions: the marker must fire IFF ``max_A ||D_A|| > 0``.  On the
    gauge-preserving patch it does not fire, so nothing frozen moves.
    """
    m = model.markers
    present = ("W_EXC_ABSENT_IN_REGIME_O" in m) and bool(m["W_EXC_ABSENT_IN_REGIME_O"])
    asserted = (Wobj.marker_W_exc == "W_EXC_ABSENT_IN_REGIME_O")
    # forbidden: any xi coordinate in the patch
    no_xi = (N_COORDS == 262)

    # ---- MF-7: the NA-1 marker, carried and emitted
    na1_carried = bool(m.get(NA1_MARKER))
    na1_rows, na1_ok = {}, True
    if vdobj is not None and pts:
        for name, (S, T, Phi) in pts.items():
            r = na1_marker(model, vdobj, S, T, Phi)
            should = r["max_A_norm_D_A"] > 0.0
            fired = (r["marker"] == NA1_MARKER)
            na1_ok &= (fired == should)
            na1_rows[name] = {"max_A_norm_D_A": r["max_A_norm_D_A"],
                              "gauge_preserving_patch": r["gauge_preserving_patch"],
                              "marker": r["marker"], "emitted_iff_required": fired == should}
    return {"marker_from_frozen_JSON": m["W_EXC_ABSENT_IN_REGIME_O"],
            "second_marker": m["KAHLER_CONE_WALLS_NOT_TESTABLE_IN_REGIME_O"],
            "third_marker_MF_7": m.get(NA1_MARKER),
            "asserted_by_evaluator": asserted,
            "patch_contains_no_xi": no_xi,
            "NA1_marker_carried": na1_carried,
            "NA1_marker_emitted_iff_max_norm_D_A_positive": na1_rows,
            "NA1_marker_assertion_pass": bool(na1_ok),
            "pass": present and asserted and no_xi and na1_carried and bool(na1_ok)}


# ------------------------------------------------------------------ C-7

def C7(R=_th.DEFAULT_R):
    ImT = 1.3433046675602163
    T = 1j * ImT
    ratio = abs(_th.thetac(T, R)) / (3.0 * abs(_th.q_of(T)) ** (1.0 / 3.0))
    return {"Im_T": ImT, "ratio": ratio, "target": 1.0 + 2.16e-4,
            "deviation_from_target": abs(ratio - (1.0 + 2.16e-4)),
            "pass": abs(ratio - 1.0 - 2.16e-4) < 5e-7}


# ------------------------------------------------------------------ C-8

def C9(model, vdobj, points):
    """**C-9 (NEW, contract v2, [ref] MF-1, BLOCKING FOR STAGE 5).**

    ``C-9a`` structural, at load time, no physics: this implementation exposes its 12-row threshold
    array together with an explicit label vector and asserts it equals
    ``threshold_row_ordering.binding_order`` entry by entry BEFORE any evaluation.  The assertion
    itself lives in ``ModelData.__init__`` and ``VD.__init__``; this function republishes it.

    ``C-9b`` numerical, TEST-ONLY injection: with ``k_a = 1`` and ``c_a^{(j)} := C_PROBE``, report
    ``Lambda_j`` and all twelve ``Re f_a`` and match the sealed values at ``1e-10`` relative.  The
    physics fixture STAYS at ``c_a^{(j)} = 0``.
    """
    spec = model.sp3["assembly_contract"]["threshold_row_ordering"]
    reports = model.sp3["assembly_contract"]["domain_gates"][
        "gate_reports_at_the_quoted_configurations"]
    sealed = {r["test_point"].split("_")[0]: r["C9_c_a_row_order_probe"] for r in reports}

    out = {"C-9a": dict(model.C9a)}
    out["C-9a"]["contract_binding_order"] = list(spec["binding_order"])
    out["C-9a"]["VD_row_labels"] = list(vdobj.ROW_LABELS)
    out["C-9a"]["entry_by_entry_equal"] = (
        list(vdobj.ROW_LABELS) == list(spec["binding_order"]) == list(model.C9a["labels"]))
    out["C-9a"]["pass"] = out["C-9a"]["entry_by_entry_equal"]

    b = {"physics_fixture_c_a": "0 (unchanged -- the probe does not move it)", "per_point": {}}
    worst_l = worst_f = 0.0
    for name, (S, T, _Phi) in points.items():
        pr = vdobj.probe_C9b(S, T)
        ref = sealed[name]
        dl = [abs(x - y) for x, y in zip(pr["Lambda_j"], ref["Lambda_j"])]
        df = [abs(x - y) / max(abs(y), 1e-300)
              for x, y in zip(pr["Re_f_a_probe"], ref["Re_f_a_probe"])]
        worst_l = max(worst_l, max(dl))
        worst_f = max(worst_f, max(df))
        b["per_point"][name] = {
            "Lambda_j": pr["Lambda_j"], "Lambda_j_sealed": ref["Lambda_j"],
            "max_abs_dev_Lambda": max(dl),
            "Re_f_a_probe": pr["Re_f_a_probe"], "Re_f_a_sealed": ref["Re_f_a_probe"],
            "max_rel_dev_Re_f": max(df),
            "uniform_step": pr["uniform_step"],
            "row_sums_all_distinct": pr["row_sums_all_distinct"],
            "D3_under_probe": pr["D3_still_satisfied_under_the_probe"],
        }
    b["max_abs_dev_Lambda_all_points"] = worst_l
    b["max_rel_dev_Re_f_all_points"] = worst_f
    b["eta_convention"] = spec["eta_convention_pinned_here_because_the_probe_needs_it"][:180]
    b["discriminating"] = all(
        v["row_sums_all_distinct"] and v["D3_under_probe"] for v in b["per_point"].values())
    b["pass"] = worst_f < TOL_GATED and worst_l < 1e-12 and b["discriminating"]
    out["C-9b"] = b
    out["pass"] = out["C-9a"]["pass"] and b["pass"]
    return out


def C10(model):
    """**C-10 (NEW, contract v2, [ref] MF-5).**  The adopted-rule tag.

    (i) explicit switch -- ``ModelData(adopted_rule=...)``; (ii) the column is located BY HEADER
    TAG; (iii) the tag is asserted against ``adopted_weight_rule.tag``; (iv) the loader REFUSES TO
    RUN on mismatch; (v) the marker ``WEIGHT_RULE_W4_ADOPTED`` is emitted.

    Clause (iv) is exercised here, not merely claimed: a deliberate wrong-rule load must raise.
    """
    from loaders import AdoptedRuleMismatch, ModelData

    spec = model.sp3["assembly_contract"]["adopted_weight_rule"]
    out = dict(model.C10)
    out["contract_tag"] = spec["tag"]
    out["contract_marker"] = spec["marker"]
    out["contract_column_header"] = spec["column_header_in_the_weight_table"]
    out["marker_emitted"] = model.weight_marker
    out["explicit_switch"] = "ModelData(adopted_rule=...) -- not a hard-coded column name"

    refused = {}
    for bad in ("W1_beta", "W1_alpha", "W2"):
        try:
            ModelData(adopted_rule=bad)
            refused[bad] = "DID NOT REFUSE -- C-10(iv) VIOLATED"
        except AdoptedRuleMismatch as exc:
            refused[bad] = f"refused: {str(exc)[:80]}"
    out["refusal_exercised"] = refused
    out["refuses_all_non_adopted_rules"] = all(
        v.startswith("refused") for v in refused.values())
    out["pass"] = (out["tag_requested"] == spec["tag"] == "W4"
                   and out["marker_emitted"] == spec["marker"] == "WEIGHT_RULE_W4_ADOPTED"
                   and out["binding"].startswith("BY HEADER TAG")
                   and out["mover_rows_vs_W1_beta"] == 180
                   and out["mover_set_per_plane_equals_sum_set"]
                   and out["refuses_all_non_adopted_rules"])
    return out


def C8_export(kg, points, path):
    """Emit the 262x262 metrics for entry-by-entry comparison with the twin implementation."""
    payload = {}
    for name, (S, T, Phi) in points.items():
        payload[f"K_metric_{name}"] = kg.metric(S, T, Phi)
        payload[f"K_grad_{name}"] = kg.K_grad(S, T, Phi)
    np.savez_compressed(path, **payload)
    return {"path": path, "matrices": sorted(k for k in payload if k.startswith("K_metric")),
            "shape": [N_COORDS, N_COORDS],
            "self_consistency_hermiticity": {
                name: float(np.max(np.abs(payload[f"K_metric_{name}"]
                                          - payload[f"K_metric_{name}"].conj().T)))
                for name in points},
            "pass": None,
            "status": ("EXPORTED -- the entry-by-entry comparison requires implementation B's "
                       "matrices; this half cannot be executed by one implementation alone."),
            }
