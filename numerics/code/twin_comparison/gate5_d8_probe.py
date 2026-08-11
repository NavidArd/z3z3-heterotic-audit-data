"""
[ref] -- the D8 sub-gate failures found by the Hessian comparison set, and their mechanism.

The 64-point Hessian comparison set contains 10 configurations that pass D1-D7 and D9-D12 and
FAIL `D8_seven_gate_battery`.  All 10 lie in two families of the [ref] battery, and this script
establishes that neither is a defect in either implementation: both are gates whose PREMISE is
false on a sub-locus of the validity domain.

  Mechanism 1 -- `gate1_CR` / `gate7_CR_tolerance` on the `D_na_SU2L` family.
      Placing VEVs only on SU(2)_L non-singlets leaves NO trilinear with all three legs VEV'd,
      so `W_Y = 0` EXACTLY while `dW_Y/dPhi != 0` (trilinears with two legs VEV'd survive in the
      gradient).  The Cauchy-Riemann gate is a RELATIVE test; at W = 0 its normalisation is 0/0.
      Same 0/0 shape Implementation B documented for `V_F` at P1.

  Mechanism 2 -- `gate4_moduli_dependence` on the `D_na_SU3h` family.
      [ref] requires |W| to respond to Im T.  50 of the 356 live trilinears carry ALL-CONSTANT
      dressing, so a configuration whose live rows are drawn only from those 50 has a `W_Y` that
      is EXACTLY T-independent -- by construction, not by accident.  [ref] then fires on a
      correct object.

Section 4 tests, and REFUTES, the natural hypothesis that contract v2 created this sub-locus by
turning 450 class-B Theta_0 slots into constants: the all-constant ROW set is the same 50 rows
under both contracts, because a row is all-constant only if none of its planes is class A, and
W4 does not touch the class assignment.  The failure is pre-existing and is exposed here only
because the [ref] battery is the first point set to place VEVs on SU(3)_hid non-singlets alone.
"""

import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "stage4_impl_A")))

from loaders import ModelData                                    # noqa: E402
from superpotential import ADSTerm, Superpotential, TermTable     # noqa: E402

KIND_CONST, KIND_TH0, KIND_THC = 0, 1, 2
sys.path.insert(0, HERE)
from gate5_hess_dump import select_points                          # noqa: E402


def main():
    pts = select_points()
    model = ModelData(adopted_rule="W4")
    table = TermTable(model.sp3)
    Wobj = Superpotential(table, s_ADS=0,
                          ads=ADSTerm(k4=1.0, c4=(0, 0, 0), M_s=1.0, mfrak=1e-3))
    legs, kinds = table.legs, table.kinds

    print("=" * 84)
    print("(1) THE DRESSING INVENTORY -- what contract v2 changed")
    print("=" * 84)
    cen = {k: int((kinds == k).sum()) for k in (KIND_CONST, KIND_TH0, KIND_THC)}
    print("  plane slots over the 356 live rows: const %d / Theta_0 %d / Theta_c %d"
          % (cen[KIND_CONST], cen[KIND_TH0], cen[KIND_THC]))
    all_const = (kinds == KIND_CONST).all(axis=1)
    print("  rows whose dressing is ALL-CONSTANT (T-independent Y_t) : %d / %d  (%.1f%%)"
          % (all_const.sum(), len(kinds), 100.0 * all_const.mean()))
    print("  (v1 constants 150, v2 constants 600 -- the 450 that moved are the class-B THETA_B1")
    print("  slots -- but see section 4: the ALL-CONSTANT ROW set did NOT move.)")

    print()
    print("=" * 84)
    print("(2) THE TWO FAILING FAMILIES -- measured")
    print("=" * 84)
    print("%-5s %-16s %-12s %-10s %-14s %-s"
          % ("pt", "family", "|W_Y|", "live rows", "all-const rows", "dlog|W|/dImT"))
    for i in range(len(pts["S"])):
        f = pts["family"][i]
        if not f.startswith("D_na_"):
            continue
        S, T, Phi = pts["S"][i], pts["T"][i], pts["Phi"][i]
        w = Wobj.W(S, T, Phi)
        nz = np.abs(Phi) > 0
        live = nz[legs[:, 0]] & nz[legs[:, 1]] & nz[legs[:, 2]]
        # response of |W| to a 1% change in Im T_1
        Tp = np.array(T, dtype=complex)
        Tp[0] += 0.01j * T[0].imag
        w2 = Wobj.W(S, Tp, Phi)
        resp = abs(abs(w2) - abs(w)) / abs(w) if abs(w) > 0 else float("nan")
        print("%-5d %-16s %-12.4e %-10d %-14d %.3e"
              % (i, f, abs(w), int(live.sum()), int((live & all_const).sum()), resp))

    print()
    print("=" * 84)
    print("(3) THE MECHANISMS, isolated")
    print("=" * 84)
    for fam_tag, idx in (("D_na_SU2L", [i for i in range(len(pts["S"]))
                                        if pts["family"][i] == "D_na_SU2L"]),
                         ("D_na_SU3h", [i for i in range(len(pts["S"]))
                                        if pts["family"][i] == "D_na_SU3h"]),
                         ("D_na_SU4h", [i for i in range(len(pts["S"]))
                                        if pts["family"][i] == "D_na_SU4h"])):
        ws, lives, consts = [], [], []
        for i in idx:
            S, T, Phi = pts["S"][i], pts["T"][i], pts["Phi"][i]
            nz = np.abs(Phi) > 0
            live = nz[legs[:, 0]] & nz[legs[:, 1]] & nz[legs[:, 2]]
            ws.append(abs(Wobj.W(S, T, Phi)))
            lives.append(int(live.sum()))
            consts.append(int((live & all_const).sum()))
        print("  %-12s : |W_Y| in [%.2e, %.2e]; live trilinears %s; all-const among them %s"
              % (fam_tag, min(ws), max(ws), lives, consts))
    print()
    print("  SU(2)_L : W_Y = 0 EXACTLY (no trilinear has all three legs among the VEV'd fields),")
    print("            while dW/dPhi != 0.  The CR gate is a RELATIVE test -> 0/0 -> false fire.")
    print("  SU(3)_h : W_Y != 0 but EVERY live trilinear is all-constant-dressed, so Y_t carries")
    print("            no T at all and |W| is EXACTLY Im-T-independent.  [ref] fires on a")
    print("            correct object.  (For whether W4 created this sub-locus, see section 4 --")
    print("            it did not.)")

    print()
    print("=" * 84)
    print("(4) DID v2 CREATE THE GATE-4 SUB-LOCUS?  -- the hypothesis, tested")
    print("=" * 84)
    # v1 dressing: class-B slots needing weight 1 carried Theta_0
    import json
    d = json.load(open(os.path.normpath(os.path.join(HERE, "..", "..", "..",
                                                     "operators", "sp3_vf_terms.json")),
                       encoding="utf-8"))
    k1 = []
    for t in d["terms"]:
        if not t["amplitude_status"].startswith("NONZERO"):
            continue
        r = [0, 0, 0]
        for p in t["planes"]:
            a = int(p["plane"]) - 1
            if p["dressing_class"][0] == "B":
                r[a] = KIND_TH0 if p["required_form_weight_beta_SUPERSEDED"] == "1" else KIND_CONST
            else:
                r[a] = {"CONST_1": KIND_CONST, "THETA_0": KIND_TH0,
                        "THETA_C": KIND_THC}[p["fixture_factor_kind"]]
        k1.append(r)
    k1 = np.array(k1)
    ac1 = (k1 == KIND_CONST).all(axis=1)
    print("  live rows with all-constant dressing:  v1 %d  ->  v2 %d"
          % (int(ac1.sum()), int(all_const.sum())))
    same = bool((ac1 == all_const).all())
    print("  the two sets are identical row by row : %s" % same)
    print()
    print("  ** THE OBVIOUS HYPOTHESIS IS FALSE, AND IS RECORDED AS FALSE. **")
    print("     It is natural to guess that W4 CREATED this sub-locus by turning 450 class-B")
    print("     Theta_0 slots into constants.  Measured, it did not: the all-constant row set is")
    print("     the SAME %d rows under both contracts." % int(all_const.sum()))
    print("     Reason: a row is all-constant only if none of its three planes is class A, and")
    print("     the class-A/B/C assignment is a property of the coupling's leg localisation,")
    print("     which W4 does not touch.  A row with a class-B plane that was Theta_0-dressed")
    print("     under v1 still has a class-A plane elsewhere in %d of the %d cases."
          % (int((~ac1).sum()), len(ac1)))
    print()
    print("  CORRECTED STATEMENT: this is a PRE-EXISTING gate-premise failure, present under")
    print("  contract v1 identically, and exposed here for the first time because no earlier")
    print("  point set -- neither twin's 15 configurations nor the sealed points -- ever placed")
    print("  VEVs on SU(3)_hid non-singlets ALONE.  The [ref] battery's NA-stressed families")
    print("  are what reach it.  It is a THIRD instance of the shape [H1] and AMB-8 exhibit:")
    print("  a gate whose premise is false on a sub-locus, rejecting admissible configurations.")


if __name__ == "__main__":
    main()
