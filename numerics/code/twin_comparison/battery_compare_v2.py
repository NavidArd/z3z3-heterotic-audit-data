"""
[ref] random-point battery -- comparison and verdict.

Compares Implementation A's and Implementation B's outputs at all battery points
(`battery_A_v2.npz` vs `battery_B_v2.npz`), scalar by scalar and gradient component by
gradient component, and reports:

  * max relative deviation per quantity, overall and family-resolved,
  * the worst point for each quantity, with its family and U12 arrangement,
  * every point where any gated quantity deviates by more than 1e-10 relative,
  * a gradient comparison normalised BOTH component-wise (guarded) and by the
    gradient's own sup-norm (the meaningful measure when a component is many
    orders below the norm),
  * the D-term breakdown (8 abelian D_a and the 4 non-abelian |D_A| norms) --
    this is the block the flagged NA D-term convention lives in.

Acceptance: 1e-10 relative on every gated quantity (SP-3 section 10.2).
"""

import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-10

SCALARS = ["K", "eK", "G", "V_F", "V_D", "V", "min_eig", "C1a", "C1T", "C1c",
           "reading_b", "kappa_FI", "Y", "sigma", "VF_at_W1", "W"]
GATED = ["K", "eK", "G", "V_F", "V_D", "V", "min_eig", "C1a", "C1T", "W"]


def reldev(a, b):
    """Relative deviation, guarded: |a-b| / max(|a|,|b|), and 0 where both vanish."""
    num = np.abs(a - b)
    den = np.maximum(np.abs(a), np.abs(b))
    out = np.zeros_like(num, dtype=float)
    m = den > 0
    out[m] = num[m] / den[m]
    return out


def main():
    pts = np.load(os.path.join(HERE, "battery_points.npz"))
    A = np.load(os.path.join(HERE, "battery_A_v2.npz"))
    B = np.load(os.path.join(HERE, "battery_B_v2.npz"))
    fam = np.array([str(x) for x in pts["family"]])
    u12 = np.array([str(x) for x in pts["u12"]])
    n = len(fam)

    print("=" * 84)
    print("GATE 4 v2 ACCEPTANCE -- RANDOM-POINT BATTERY, twin comparison (contract v2, W4)")
    print("points: %d   seed: 20260803   tolerance: %g relative" % (n, TOL))
    print("=" * 84)

    print()
    print("%-12s %-14s %-14s %-9s %-22s" %
          ("quantity", "max rel dev", "max abs dev", "worst i", "family / U12"))
    print("-" * 84)
    worst_overall = 0.0
    per_q = {}
    for q in SCALARS:
        a, b = A[q], B[q]
        r = reldev(a, b)
        i = int(np.argmax(r))
        per_q[q] = r
        gated = " (gated)" if q in GATED else ""
        print("%-12s %-14.4e %-14.4e %-9d %-22s%s"
              % (q, r.max(), np.abs(a - b).max(), i, fam[i] + " / " + u12[i], gated))
        if q in GATED:
            worst_overall = max(worst_overall, r.max())

    # ---- gradients
    print()
    print("-" * 84)
    print("GRADIENTS (262 holomorphic components per point)")
    print("-" * 84)
    grad_stats = {}
    for name in ("grad_VF", "grad_V"):
        ga, gb = A[name], B[name]
        d = np.abs(ga - gb)
        # (i) normalised by the gradient's own sup-norm at that point -- the meaningful measure
        norm = np.maximum(np.abs(ga).max(axis=1), np.abs(gb).max(axis=1))
        rel_norm = d.max(axis=1) / np.where(norm > 0, norm, 1.0)
        # (ii) component-wise guarded relative
        den = np.maximum(np.abs(ga), np.abs(gb))
        relc = np.zeros_like(d)
        m = den > 0
        relc[m] = d[m] / den[m]
        i = int(np.argmax(rel_norm))
        j = int(np.argmax(relc.max(axis=1)))
        print("  %-9s max |dg| / ||g||_inf      : %.4e   at point %d (%s / %s)"
              % (name, rel_norm.max(), i, fam[i], u12[i]))
        print("  %-9s max componentwise rel dev : %.4e   at point %d (%s / %s)"
              % (name, relc.max(), j, fam[j], u12[j]))
        print("  %-9s max abs |dg|              : %.4e" % (name, d.max()))
        print("  %-9s median |dg| / ||g||_inf   : %.4e" % (name, np.median(rel_norm)))
        grad_stats[name] = rel_norm
        worst_overall = max(worst_overall, rel_norm.max())

    # ---- D-term breakdown
    print()
    print("-" * 84)
    print("D-TERM BREAKDOWN  (the block hosting the flagged non-abelian convention)")
    print("-" * 84)
    rd_ab = reldev(A["Dab"], B["Dab"])
    rd_na = reldev(A["Dna_norm"], B["Dna_norm"])
    print("  abelian D_a (8)          : max rel dev %.4e   max abs dev %.4e"
          % (rd_ab.max(), np.abs(A["Dab"] - B["Dab"]).max()))
    print("  non-abelian ||D_A|| (4)  : max rel dev %.4e   max abs dev %.4e"
          % (rd_na.max(), np.abs(A["Dna_norm"] - B["Dna_norm"]).max()))
    na_names = ["SU(4)_hid", "SU(3)_hid", "SU(3)_c", "SU(2)_L"]
    for k, nm in enumerate(na_names):
        col = A["Dna_norm"][:, k]
        print("     %-11s max ||D_A|| over battery = %.6e   (max rel dev %.4e)"
              % (nm, np.abs(col).max(), rd_na[:, k].max()))
    dfam = np.array([f.startswith("D_na_") for f in fam])
    print("  on the %d NA-stressed points: max ||D_A|| = %.6e, max rel dev = %.4e"
          % (dfam.sum(), np.abs(A["Dna_norm"][dfam]).max(), rd_na[dfam].max()))
    csing = fam == "C_singlet_only"
    print("  on the %d singlet-only points: max ||D_A|| = %.6e  (must be 0 under any"
          " highest-weight-type convention)" % (csing.sum(), np.abs(A["Dna_norm"][csing]).max()))

    # ---- family-resolved worst gated deviation
    print()
    print("-" * 84)
    print("FAMILY-RESOLVED worst GATED relative deviation")
    print("-" * 84)
    print("%-16s %5s  %-14s %s" % ("family", "n", "worst gated", "which"))
    for f in sorted(set(fam)):
        m = fam == f
        best, bq = 0.0, ""
        for q in GATED:
            v = per_q[q][m].max()
            if v > best:
                best, bq = v, q
        for name in ("grad_VF", "grad_V"):
            v = grad_stats[name][m].max()
            if v > best:
                best, bq = v, name
        print("%-16s %5d  %-14.4e %s" % (f, m.sum(), best, bq))

    # ---- points beyond tolerance
    print()
    print("-" * 84)
    bad = np.zeros(n, dtype=bool)
    for q in GATED:
        bad |= per_q[q] > TOL
    for name in ("grad_VF", "grad_V"):
        bad |= grad_stats[name] > TOL
    print("POINTS WITH ANY GATED DEVIATION > %g : %d" % (TOL, int(bad.sum())))
    for i in np.where(bad)[0]:
        det = ", ".join("%s=%.3e" % (q, per_q[q][i]) for q in GATED if per_q[q][i] > TOL)
        det += " " + ", ".join("%s=%.3e" % (nm, grad_stats[nm][i])
                               for nm in ("grad_VF", "grad_V") if grad_stats[nm][i] > TOL)
        print("   point %3d  %-16s %-5s : %s" % (i, fam[i], u12[i], det))

    print()
    print("=" * 84)
    print("BATTERY VERDICT : %s   (worst gated relative deviation %.4e vs %g)"
          % ("PASS" if worst_overall < TOL else "FAIL", worst_overall, TOL))
    print("=" * 84)


if __name__ == "__main__":
    main()
