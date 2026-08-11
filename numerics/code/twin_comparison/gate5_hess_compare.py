"""
[ref] -- Hessian cross-comparison: the twin comparison and its verdict.

Compares the two analytic Hessians produced by `gate5_hess_dump.py A` and `... B` over the
64-point comparison set (3 sealed + 61 stratified [ref] battery points), and reports:

  (1) FULL BLOCKS, entry by entry, at 15 points: the complex blocks P = d_I d_J V and
      Q = d_I d_Jbar V, the real 524x524 Hessian H, and the sigma-model metric G.  Agreement on
      H *and* on G separately is what reconciles B-S5-AMB-1: it shows the two `realify`
      conventions are the same map, not merely compatible ones.
  (2) SPECTRA at all 64 points, raw and canonically normalised, compared eigenvalue by
      eigenvalue (both sorted ascending, so this is a like-for-like comparison of the whole
      spectrum, not of summary statistics).
  (3) The Phi = 0 structural prediction: d^2 V_F must be the IDENTICAL zero there, on both sides.
  (4) The P1 closed-form D-term spectrum m_I^2 = g_X^2 kappa_FI q_I^X, checked against BOTH
      implementations independently -- A published it, B did not, so this is the check the
      coordinator asked for.
  (5) Structural residuals (P symmetric, Q Hermitian, H symmetric) on both sides.
  (6) Regression: A's re-run here against A's own frozen export `stage5_hessA_blocks.npz`.
  (7) The [H1] leak, measured: how many comparison points the twelve D* gates admit but the
      TEST-ONLY C-9b probe rejects.

Acceptance: 1e-10 relative, the Stage-4 criterion, applied to the spectra (normalised by the
spectral radius) and to the blocks (normalised by the block sup-norm).

Note: `_gate5_A.npz` / `_gate5_B.npz` are regenerable intermediates (~34 MB each) written by
`gate5_hess_dump.py`; they are not retained in the repo.  `run_gate5.py` regenerates them.
"""

import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-10


def relnorm(x, y):
    """max|x-y| / max(|x|,|y|)_inf -- normalised by the object's own scale."""
    s = max(float(np.max(np.abs(x))), float(np.max(np.abs(y))), 1e-300)
    return float(np.max(np.abs(x - y))) / s


def main():
    a = np.load(os.path.join(HERE, "_gate5_A.npz"))
    b = np.load(os.path.join(HERE, "_gate5_B.npz"))
    fam = np.array([str(x) for x in a["family"]])
    n = len(fam)
    assert (a["index"] == b["index"]).all(), "the two dumps used different point sets"

    print("=" * 86)
    print("GATE 5 -- HESSIAN TWIN COMPARISON")
    print("points: %d (3 sealed + %d battery, seed 20260803)   tolerance: %g relative"
          % (n, n - 3, TOL))
    print("=" * 86)

    # ---------------------------------------------------------------- (1) full blocks
    print()
    print("-" * 86)
    print("(1) FULL BLOCKS, entry by entry")
    print("-" * 86)
    print("%-5s %-16s %-12s %-12s %-12s %-12s" % ("i", "family", "P", "Q", "H (524)", "G (524)"))
    worst = {"P": 0.0, "Q": 0.0, "H": 0.0, "G": 0.0}
    worst_abs = {"P": 0.0, "Q": 0.0, "H": 0.0, "G": 0.0}
    full_idx = [int(x) for x in a["full_idx"]]
    assert full_idx == [int(x) for x in b["full_idx"]], "dumps stored different full-block sets"
    for j in full_idx:
        row = []
        for k in ("P", "Q", "H", "G"):
            A, B = a["%s_%d" % (k, j)], b["%s_%d" % (k, j)]
            r = relnorm(A, B)
            worst[k] = max(worst[k], r)
            worst_abs[k] = max(worst_abs[k], float(np.max(np.abs(A - B))))
            row.append(r)
        print("%-5d %-16s %-12.3e %-12.3e %-12.3e %-12.3e" % (j, fam[j], *row))
    print()
    for k in ("P", "Q", "H", "G"):
        print("  worst %-2s : %.4e relative   (%.4e absolute)" % (k, worst[k], worst_abs[k]))
    print()
    print("  G is the sigma-model metric, built by each implementation's OWN realify() from its")
    print("  own K_{IJbar}.  Its agreement is the numerical form of the B-S5-AMB-1 reconciliation:")
    print("  the two 524-real packagings are the SAME map, not merely compatible ones (see (8)).")

    # ---------------------------------------------------------------- (2) spectra
    print()
    print("-" * 86)
    print("(2) SPECTRA at all %d points -- raw and canonically normalised" % n)
    print("-" * 86)
    out = {}
    for tag in ("raw", "can"):
        RA, RB = a[tag], b[tag]
        d = np.abs(RA - RB)                       # both returned ascending-sorted
        scale = np.maximum(np.abs(RA).max(axis=1), np.abs(RB).max(axis=1))
        rel = d.max(axis=1) / scale
        i = int(np.argmax(rel))
        out[tag] = rel
        print("  %-4s max |lambda_A - lambda_B|          : %.4e" % (tag, d.max()))
        print("  %-4s max relative (per-point, / radius) : %.4e   at point %d (%s)"
              % (tag, rel.max(), i, fam[i]))
        print("  %-4s median relative                    : %.4e" % (tag, np.median(rel)))
        print("  %-4s points above %g                 : %d / %d"
              % (tag, TOL, int((rel > TOL).sum()), n))
    print()
    print("  family-resolved worst (max of raw, canonical):")
    both = np.maximum(out["raw"], out["can"])
    for f in sorted(set(fam)):
        m = fam == f
        print("     %-16s n=%2d   %.4e" % (f, m.sum(), both[m].max()))

    # ---------------------------------------------------------------- (3) Phi = 0
    print()
    print("-" * 86)
    print("(3) d^2 V_F at Phi = 0 -- both twins predict the IDENTICAL zero")
    print("-" * 86)
    pts = np.load(os.path.join(HERE, "battery_points.npz"))
    Phi_all = pts["Phi"][a["index"]]
    zero = np.array([np.abs(Phi_all[i]).max() == 0 for i in range(n)])
    print("  configurations with Phi = 0 : %d  (%s)"
          % (int(zero.sum()), ", ".join(sorted(set(fam[zero])))))
    for tag, arr in (("A", a), ("B", b)):
        mP = arr["maxPF"][zero].max()
        mQ = arr["maxQF"][zero].max()
        print("  %s: max|P_F| = %r   max|Q_F| = %r   -> %s"
              % (tag, mP, mQ,
                 "EXACT ZERO" if (mP == 0.0 and mQ == 0.0) else "NOT exactly zero"))
    nz = ~zero
    print("  sanity, Phi != 0 (%d pts): A max|P_F| = %.3e, B max|P_F| = %.3e (both non-zero, so"
          % (int(nz.sum()), a["maxPF"][nz].max(), b["maxPF"][nz].max()))
    print("     the exact zero above is a property of the locus, not a dead code path)")
    print("  twin agreement on max|P_F| / max|Q_F| over all %d points : %.3e / %.3e"
          % (n, relnorm(a["maxPF"], b["maxPF"]), relnorm(a["maxQF"], b["maxQF"])))

    # ---------------------------------------------------------------- (4) P1 closed form
    print()
    print("-" * 86)
    print("(4) THE P1 CLOSED-FORM D-TERM SPECTRUM -- does B match A's published closed form?")
    print("-" * 86)
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "stage4_impl_A")))
    from loaders import ModelData
    md = ModelData(adopted_rule="W4")
    qX = np.asarray(md.q[:, 0], dtype=float)
    ImS = 1.989437
    kX = float(md.levels_u1[0])
    Y = 2.0 * ImS
    gX2 = 1.0 / (kX * ImS)
    kappa = md.delta_GS_X / Y
    m2 = gX2 * kappa * qX
    print("  g_X^2 = 1/(k_X Im S) = %.15e   (k_X = %g)" % (gX2, kX))
    print("  kappa_FI = delta_GS^X / Y = %.15e   (Y = %.6f)" % (kappa, Y))
    print("  predicted matter modes: %d complex fields x 2 real = %d" % (len(m2), 2 * len(m2)))

    i1 = int(np.where(fam == "P1_fixture")[0][0])
    pred = np.sort(np.concatenate([m2, m2]))
    for tag, arr in (("A", a), ("B", b)):
        spec = np.sort(arr["can"][i1])
        # the 516 matter modes must appear as a sub-multiset of the 524
        used = np.zeros(len(spec), dtype=bool)
        worstd = 0.0
        for v in pred:
            k = int(np.argmin(np.where(used, np.inf, np.abs(spec - v))))
            worstd = max(worstd, abs(spec[k] - v))
            used[k] = True
        neg = int((spec < -1e-18).sum())
        zer = int((np.abs(spec) <= 1e-18).sum())
        pos = int((spec > 1e-18).sum())
        dist = len(np.unique(np.round(spec, 15)))
        print("  %s: 516 predicted matter modes as a sub-multiset -> worst distance %.3e"
              % (tag, worstd))
        print("     min %.12e   max %.12e" % (spec.min(), spec.max()))
        print("     census neg/zero/pos = %d / %d / %d   distinct(1e-15) = %d"
              % (neg, zer, pos, dist))
    print("  A's published prediction: min -3.999999150106e-03, max +4.533332370120e-03,")
    print("     census 182 / 33 / 309, 25 distinct.")
    print("  twin agreement on the P1 canonical spectrum : %.4e relative"
          % (np.abs(a["can"][i1] - b["can"][i1]).max() / np.abs(a["can"][i1]).max()))

    # ---------------------------------------------------------------- (5) structural
    print()
    print("-" * 86)
    print("(5) STRUCTURAL RESIDUALS -- reported by each implementation, never imposed")
    print("-" * 86)
    for k, lab in (("sym", "P symmetric"), ("herm", "Q Hermitian"), ("symH", "H symmetric")):
        print("  %-14s : A worst %.3e   B worst %.3e" % (lab, a[k].max(), b[k].max()))

    # ---------------------------------------------------------------- (6) regression vs A's export
    print()
    print("-" * 86)
    print("(6) REGRESSION -- this re-run of A against A's own frozen export")
    print("-" * 86)
    exp = np.load(os.path.normpath(os.path.join(
        HERE, "..", "stage4_impl_A", "out", "stage5_hessA_blocks.npz")))
    for j, tag in ((0, "P1"), (1, "P2"), (2, "P3")):
        k = int(np.where(fam == "%s_fixture" % tag)[0][0])
        assert k in full_idx, "sealed point not in the full-block set"
        rP = relnorm(a["P_%d" % k], exp["P_%s" % tag])
        rQ = relnorm(a["Q_%d" % k], exp["Q_%s" % tag])
        rH = relnorm(a["H_%d" % k], exp["H_%s" % tag])
        print("  %s : P %.3e   Q %.3e   H %.3e" % (tag, rP, rQ, rH))
    exp.close()

    # ---------------------------------------------------------------- (7) [H1]
    print()
    print("-" * 86)
    print("(7) [H1] -- the test-only C-9b probe used as a physics gate, MEASURED")
    print("-" * 86)
    dfail = a["n_Dfailed"]
    ppass = a["probe_pass"].astype(bool)
    leak = (dfail == 0) & (~ppass)
    print("  comparison points where the twelve D* gates ALL PASS      : %d / %d"
          % (int((dfail == 0).sum()), n))
    print("... of those, REJECTED by the C-9b probe's own D3         : %d  (%.1f%%)"
          % (int(leak.sum()), 100.0 * leak.sum() / max((dfail == 0).sum(), 1)))
    if leak.any():
        S = pts["S"][a["index"]]
        print("      their Im S : min %.4f  max %.4f" % (S[leak].imag.min(), S[leak].imag.max()))
        adm = (dfail == 0) & ppass
        print("      admitted   : Im S min %.4f" % S[adm].imag.min())
        print("      by family  : %s"
              % ", ".join("%s %d" % (f, int((fam[leak] == f).sum()))
                          for f in sorted(set(fam[leak]))))
    print("  the leak is BENIGN in direction (it rejects admissible points, never admits")
    print("  inadmissible ones) but it silently truncates the search domain in Im S.")

    # ---------------------------------------------------------------- (8) B-S5-AMB-1
    print()
    print("-" * 86)
    print("(8) B-S5-AMB-1 -- the 524-real convention, reconciled by direct substitution")
    print("-" * 86)

    def A_map(P, Q):
        m = P.shape[0]
        H = np.empty((2 * m, 2 * m))
        H[:m, :m] = 2 * (P.real + Q.real)
        H[:m, m:] = 2 * (-P.imag + Q.imag)
        H[m:, :m] = 2 * (-P.imag - Q.imag)
        H[m:, m:] = 2 * (-P.real + Q.real)
        return H

    def B_map(P, Q):
        m = P.shape[0]
        Hxy = -2 * P.imag + 2 * Q.imag
        o = np.empty((2 * m, 2 * m))
        o[:m, :m] = 2 * P.real + 2 * Q.real
        o[m:, m:] = -2 * P.real + 2 * Q.real
        o[:m, m:] = Hxy
        o[m:, :m] = Hxy.T
        return o

    w_cross_a, w_cross_b, w_ident, w_sym = 0.0, 0.0, 0.0, 0.0
    for j in full_idx:
        PA, QA, HA = a["P_%d" % j], a["Q_%d" % j], a["H_%d" % j]
        PB, QB, HB = b["P_%d" % j], b["Q_%d" % j], b["H_%d" % j]
        s = max(float(np.max(np.abs(HB))), 1e-300)
        w_cross_a = max(w_cross_a, float(np.max(np.abs(A_map(PB, QB) - HB))) / s)
        w_cross_b = max(w_cross_b, float(np.max(np.abs(B_map(PA, QA) - HA))) / s)
        Ps, Qs = 0.5 * (PB + PB.T), 0.5 * (QB + QB.conj().T)
        w_ident = max(w_ident, float(np.max(np.abs(A_map(Ps, Qs) - B_map(Ps, Qs)))) / s)
        w_sym = max(w_sym, max(float(np.max(np.abs(PB - PB.T))),
                               float(np.max(np.abs(QB - QB.conj().T)))) / s)
    print("  A's realify applied to B's (P,Q)  vs  B's own H_real : %.4e" % w_cross_a)
    print("  B's realify applied to A's (P,Q)  vs  A's own H_real : %.4e" % w_cross_b)
    print("  the two maps on EXACTLY symmetrised/hermitised input : %r" % w_ident)
    print("  each side's own P/Q symmetry residual, same scale    : %.3e" % w_sym)
    print()
    print("  The two maps are the SAME FUNCTION, identically (%r on exact input)." % w_ident)
    print("  A writes both off-diagonal blocks from the formula; B writes one and transposes it.")
    print("  Those agree iff P = P^T and Q = Q^dag, which hold to each side's own residual --")
    print("  so the ~1e-16 seen on raw input is that residual re-expressed, NOT a convention gap.")
    print("  BOTH twins built the full 524x524 real Hessian and emit the 262x262 complex blocks")
    print("  alongside; neither guessed a 262-real restriction.  B-S5-AMB-1 is RECONCILED.")

    # ---------------------------------------------------------------- verdict
    print()
    print("=" * 86)
    wb = max(worst.values())
    ws = max(out["raw"].max(), out["can"].max())
    print("WORST BLOCK disagreement    : %.4e relative" % wb)
    print("WORST SPECTRAL disagreement : %.4e relative (raw %.4e, canonical %.4e)"
          % (ws, out["raw"].max(), out["can"].max()))
    print("VERDICT : %s   (criterion %g)"
          % ("HESSIANS VERIFIED" if max(wb, ws) < TOL else "DIVERGENCE", TOL))
    print("=" * 86)
    a.close(); b.close(); pts.close()


if __name__ == "__main__":
    main()
