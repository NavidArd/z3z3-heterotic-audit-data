"""Stage 5 -- assembles the report tables from the on-disk data, and performs the TWIN
comparison of the two classifications at the Stage-4 `1e-10` criterion.

Usage:  python numerics/code/stage5/stage5_tables.py
Writes  numerics/data/stage5/tables.json  and prints the tables.
"""
import os
import json
import collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA5 = os.path.normpath(os.path.join(HERE, "..", "..", "data", "stage5"))


def J(name):
    p = os.path.join(DATA5, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main():
    out = {}
    runs = J("search_B.json")
    print("=" * 100)
    print("SEARCH STATISTICS  (%d runs = %d starts x 2 box regimes)" % (len(runs), len(runs) // 2))
    ex = collections.Counter((r["box"], r["exit_reason"]) for r in runs)
    for k, v in sorted(ex.items()):
        print("   %-10s %-28s %4d" % (k[0], k[1], v))
    tab = []
    for box in ("boxD4", "boxEXT"):
        for tag in ("M_P", "M_s"):
            sub = [r for r in runs if r["box"] == box and r["tag"] == tag
                   and np.isfinite(r["V"])]
            if not sub:
                continue
            V = np.array([r["V"] for r in sub])
            gp = np.array([r["grad_proj_norm"] for r in sub])
            row = dict(box=box, kappa=tag, n=len(sub),
                       V_min=float(V.min()), V_med=float(np.median(V)), V_max=float(V.max()),
                       n_V_lt_1em12=int((V < 1e-12).sum()),
                       n_V_lt_1em16=int((V < 1e-16).sum()),
                       n_gp_lt_1em8=int((gp < 1e-8).sum()),
                       n_gp_lt_1em10=int((gp < 1e-10).sum()),
                       gp_med=float(np.median(gp)),
                       ImS_med=float(np.median([r["ImS"] for r in sub])),
                       maxPhi2_med=float(np.median([r["max_absPhi2"] for r in sub])),
                       n_negative_V=int((V < -1e-30).sum()),
                       n_D4_pass=int(sum(1 for r in sub if r["max_absPhi2"] < 1e-2)))
            tab.append(row)
            print("   %-7s %-4s n=%3d  V: [%.2e.. %.2e] med %.2e | V<1e-12: %3d | "
                  "gp<1e-8: %3d | V<0: %d | D4 ok: %3d | med ImS %.2f, med max|Phi|^2 %.2e" %
                  (box, tag, row["n"], row["V_min"], row["V_max"], row["V_med"],
                   row["n_V_lt_1em12"], row["n_gp_lt_1em8"], row["n_negative_V"],
                   row["n_D4_pass"], row["ImS_med"], row["maxPhi2_med"]))
    out["search"] = tab
    out["exit_reasons"] = {"%s|%s" % k: v for k, v in ex.items()}
    byk = collections.defaultdict(list)
    for r in runs:
        if np.isfinite(r["V"]):
            byk[(r["box"], r["kind"])].append(r["V"])
    print("\n   by stratum (fraction reaching V < 1e-12):")
    strat = {}
    for k, v in sorted(byk.items()):
        f = float(np.mean(np.array(v) < 1e-12))
        strat["%s|%s" % k] = dict(n=len(v), frac_V_lt_1em12=f, V_min=float(min(v)))
        print("      %-8s %-18s n=%3d  frac %.2f   V_min %.2e" % (k[0], k[1], len(v), f, min(v)))
    out["strata"] = strat

    # ---------------- refined loci ----------------
    loci = J("loci_meta.json")
    if loci:
        print("\n" + "=" * 100)
        print("REFINED LOCI (%d)" % len(loci))
        print("   %-44s %10s %10s %9s %9s %8s %6s %5s" %
              ("tag", "V", "|grad|_can", "max|dW|", "maxD", "max|Phi|^2", "null", "D4"))
        for o in loci:
            print("   %-44s %10.2e %10.2e %9.2e %9.2e %8.2e %6d %5s" %
                  (o["tag"][:44], o["V"], o["grad_can"], o["max_dW_matter"],
                   o["maxD_abelian"], o["max_absPhi2"], o["jac_nullity"], o["D4_pass"]))
        out["loci"] = loci

    # ---------------- twin comparison ----------------
    A, B = J("classify_A_loci.json"), J("classify_B_loci.json")
    if A and B:
        print("\n" + "=" * 100)
        print("TWIN COMPARISON OF THE CLASSIFICATION  (criterion 1e-10 relative)")
        # NOTE ON NORMALISATION.  At a supersymmetric locus V and every gradient component ARE
        # double-precision zero (1e-38... 1e-44).  A RELATIVE comparison of two machine zeros is
        # meaningless -- it returns O(1) by construction and says nothing.  Quantities that vanish
        # at the locus are therefore compared ABSOLUTELY and, where a scale exists, against the
        # spectral radius lambda_max of the same point.  Quantities that do NOT vanish (the
        # spectrum, lambda_max, the moduli curvatures) are compared relatively as usual.
        worst = {}
        rows = []
        for a, b in zip(A, B):
            assert a["tag"] == b["tag"]
            lam = max(abs(a["hess"]["lam_max"]), 1e-300)
            row = dict(tag=a["tag"])
            for k in ("V", "V_F", "V_D"):
                d = abs(a[k] - b[k])
                row[k + "_abs"] = d
                worst[k + "_abs"] = max(worst.get(k + "_abs", 0.0), d)
                worst[k + "_over_lam_max"] = max(worst.get(k + "_over_lam_max", 0.0), d / lam)
            for k in ("grad_real_norm", "grad_can", "grad_S", "grad_Phi_max"):
                d = abs(a[k] - b[k])
                row[k + "_abs"] = d
                worst[k + "_abs"] = max(worst.get(k + "_abs", 0.0), d)
            d = abs(a["hess"]["lam_min"] - b["hess"]["lam_min"])
            worst["lam_min_abs"] = max(worst.get("lam_min_abs", 0.0), d)
            d = abs(a["hess"]["lam_max"] - b["hess"]["lam_max"]) / lam
            worst["lam_max"] = max(worst.get("lam_max", 0.0), d)
            sa = np.array(a["hess"]["spectrum_head"] + a["hess"]["spectrum_tail"])
            sb = np.array(b["hess"]["spectrum_head"] + b["hess"]["spectrum_tail"])
            sc = lam
            row["spectrum"] = float(np.max(np.abs(sa - sb)) / sc)
            worst["spectrum"] = max(worst.get("spectrum", 0.0), row["spectrum"])
            row["census_equal"] = a["hess"]["census"] == b["hess"]["census"]
            ma = np.array(a["moduli"]["moduli_curvatures"])
            mb = np.array(b["moduli"]["moduli_curvatures"])
            row["moduli_curv"] = float(np.max(np.abs(ma - mb)) /
                                       max(float(np.max(np.abs(ma))), 1e-300))
            worst["moduli_curv"] = max(worst.get("moduli_curv", 0.0), row["moduli_curv"])
            rows.append(row)
        for k, v in sorted(worst.items(), key=lambda t: -t[1]):
            print("   %-22s worst deviation  %.3e   %s" %
                  (k, v, "PASS" if v < 1e-10 else "**FAIL**"))
        print("   census identical on all loci: %s" % all(r["census_equal"] for r in rows))
        out["twin"] = dict(worst=worst, rows=rows,
                           all_pass=bool(all(v < 1e-10 for v in worst.values())),
                           census_identical=bool(all(r["census_equal"] for r in rows)))

        print("\n   PER-LOCUS CLASSIFICATION (implementation A numbers; B agrees to the above)")
        print("   %-40s %9s %9s %6s %6s %6s %10s %10s" %
              ("tag", "V", "|g|_can", "neg", "zero", "pos", "phys_min", "mod_max"))
        for a in A:
            h = a["hess"]
            print("   %-40s %9.2e %9.2e %6d %6d %6d %10.2e %10.2e" %
                  (a["tag"][:40], a["V"], a["grad_can"], h["census"]["neg"],
                   h["census"]["zero"], h["census"]["pos"],
                   h.get("physical", {}).get("min", float("nan")),
                   a["moduli"]["max_abs"]))
        out["classification_A"] = A
        out["classification_B"] = B

    fl = J("flatness.json")
    if fl:
        print("\n" + "=" * 100)
        print("MODULI FLATNESS")
        for rec in fl["loci"]:
            c = rec["cone_ImS"]
            print("   %s  kscale=%.3e" % (rec["key"], rec["kscale"]))
            print("      Hessian null space: %d  (gauge %d, physical %d); |lam|_null <= %.2e; "
                  "smallest non-null %.3e" %
                  (rec["n_null"], rec["n_gauge_independent"], rec["n_physical_null"],
                   rec["lam_null_max_abs"], rec["lam_smallest_nonnull"]))
            print("      exact cone scan over Im S in [0.60, 6.00], 24 points: "
                  "V in [%.2e, %.2e]; |grad|_can <= %.2e; D4 passes %d/24" %
                  (min(x["V"] for x in c), max(x["V"] for x in c),
                   max(x["grad_can"] for x in c), sum(x["D4_pass"] for x in c)))
            ok = [x["ImS"] for x in c if x["D4_pass"]]
            if ok and len(ok) < 24:
                print("      D4 holds for Im S >= %.2f (max |Phi|^2 falls as 1/Im S)" % min(ok))
            print("      Re S axion scan: V in [%.2e, %.2e]" %
                  (min(x["V"] for x in rec["axion_ReS"]),
                   max(x["V"] for x in rec["axion_ReS"])))
            print("      finite displacement, stiff mode:", rec["contrast_stiff_mode"])
            if rec["null_displacement"]:
                vs = [v for r in rec["null_displacement"] for k, v in r.items()
                      if k.startswith("V_eps") and v is not None]
                print("      finite displacement along %d physical null modes, eps up to 1e-2: "
                      "V in [%.2e, %.2e]" % (len(rec["null_displacement"]), min(vs), max(vs)))
        out["flatness"] = fl

    sad = J("saddle.json")
    if sad:
        print("\n" + "=" * 100)
        gg = [r["grad_norm"] for r in sad if r.get("grad_norm") is not None]
        VV = [r["V"] for r in sad if r.get("V") is not None]
        print("SADDLE SWEEP: %d starts; |grad V| min %.3e median %.3e; "
              "with |grad| < 1e-8: %d; of those V < 1e-12: %d; V range [%.2e, %.2e]" %
              (len(sad), min(gg), float(np.median(gg)), sum(1 for v in gg if v < 1e-8),
               sum(1 for r in sad if r.get("grad_norm", 1) < 1e-8 and r.get("V", 1) < 1e-12),
               min(VV), max(VV)))
        big = [r for r in sad if r.get("grad_norm", 1) < 1e-8 and r.get("V", 0) > 1e-12]
        print("   stationary candidates with V > 1e-12 (i.e. NOT the supersymmetric locus): %d" %
              len(big))
        for r in big[:10]:
            print("      i=%d V=%.3e |grad|=%.2e ImS=%.3f max|Phi|^2=%.2e" %
                  (r["i"], r["V"], r["grad_norm"], r["ImS"], r["max_absPhi2"]))
        out["saddle"] = sad

    with open(os.path.join(DATA5, "tables.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("\nwrote tables.json")


if __name__ == "__main__":
    main()
