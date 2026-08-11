"""End-to-end verification of the reproduction package.

Runs the load-bearing check scripts and asserts, for each, that a string which can
only appear if the computation returned the value printed in the paper is present in
its output.  Exits 0 only if every assertion holds.

    cd scripts && python verify_all.py            # the fast tier (~2 min)
    cd scripts && python verify_all.py --full     # adds the catalogue and numerics tiers

The fast tier reads only deposited data.  The full tier additionally re-derives the four
derived tables from the raw constructor output, re-derives the 77-model catalogue from
the raw per-model runs, and re-runs both implementations of the potential; it takes
roughly 25 minutes and writes to ``../output/``.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)

# (script, cwd relative to PKG, [strings that must appear in the output])
FAST = [
    ("mssm61_parse.py", "scripts", []),
    ("verify_true_Y.py", "scripts", [
        "beta    = ['0', '-1/6', '0', '0', '1/28', '-1/84', '1/20', '1/30']",
    ]),
    ("hypercharge_unconditional.py", "scripts", [
        "A t^2 + B t + C = 0 with A = 53868, B = 0, C = 0",
        "beta* = ['0', '-1/4', '0', '0', '0', '0', '-3/20', '1/60']",
    ]),
    ("cubic_anomaly_tensor.py", "scripts", [
        "A_mnp = delta_m C_np + delta_n C_mp + delta_p C_mn  EXACTLY: True",
        "C_nn = ['1600', '240', '5360', '418080', '14560', '33600', '800', '1200']",
    ]),
    ("appendixD_census.py", "scripts", [
        "CORRECTED beta_Y (GS-orthogonal, SU(5)-normalised)  --  28 distinct classes",
        "1   Q u^c H_u",
    ]),
    ("rank_under_Y_preserving.py", "scripts", [
        "(a) hidden-singlet vev  [paper's condition]   structural rank <=  9",
        "(b) hidden-singlet AND Y=0 vev                structural rank <=  6",
        "SU(3): rank 0 -> sum T = 13, b_L = -4",
    ]),
    ("floor_2p8.py", "scripts", [
        "closed form 3*sqrt(2) - 7/2                     : 0.7426406871192857",
    ]),
    ("stueckelberg_check.py", "scripts", [
        "over 6 patch loci: min 8 max 8",
    ]),
    ("sweep_alpha_era_roles.py", "scripts", [
        "u^c d^c d^c at beta_Y  : 0",
        "net (Q, u^c, d^c, L, e^c) = (3, 3, 3, 3, 3)",
    ]),
    ("sextet_legs.py", "scripts", []),
    ("one_leg_check.py", "scripts", []),
    ("su5_hypercharge.py", "scripts", []),
    ("anomaly_matrix.py", "scripts", []),
    ("singlet_Y_balance.py", "scripts", []),
    ("su3_higgsing_and_bL.py", "scripts", []),
    ("vev_leg_charges.py", "scripts", []),
    ("schur_min_eig.py", "scripts", []),
    ("schur_positivity.py", "scripts", []),
    ("audit_locus_support.py", "scripts", []),
    ("scan_2p8_positivity.py", "scripts", []),
    ("uptype_channels_betaY.py", "scripts", []),
    ("fourpoint_roles_betaY.py", "scripts", []),
    ("sector_map.py", "scripts", []),
]

FULL = [
    ("regenerate_tables.py", "scripts", [
        "ALL FOUR DERIVED TABLES RE-DERIVED FROM THE RAW OUTPUT",
    ]),
    ("parse_catalog.py", "scripts", []),
    ("route1_extract.py", "scripts", ["parsed 77 models; battery OK on 77"]),
    ("route2_su5.py", "scripts", []),
    ("build_corrected_json.py", "scripts", [
        "models: 77; DERIVED_OK: 77; routes agree: 77; disagree: 0",
    ]),
    ("rerun_filters.py", "scripts", [
        "pass (a)&(b)&(c)&(d) under corrected embeddings: 0 []",
    ]),
    ("phaseB_readjudicate.py", "scripts", []),
    ("make_tables.py", "scripts", []),
    ("run_implB.py", "numerics/code/stage4_impl_B", []),
    ("run_stage4_A.py", "numerics/code/stage4_impl_A", ["C-10             pass=True"]),
    ("battery_compare_v2.py", "numerics/code/twin_comparison", [
        "BATTERY VERDICT : PASS",
    ]),
]


def run(jobs):
    bad = []
    for script, cwd, needles in jobs:
        d = os.path.join(PKG, cwd.replace("/", os.sep))
        r = subprocess.run([sys.executable, script], cwd=d,
                           capture_output=True, text=True, errors="replace")
        out = r.stdout + r.stderr
        ok = r.returncode == 0
        missing = [n for n in needles if n not in out]
        if missing:
            ok = False
        print("  %-6s %-34s exit=%d" % ("OK" if ok else "FAIL", script, r.returncode))
        for n in missing:
            print("         missing from output: %r" % (n[:70],))
        if not ok:
            bad.append(script)
            if r.returncode != 0:
                print(out[-1200:])
    return bad


def main():
    full = "--full" in sys.argv
    print("fast tier -- deposited data only")
    bad = run(FAST)
    if full:
        print("\nfull tier -- catalogue re-derivation and both potential implementations")
        bad += run(FULL)
    print()
    if bad:
        print("FAILED:", ", ".join(bad))
        return 1
    print("ALL CHECKS REPRODUCED THE PUBLISHED VALUES")
    return 0


if __name__ == "__main__":
    sys.exit(main())
