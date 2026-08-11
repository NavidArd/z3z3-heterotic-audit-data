"""Stage 5 -- the twelve `D*` gates with `[S5-3]`'s re-scoping applied (producer for
`gates_rescoped.json`).

PROVENANCE ADDENDUM 2026-08-04 -- committed in response to [ref]-X `M5`
(`[ref]` Sec.10), which found that this artefact was listed in
`[ref]` Sec.12 with no producer anywhere in `code/`.  The gate reproduced
the affected numbers independently (`code/gate5x/gx_flags.py gates`: 28 of 36 pass all twelve, 8
fail only `D4`, `D8` fails at 31 of 36 and only ever on the CR family); this file is the stage's
own producer for them.

WHAT IT MEASURES.  `run_domain_gates` (implementation A, which owns the twelve-gate battery) at
each of the 36 refined loci, with `C-9b` detached (`[H1]`) and the `[G5-1]` gate-1/4/7 scopings
honoured, and then the `[S5-3]` re-scoping applied on top:

    `[S5-3]`  `[G5-1]` scopes gates 1 and 7 out where `W = 0` BY SUPPORT.  At a supersymmetric
    locus `W = 0` DYNAMICALLY -- the live trilinears cancel against each other -- the support
    condition does not fire, the relative Cauchy-Riemann tests run with a `0/0` normalisation and
    `D8` reports failure.  Per locus this records `absW`, the CR sub-gates that failed
    (`cr_failed`), any OTHER `D8` sub-gate that failed (`other_D8` -- empty everywhere, which is
    the evidence that the `D8` failures are entirely a normalisation artefact), and the top-level
    gates that still fail once the CR family is scoped out (`failed_ex_CR`).

    Per [ref]-X Sec.15 item 4 this re-scoping is PROMOTED above flag status: the prescribed
    `[ref]` Sec.4.1 addendum -- scope gates 1 and 7 out whenever
    `|W| <= tol * sum_t |Y_t Phi_i Phi_j Phi_k|` and emit `SCOPED_OUT_W_BELOW_CANCELLATION_FLOOR`
    rather than `pass` -- must land BEFORE Stage 6 opens, not be carried as a flag.  The
    cancellation floor is measured beside `absW` here so the addendum's `tol` has a calibration.

`D4` is evaluated at A's `10^-2` threshold, the stricter of the two twins (`[S5-1]`) and the one
consistent with the [ref] battery.

Usage:  python numerics/code/stage5/stage5_gates_rescoped.py
Writes  numerics/data/stage5/gates_rescoped.json
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json                                                            # noqa: E402
import sys                                                             # noqa: E402
import numpy as np                                                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "stage4_impl_A")))
DATA5 = os.path.normpath(os.path.join(HERE, "..", "..", "data", "stage5"))
import gates as GA                                                     # noqa: E402
from kahler import KahlerGeometry                                      # noqa: E402
from loaders import ModelData                                          # noqa: E402
from potential import Potential                                        # noqa: E402
from superpotential import ADSTerm, Superpotential, TermTable          # noqa: E402
from vd import VD                                                      # noqa: E402

CR_GATES = ("gate1_CR", "gate7_CR_tolerance")


def d8_breakdown(rep):
    """The failing `D8` sub-gates, split into the CR family and everything else."""
    d8 = rep.get("D8_seven_gate_battery", {})
    cr, other = [], []
    for k, v in d8.items():
        if not isinstance(v, dict) or v.get("gating", True) is False:
            continue
        if "pass" not in v:                       # SCOPED_OUT -- carries no verdict by design
            continue
        if v["pass"]:
            continue
        (cr if k in CR_GATES else other).append(k)
    return sorted(cr), sorted(other)


def main():
    d = np.load(os.path.join(DATA5, "loci.npz"), allow_pickle=True)
    tags = [str(t) for t in d["tag"]]
    model = ModelData(adopted_rule="W4")
    Wobj = Superpotential(TermTable(model.sp3), s_ADS=0,
                          ads=ADSTerm(k4=1.0, c4=(0, 0, 0), M_s=1.0, mfrak=1e-3))
    kg = KahlerGeometry(model.n, delta_GS=(0.0, 0.0, 0.0))
    rows = []
    for j, tag in enumerate(tags):
        z, k = d["z"][j], float(d["kscale"][j])
        u12 = "M_P" if abs(k - 1.0) < 1e-12 else "M_s"
        vd = VD(model, delta_GS=(0.0, 0.0, 0.0), u12=u12)
        pot = Potential(kg, Wobj, vd)
        S, T, Phi = complex(z[0]), z[1:4], z[4:]
        rep = GA.run_domain_gates(model, kg, Wobj, pot, S, T, Phi, vd)
        cr, other = d8_breakdown(rep)
        failed = rep.failed_gates()
        # [S5-3]: D8 fails ONLY because of the CR family -> scope it out of the top-level verdict
        ex_cr = [g for g in failed
                 if not (g == "D8_seven_gate_battery" and cr and not other)]
        rows.append(dict(tag=tag, absW=float(abs(Wobj.W(S, np.asarray(T), Phi))),
                         cr_failed=cr, other_D8=other, failed_ex_CR=sorted(ex_cr)))
        print("%-46s |W|=%.3e  CR=%s  otherD8=%s  fail_ex_CR=%s" %
              (tag[:46], rows[-1]["absW"], cr, other, rows[-1]["failed_ex_CR"]))
    out = os.path.join(DATA5, "gates_rescoped.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)
    npass = sum(1 for r in rows if not r["failed_ex_CR"])
    d4only = sum(1 for r in rows if r["failed_ex_CR"] == ["D4_truncation"])
    nd8 = sum(1 for r in rows if r["cr_failed"])
    print("\nD8 fails at %d of %d loci, CR family only (other D8 sub-gates failing: %d)"
          % (nd8, len(rows), sum(1 for r in rows if r["other_D8"])))
    print("pass ALL TWELVE with [S5-3] re-scoping applied : %d of %d" % (npass, len(rows)))
    print("fail ONLY D4 (A's 1e-2 threshold, [S5-1])      : %d" % d4only)
    print("-> %s" % out)


if __name__ == "__main__":
    main()
