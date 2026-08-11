"""Stage 5 -- the exact-cone scan on the loci `stage5_flatness.py` does not pick (producer for
`cone_extra.json`).

PROVENANCE ADDENDUM 2026-08-04 -- committed in response to [ref]-X `M5`
(`[ref]` Sec.10), which found that this artefact was listed in
`[ref]` Sec.12 with no producer anywhere in `code/`.  The gate verified
the cone construction independently and out to `Im S = 200` (`code/gate5x/gx_coverage.py`); this
file is the stage's own producer for the Sec.7.2 table rows and their `D4` in/out counts.

WHY A SECOND SCRIPT.  `stage5_flatness.py` runs the cone test on ONE representative per
`(kappa arrangement, patch)` cell -- the locus with the smallest `V` -- which selects
`run110` (`M_s`) and `run237` (`M_P`).  Sec.7.2's table also quotes the two `M_P` LP-MINIMAL loci
`run83` and `run70`, where the `D4` truncation gate turns over inside the scanned `Im S` range and
the `U12` fork therefore becomes visible, and the `M_s` LP-minimal locus `run182` as the control
that never leaves `D4`.  Those three are scanned here, on a 28-point grid
(`Im S = 0.60... 6.00`, step `0.20`) rather than the 24 points of `stage5_flatness.py`.

THE CONSTRUCTION, which is checked and not asserted.  `W_Y` is a homogeneous cubic, so
`d_I W(lambda Phi) = lambda^2 d_I W(Phi)` and the F-flat variety is a CONE.  D-flatness
`sum_I q_I^a Z_I |Phi_I|^2 = -kappa_FI delta_{aX}` fixes only the radius, and `kappa_FI ~ 1/Y ~
1/Im S` at `delta_GS^a = 0`.  The single rescaling `Phi -> sqrt(Im S / Im S') Phi` therefore
carries a locus to a locus at any other dilaton value.  `V` is re-evaluated with the FROZEN
implementation-B evaluator at every point; nothing is extrapolated.

`D4` is evaluated at A's `10^-2` threshold (`[S5-1]`, the stricter twin).

Usage:  python numerics/code/stage5/stage5_cone_extra.py
Writes  numerics/data/stage5/cone_extra.json
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json                                                            # noqa: E402
import sys                                                             # noqa: E402
import numpy as np                                                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "stage4_impl_B")))
DATA5 = os.path.normpath(os.path.join(HERE, "..", "..", "data", "stage5"))
from frozen_inputs import load_spectrum                                # noqa: E402
from potential import Model, Params, Point                             # noqa: E402

#: the Sec.7.2 rows `stage5_flatness.py`'s smallest-`V` representative rule does not select
EXTRA_LOCI = ("run83", "run70", "run182")
IMS_GRID = np.linspace(0.60, 6.00, 28)
D4_THRESHOLD = 1e-2


def main():
    d = np.load(os.path.join(DATA5, "loci.npz"), allow_pickle=True)
    tags = [str(t) for t in d["tag"]]
    spec = load_spectrum(adopted_rule="W4")
    out = {}
    for want in EXTRA_LOCI:
        hits = [j for j, t in enumerate(tags) if t.split("|")[0] == want]
        if not hits:
            print("locus %s not in loci.npz -- skipped" % want)
            continue
        j = hits[0]
        z, k = d["z"][j], float(d["kscale"][j])
        m = Model(spec, Params(kappa_scale=k))
        pt0 = Point.from_vector(z)
        scan = []
        for ImS in IMS_GRID:
            lam2 = (2.0 * pt0.S.imag) / (2.0 * float(ImS))    # kappa_FI ~ 1/Y, Y = 2 Im S here
            phi = np.sqrt(lam2) * pt0.Phi
            e = m.evaluate(Point(complex(pt0.S.real, float(ImS)), pt0.T, phi))
            scan.append(dict(ImS=float(ImS), V=float(e.V),
                             maxPhi2=float(np.max(np.abs(phi) ** 2))))
        out[tags[j]] = scan
        inside = sum(1 for r in scan if r["maxPhi2"] < D4_THRESHOLD)
        first_in = next((r["ImS"] for r in scan if r["maxPhi2"] < D4_THRESHOLD), None)
        print("%-46s V in [%.2e, %.2e]  D4 inside at %2d/%d%s" %
              (tags[j][:46], min(r["V"] for r in scan), max(r["V"] for r in scan),
               inside, len(scan),
               "" if first_in is None else "  (from Im S = %.2f)" % first_in))
    path = os.path.join(DATA5, "cone_extra.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("-> %s" % path)


if __name__ == "__main__":
    main()
