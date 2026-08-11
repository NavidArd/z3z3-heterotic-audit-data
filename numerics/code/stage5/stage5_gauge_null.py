"""Stage 5 -- the gauge null-mode test, generator by generator (producer for `gauge_null_test.json`).

PROVENANCE ADDENDUM 2026-08-04 -- committed in response to [ref]-X `M5`
(`[ref]` Sec.10), which found that this artefact was listed in
`[ref]` Sec.12 with no producer anywhere in `code/`.  The numbers on disk
were reproduced independently by the gate (`code/gate5x/gx_loci.py`); this file is the stage's own
producer for them and regenerates the artefact byte-for-byte up to double-precision reassociation
at loci whose residual is already at the `10^-16` floor.

WHAT IT MEASURES.  At a stationary point of a gauge-invariant `V` the gauge variation
`delta z^I = i c_I^a z^I` (matter only -- the moduli are neutral) is an EXACT null vector of the
Hessian.  For each of the 16 generators (8 `U(1)`s + the non-abelian Cartan rows) this records

    worst_rel = max_generators  ||H. v||_inf / ( ||v||_G * ||H||_inf ),

i.e. the generator is normalised in the SIGMA-MODEL metric `G` (not the coordinate 2-norm), which
is the only normalisation under which the number is basis-independent.  `ReS_null_abs` is the same
test for the `Re S` axion direction, which is null for a different reason (nothing in `K`, `W` or
`Re f_a` depends on `Re S`) and is therefore reported absolutely.

SCOPE, per [ref]-X `M4`.  This script merges all generators into a single worst case.  The
abelian and non-abelian spans must be reported SEPARATELY -- the non-abelian Cartan excursion at
the four off-patch loci is 3-7 orders above the abelian one at the same locus, and merging them
hides it.  The separated measurement is `code/gate5x/gx_loci.py` and the table is
`[ref]` Sec.6, dated addendum 2026-08-04.  It is reproduced here as the
`abelian` / `nonabelian` sub-records so the stage's own artefact carries the separation too.

Usage:  python numerics/code/stage5/stage5_gauge_null.py
Writes  numerics/data/stage5/gauge_null_test.json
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
from hessian import HessianB                                           # noqa: E402
from potential import Model, Params, Point                             # noqa: E402

N_COORD = 262


def gauge_variation(c, Phi):
    """The real 524-vector of  delta z^I = i c_I z^I  (matter only; the moduli are neutral)."""
    dz = np.zeros(N_COORD, dtype=complex)
    dz[4:] = 1j * np.asarray(c) * Phi
    return np.concatenate([dz.real, dz.imag])


def null_residuals(H, G, rows, Phi):
    """`||H.v||_inf / (||v||_G ||H||_inf)` for each generator whose action is non-trivial."""
    Hmax = float(np.max(np.abs(H)))
    out = []
    for c in rows:
        v = gauge_variation(c, Phi)
        if np.linalg.norm(v) == 0.0:
            continue
        gn = float(np.sqrt(max(0.0, v @ G @ v)))
        out.append(float(np.max(np.abs(H @ v))) / gn / Hmax)
    return out


def main():
    d = np.load(os.path.join(DATA5, "loci.npz"), allow_pickle=True)
    tags = [str(t) for t in d["tag"]]
    spec = load_spectrum(adopted_rule="W4")
    rows_out = []
    for j, tag in enumerate(tags):
        z, k = d["z"][j], float(d["kscale"][j])
        m = Model(spec, Params(kappa_scale=k))
        pt = Point.from_vector(z)
        ev = m.evaluate(pt)
        he = HessianB(m).hessian(ev, check_domain=True, allow_outside=True)
        H, G = he.H_real, he.g_real
        ab = [spec.q_u1[:, a] for a in range(8)]
        na = [m.na_cartan[A, :, al] for A in range(4) for al in range(m.na_ncartan[A])]
        r_ab = null_residuals(H, G, ab, pt.Phi)
        r_na = null_residuals(H, G, na, pt.Phi)
        e = np.zeros(2 * N_COORD)
        e[0] = 1.0                                        # the Re S axion coordinate
        rows_out.append(dict(
            tag=tag,
            n_generators_acting=len(r_ab) + len(r_na),
            worst_rel=max(r_ab + r_na) if (r_ab or r_na) else 0.0,
            ReS_null_abs=float(np.max(np.abs(H @ e))),
            Hmax=float(np.max(np.abs(H))),
            # [M4] the separation the merged number hides
            abelian=dict(n=len(r_ab), worst_rel=max(r_ab) if r_ab else 0.0),
            nonabelian=dict(n=len(r_na), worst_rel=max(r_na) if r_na else 0.0),
        ))
        print("%-46s  gens=%2d  worst_rel=%.3e  (abelian %.3e | non-abelian %.3e)  ReS=%.2e" %
              (tag[:46], rows_out[-1]["n_generators_acting"], rows_out[-1]["worst_rel"],
               rows_out[-1]["abelian"]["worst_rel"], rows_out[-1]["nonabelian"]["worst_rel"],
               rows_out[-1]["ReS_null_abs"]))
    out = os.path.join(DATA5, "gauge_null_test.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rows_out, fh, indent=1)
    print("%d loci -> %s" % (len(rows_out), out))


if __name__ == "__main__":
    main()
