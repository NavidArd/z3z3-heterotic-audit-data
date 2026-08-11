"""
[ref] -- Hessian cross-comparison: per-implementation dump.

Runs ONE implementation (the two define colliding module names `potential`, `theta`, `hessian`
and must never share an interpreter) over the comparison point set and writes its analytic
Hessian data.

Point set: the 3 sealed points (contract-v2 fixture F-A) + a stratified selection of the [ref]
battery (seed 20260803), >= 50 points, every family represented, both U12 arrangements,
delta_GS != 0 included.

Emitted per point:
  * the RAW spectrum of the real 524x524 Hessian            (524 eigenvalues)
  * the CANONICALLY NORMALISED spectrum, the generalised    (524 eigenvalues)
    problem  H x = lambda G x  with G the sigma-model metric of the same K
  * scalar fingerprints: max|P|, max|Q|, max|H|, max|G|, Frobenius norms, the V_F-only
    block maxima (which must be EXACTLY 0 at Phi = 0), symmetry/hermiticity residuals
  * for the first N_FULL points, the full complex blocks P, Q and the real H and G, so the
    comparison can be made entry by entry and not only spectrally.

Usage:  python gate5_hess_dump.py A     |     python gate5_hess_dump.py B

Gates: A's `hessian(gates=True)` folds in the TEST-ONLY C-9b probe (flag [H1]); this dump calls
A with `gates=False` and records the gate status separately, so that the [H1] leak is MEASURED
rather than silently truncating the comparison set.  B's `hessian(check_domain=...)` uses only
D1/D2/D3/D4/D7 and is called with `allow_outside=True` for the same reason.
"""

import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N_FULL = 15          # points whose full blocks are stored


def select_points():
    """The comparison set: 3 sealed + a stratified battery selection."""
    d = np.load(os.path.join(HERE, "battery_points.npz"))
    fam = np.array([str(x) for x in d["family"]])
    idx = []
    for f in sorted(set(fam)):
        w = np.where(fam == f)[0]
        take = len(w) if f.startswith(("D_na_", "P1_", "P2_", "P3_")) else min(6, len(w))
        idx.extend(w[:take].tolist())
    idx = sorted(idx)
    out = dict(S=d["S"][idx], T=d["T"][idx], Phi=d["Phi"][idx],
               delta_GS=d["delta_GS"][idx], u12=[str(x) for x in d["u12"][idx]],
               family=[str(x) for x in fam[idx]], index=np.array(idx))
    d.close()
    return out


MS_OVER_MP_SQ = (1.7e-2) ** 2


def run_A(pts):
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "stage4_impl_A")))
    from hessian import PotentialHessian
    from kahler import KahlerGeometry
    from loaders import ModelData
    from potential import Potential
    from superpotential import ADSTerm, Superpotential, TermTable
    from vd import VD
    import gates as G

    model = ModelData(adopted_rule="W4")
    table = TermTable(model.sp3)
    Wobj = Superpotential(table, s_ADS=0,
                          ads=ADSTerm(k4=1.0, c4=(0, 0, 0), M_s=1.0, mfrak=1e-3))
    cache = {}

    def build(dgs, arr):
        key = (tuple(np.round(dgs, 15)), arr)
        if key not in cache:
            kg = KahlerGeometry(model.n, delta_GS=tuple(dgs))
            vd = VD(model, delta_GS=tuple(dgs), u12=arr)
            pot = Potential(kg, Wobj, vd)
            cache[key] = (PotentialHessian(pot), model, kg, Wobj, pot, vd)
        return cache[key]

    res = []
    for i in range(len(pts["S"])):
        ph, mdl, kg, Wo, pot, vd = build(pts["delta_GS"][i], pts["u12"][i])
        S, T, Phi = pts["S"][i], pts["T"][i], pts["Phi"][i]
        out = ph.hessian(S, T, Phi, gates=False, canonical=True)
        PF, QF, _ = ph.blocks_VF(S, T, Phi)
        # gate status, with the twelve D* gates SEPARATED from the C-9b probe ([H1])
        rep = G.run_domain_gates(mdl, kg, Wo, pot, S, T, Phi, vd)
        failed = [k for k, v in rep.items() if isinstance(v, dict) and not v.get("pass", True)]
        res.append(dict(raw=out["raw_eigenvalues"], can=out["canonical_eigenvalues"],
                        P=out["P"], Q=out["Q"], H=out["H"], G=out["G"],
                        maxPF=float(np.max(np.abs(PF))), maxQF=float(np.max(np.abs(QF))),
                        sym=out["symmetry_of_P"], herm=out["hermiticity_of_Q"],
                        symH=out["symmetry_of_H"],
                        Dfailed=[k for k in failed if k.startswith("D")],
                        probe_pass=("C9_c_a_row_order_probe" not in failed)))
    return res


def run_B(pts):
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "stage4_impl_B")))
    from frozen_inputs import load_spectrum
    from hessian import HessianB
    from potential import Model, Params, Point

    spec = load_spectrum(adopted_rule="W4")
    res = []
    for i in range(len(pts["S"])):
        params = Params(delta_GS=np.asarray(pts["delta_GS"][i], dtype=float),
                        kappa_scale=1.0 if pts["u12"][i] == "M_P" else MS_OVER_MP_SQ)
        m = Model(spec, params)
        pt = Point(complex(pts["S"][i]), np.asarray(pts["T"][i], dtype=complex),
                   np.asarray(pts["Phi"][i], dtype=complex))
        ev = m.evaluate(pt)
        hb = HessianB(m)
        he = hb.hessian(ev, check_domain=True, allow_outside=True)
        res.append(dict(raw=HessianB.raw_spectrum(he), can=HessianB.canonical_spectrum(he),
                        P=he.A, Q=he.B, H=he.H_real, G=he.g_real,
                        maxPF=float(np.max(np.abs(he.A_F))), maxQF=float(np.max(np.abs(he.B_F))),
                        sym=he.sym_residual, herm=he.herm_residual,
                        symH=float(np.max(np.abs(he.H_real - he.H_real.T))),
                        Dfailed=he.domain["failed"], probe_pass=True))
    return res


def main():
    impl = sys.argv[1]
    pts = select_points()
    n = len(pts["S"])
    print("%s: %d comparison points (3 sealed + %d battery)" % (impl, n, n - 3))
    res = (run_A if impl == "A" else run_B)(pts)

    store = dict(
        raw=np.array([r["raw"] for r in res]),
        can=np.array([r["can"] for r in res]),
        maxPF=np.array([r["maxPF"] for r in res]),
        maxQF=np.array([r["maxQF"] for r in res]),
        sym=np.array([r["sym"] for r in res]),
        herm=np.array([r["herm"] for r in res]),
        symH=np.array([r["symH"] for r in res]),
        probe_pass=np.array([r["probe_pass"] for r in res]),
        n_Dfailed=np.array([len(r["Dfailed"]) for r in res]),
        family=np.array(pts["family"]),
        index=pts["index"],
    )
    # full blocks: the 3 SEALED points always, then fill up to N_FULL with the rest.
    # (the fixture points sort last in the battery index, so they must be named explicitly --
    #  a "first N" rule would silently drop exactly the points A exported for comparison.)
    seal = [j for j in range(n) if pts["family"][j].endswith("_fixture")]
    rest = [j for j in range(n) if j not in seal]
    full_idx = seal + rest[:max(0, N_FULL - len(seal))]
    store["full_idx"] = np.array(full_idx)
    for j in full_idx:
        store["P_%d" % j] = res[j]["P"]
        store["Q_%d" % j] = res[j]["Q"]
        store["H_%d" % j] = res[j]["H"]
        store["G_%d" % j] = res[j]["G"]
    np.savez_compressed(os.path.join(HERE, "_gate5_%s.npz" % impl), **store)
    print("%s: wrote _gate5_%s.npz  (full blocks for %d points, incl. all %d sealed)"
          % (impl, impl, len(full_idx), len(seal)))


if __name__ == "__main__":
    main()
