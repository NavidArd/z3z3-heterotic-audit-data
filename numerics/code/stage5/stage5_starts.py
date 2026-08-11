"""Stage 5 -- deterministic, seed-recorded generation of the multistart set.

Writes  numerics/data/stage5/starts.npz  (and starts_meta.json).

The set is STRATIFIED over the exploration envelope declared in
`[ref]` Sec.8.1 / Sec.V9:

  * both `U12` kappa_FI arrangements  (kappa_scale = 1.0 == "M_P",  (M_s/M_P)^2 == "M_s");
  * moduli uniform over the [ref] battery domain (Im S in [0.60, 6.00], Im T_a in [0.90, 4.00],
    axions beyond one period);
  * matter seeded BOTH small and AT THE D-FLAT SCALE `[ref]` Sec.5.3 documents
    (max_I |Phi_I|^2 = 1.30e-2 at kappa_FI ~ M_P^2, 3.75e-6 at kappa_FI ~ M_s^2) -- the latter
    obtained here by re-solving the SP-2 linear program at the start's own moduli, so the seed is
    an ACTUAL D-flat point of this evaluator, not a rescaled guess;
  * the DEFAULT domain is the gauge-preserving patch (VEVs on the 135 non-abelian singlets only),
    where `NA-1` is void; a minority off-patch stratum carries the NA-1 marker.

Nothing here imports a Hessian or a minimiser; it only needs Z_I(T) and the charge table, both
read through the frozen Implementation-B loader.

Seed: 20260804.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json                                                             # noqa: E402
import sys                                                             # noqa: E402
import numpy as np                                                     # noqa: E402
from scipy.optimize import linprog                                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "stage4_impl_B")))
from frozen_inputs import N_FIELDS, load_spectrum                      # noqa: E402
from potential import Model, Params, Point                             # noqa: E402

OUTDIR = os.path.normpath(os.path.join(HERE, "..", "..", "data", "stage5"))
SEED = 20260804
MS_OVER_MP_SQ = (1.7e-2) ** 2

# domain box ([ref] battery ranges, Sec.3.1)
RE_S_LIM, IM_S_LO, IM_S_HI = 3.0, 0.60, 6.00
RE_T_LIM, IM_T_LO, IM_T_HI = 1.60, 0.90, 4.00
PHI_BOX = 0.0706          # |Re|,|Im| <= 0.0706  =>  |Phi|^2 <= 1e-2, the D4 truncation gate
PHI_BOX_EXT = 0.30        # extended stratum, D4-VIOLATING BY CONSTRUCTION and tagged as such


def dflat_lp(Z, q, kappa, support, rng, minimise="maxabs"):
    """Solve for a D-flat |Phi_I|^2 >= 0 supported on `support`.

    Constraints  sum_I q_I^a Z_I |Phi_I|^2 = -kappa delta_{a,X}   (a = 0..7; X is a = 0).
    `minimise="maxabs"` minimises max_I |Phi_I|^2 (the SP-2 Sec.5.3 objective);
    `minimise="random"` minimises a random positive functional -> a generic, non-minimising
    D-flat point (SP-2 Sec.5.3's parenthesis: those are much larger).
    Returns u = |Phi|^2 over the full 258, or None if infeasible.
    """
    idx = np.flatnonzero(support)
    n = len(idx)
    A_eq = (q[idx, :].T * Z[idx])                      # (8, n)
    b_eq = np.zeros(8)
    b_eq[0] = -kappa
    if minimise == "maxabs":
        # variables [u (n), t]; minimise t; u_I - t <= 0
        c = np.zeros(n + 1)
        c[-1] = 1.0
        A_ub = np.hstack([np.eye(n), -np.ones((n, 1))])
        res = linprog(c, A_ub=A_ub, b_ub=np.zeros(n),
                      A_eq=np.hstack([A_eq, np.zeros((8, 1))]), b_eq=b_eq,
                      bounds=[(0, None)] * n + [(0, None)], method="highs")
        u_small = res.x[:n] if res.success else None
    else:
        c = rng.uniform(0.5, 2.0, n)
        res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=[(0, None)] * n, method="highs")
        u_small = res.x if res.success else None
    if u_small is None:
        return None
    u = np.zeros(N_FIELDS)
    u[idx] = u_small
    return u


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    spec = load_spectrum(adopted_rule="W4")
    reps = np.array(spec.reps)
    singlet = np.all(np.abs(reps) == 1, axis=1)
    q = spec.q_u1
    n_w = spec.n_adopted

    rows = []

    def push(kind, kscale, patch, S, T, Phi, tag):
        rows.append(dict(kind=kind, kscale=float(kscale), patch=patch,
                         S=complex(S), T=np.asarray(T, dtype=complex),
                         Phi=np.asarray(Phi, dtype=complex), tag=tag))

    def rand_moduli():
        S = rng.uniform(-RE_S_LIM * 0.5, RE_S_LIM * 0.5) + 1j * rng.uniform(IM_S_LO, IM_S_HI)
        T = rng.uniform(-RE_T_LIM * 0.6, RE_T_LIM * 0.6, 3) + 1j * rng.uniform(IM_T_LO, IM_T_HI, 3)
        return S, T

    def Z_of(T):
        return np.exp(n_w @ np.log(2.0 * T.imag))

    for kname, kscale in (("M_P", 1.0), ("M_s", MS_OVER_MP_SQ)):
        # ---- (1) Phi ~ 0 seeds : 8 each
        for _ in range(8):
            S, T = rand_moduli()
            ph = np.zeros(N_FIELDS, dtype=complex)
            ph[singlet] = 1e-6 * (rng.normal(size=int(singlet.sum()))
                                  + 1j * rng.normal(size=int(singlet.sum())))
            push("phi_near_zero", kscale, "patch", S, T, ph, kname)
        # ---- (2) small generic singlet VEVs : 40 each
        for _ in range(40):
            S, T = rand_moduli()
            amp = 10.0 ** rng.uniform(-4.0, -2.0)
            ph = np.zeros(N_FIELDS, dtype=complex)
            k = int(singlet.sum())
            ph[singlet] = amp * rng.uniform(0.2, 1.0, k) * np.exp(2j * np.pi * rng.uniform(0, 1, k))
            push("small_generic", kscale, "patch", S, T, ph, kname)
        # ---- (3) D-flat LP seeds at this arrangement's own scale : 40 each
        got = 0
        tries = 0
        while got < 40 and tries < 400:
            tries += 1
            S, T = rand_moduli()
            Z = Z_of(T)
            Y = 2.0 * S.imag
            kappa = kscale * spec.delta_GS_X / Y
            mode = "maxabs" if (got % 4) else "random"
            u = dflat_lp(Z, q, kappa, singlet, rng, minimise=mode)
            if u is None:
                continue
            ph = np.sqrt(u) * np.exp(2j * np.pi * rng.uniform(0, 1, N_FIELDS))
            push("dflat_LP_%s" % mode, kscale, "patch", S, T, ph, kname)
            got += 1
        # ---- (4) off-patch (NA-1 SCOPED) : 20 each
        for _ in range(20):
            S, T = rand_moduli()
            amp = 10.0 ** rng.uniform(-4.0, -2.3)
            ph = amp * rng.uniform(0.2, 1.0, N_FIELDS) * np.exp(2j * np.pi * rng.uniform(0, 1, N_FIELDS))
            push("offpatch_generic", kscale, "full", S, T, ph, kname)

    meta = dict(seed=SEED, n_starts=len(rows),
                kappa_arrangements={"M_P": 1.0, "M_s": MS_OVER_MP_SQ},
                box=dict(Re_S=RE_S_LIM, Im_S=[IM_S_LO, IM_S_HI], Re_T=RE_T_LIM,
                         Im_T=[IM_T_LO, IM_T_HI], phi=PHI_BOX, phi_ext=PHI_BOX_EXT),
                n_singlets=int(singlet.sum()),
                strata={k: sum(1 for r in rows if r["kind"] == k) for k in
                        sorted(set(r["kind"] for r in rows))})
    np.savez_compressed(os.path.join(OUTDIR, "starts.npz"),
                        S=np.array([r["S"] for r in rows]),
                        T=np.array([r["T"] for r in rows]),
                        Phi=np.array([r["Phi"] for r in rows]),
                        kscale=np.array([r["kscale"] for r in rows]),
                        kind=np.array([r["kind"] for r in rows]),
                        patch=np.array([r["patch"] for r in rows]),
                        tag=np.array([r["tag"] for r in rows]),
                        singlet=singlet)
    with open(os.path.join(OUTDIR, "starts_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
