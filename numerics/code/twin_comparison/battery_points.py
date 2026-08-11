"""
[ref] random-point battery -- point generator.

Produces a deterministic, seed-recorded set of admissible regime-O configurations
in the 262-coordinate patch of SP-3 section 9.1, for evaluation by BOTH Stage-4
implementations.  This module writes the points ONLY; it imports neither
implementation.

SEED: 20260803 (recorded; the whole set is reproducible from it).

Admissibility -- every point is constructed to sit inside all 12 domain gates:

  D1  Y > 0                 : delta_GS = 0 on the bulk of the set  =>  Y = y_S = 2 Im S > 0;
                              on the delta_GS != 0 stress families Y is checked explicitly.
  D2  Im T_a > 0            : Im T_a drawn in [0.90, 4.00].
  D3  Re f_a > 0            : Re f_a = k_a Im S at tree level (c_a = 0), Im S in [0.60, 6.00] > 0.
  D4  |Phi_I|^2 << 1        : max |Phi_I|^2 <= 2.5e-3 over the whole set (the F-A fixture points
                              sit at 2.56e-4 and 6.4e-5).
  D5  regime G forbidden    : no xi coordinate exists in either evaluator.
  D6  delta_GS^a, c_a^(j)   : carried as parameters; families D and E vary delta_GS explicitly.
  D7  K_{IJbar} pos.def.    : reported per point by the comparison script.
  D8  seven-gate battery    : structural, run by each implementation's own suite.
  D9  ADMITTED_COORDS       : structural.
  D10 theta cutoff          : R = 30 on both sides; stability re-checked at R = 40 on a subset
                              by the comparison script.
  D11 F7                    : no 4.31 literal anywhere.
  D12 U12 arrangement       : BOTH arrangements are exercised -- 'M_P' and 'M_s' -- and the
                              arrangement is recorded per point.

Families (200 points total, plus 3 replicas of the sealed fixture points = 203):

  A  60  generic  : moduli uniform over the domain, gauge-generic complex Phi on all 258
                    multiplets (this is the family that stresses the non-abelian D-term).
  B  30  Phi = 0  : pure moduli locus.  W = 0, V_F = 0 identically; V_D reduces to the
                    Fayet-Iliopoulos piece alone.  Isolates the K/moduli sector.
  C  25  singlet-only : VEVs only on the 135 non-abelian singlets.  The non-abelian D-term
                    block vanishes identically under ANY highest-weight-type convention, so a
                    disagreement here would be an abelian/Kahler disagreement, not NA-1.
  D  25  NA-stressed  : VEVs concentrated on non-singlet multiplets of ONE non-abelian factor
                    at a time (SU(4)_hid, SU(3)_hid, SU(3)_c, SU(2)_L, and the SU(4) sextets
                    alone).  These maximise |D_A^alpha| and are the configurations designed to
                    discriminate the NA-1 convention.
  E  20  delta_GS != 0 : the U4 parameter turned on (delta_GS^a drawn in [0, 6]) -- stresses the
                    Y-mixing terms of K_{S Tbar}, K_{T Tbar} and kappa_FI.
  F  20  near-boundary : small Im T (0.90-1.10) and/or large Im T (3.5-4.0), large axions
                    (|Re T| up to 1.6, i.e. beyond one period), larger |Phi| (up to 0.05).
  G  20  anisotropic-extreme : Im T ratios up to ~4:1, all three axions non-zero and distinct.

Each family is generated at BOTH U12 arrangements where it has any Phi (the arrangement only
enters V_D through kappa_FI), split 50/50 by index parity.
"""

import json
import os
import numpy as np

SEED = 20260803
N_FIELDS = 258
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "battery_points.npz")
META = os.path.join(HERE, "battery_points_meta.json")

EFT = os.path.normpath(os.path.join(HERE, "..", ".."))


def load_reps():
    """(258,) signed rep tuples (SU4h, SU3h, SU3c, SU2L), from the frozen weight table."""
    import re
    path = os.path.join(EFT, "..", "spectrum", "mssm61_matter_modular_weights.md")
    with open(path, "r", encoding="utf-8") as f:
        txt = f.read()
    reps = {}
    for line in txt.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip().strip("`") for c in line.strip().strip("|").split("|")]
        if not cells:
            continue
        m = re.fullmatch(r"F_(\d+)", cells[0])
        if not m:
            continue
        i = int(m.group(1))
        for c in cells:
            mm = re.fullmatch(r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", c)
            if mm:
                reps[i] = tuple(int(x) for x in mm.groups())
                break
    assert len(reps) == N_FIELDS, "expected 258 rep rows, got %d" % len(reps)
    return [reps[i] for i in range(1, N_FIELDS + 1)]


def main():
    rng = np.random.default_rng(SEED)
    reps = load_reps()
    reps_arr = np.array(reps)
    is_singlet = np.all(np.abs(reps_arr) == 1, axis=1)
    # per-factor non-singlet masks
    masks = {
        "SU4h": np.abs(reps_arr[:, 0]) != 1,
        "SU3h": np.abs(reps_arr[:, 1]) != 1,
        "SU3c": np.abs(reps_arr[:, 2]) != 1,
        "SU2L": np.abs(reps_arr[:, 3]) != 1,
        "SU4h_6": np.abs(reps_arr[:, 0]) == 6,
    }

    S_list, T_list, Phi_list, dGS_list, u12_list, fam_list = [], [], [], [], [], []

    def push(S, T, Phi, dGS, u12, fam):
        S_list.append(complex(S))
        T_list.append(np.asarray(T, dtype=complex))
        Phi_list.append(np.asarray(Phi, dtype=complex))
        dGS_list.append(np.asarray(dGS, dtype=float))
        u12_list.append(u12)
        fam_list.append(fam)

    def rand_S(lo=0.60, hi=6.00, re=0.5):
        return rng.uniform(-re, re) + 1j * rng.uniform(lo, hi)

    def rand_T(lo=0.90, hi=4.00, re=0.6):
        return rng.uniform(-re, re, 3) + 1j * rng.uniform(lo, hi, 3)

    def rand_phi(scale, mask=None):
        r = scale * rng.uniform(0.2, 1.0, N_FIELDS)
        th = rng.uniform(0.0, 2 * np.pi, N_FIELDS)
        v = r * np.exp(1j * th)
        if mask is not None:
            v = np.where(mask, v, 0.0)
        return v

    def u12_of(i):
        return "M_P" if i % 2 == 0 else "M_s"

    z3 = np.zeros(3)

    # ---- family A : generic
    for i in range(60):
        push(rand_S(), rand_T(), rand_phi(rng.uniform(0.002, 0.030)), z3, u12_of(i), "A_generic")

    # ---- family B : Phi = 0
    for i in range(30):
        push(rand_S(), rand_T(), np.zeros(N_FIELDS, dtype=complex), z3, u12_of(i), "B_phi_zero")

    # ---- family C : singlet-only
    for i in range(25):
        push(rand_S(), rand_T(), rand_phi(rng.uniform(0.002, 0.030), is_singlet), z3,
             u12_of(i), "C_singlet_only")

    # ---- family D : non-abelian stressed, one factor at a time
    keys = ["SU4h", "SU3h", "SU3c", "SU2L", "SU4h_6"]
    for i in range(25):
        k = keys[i % 5]
        push(rand_S(), rand_T(), rand_phi(rng.uniform(0.010, 0.045), masks[k]), z3,
             u12_of(i), "D_na_" + k)

    # ---- family E : delta_GS^a != 0
    for i in range(20):
        dGS = rng.uniform(0.0, 6.0, 3)
        S = rand_S(lo=1.50, hi=6.00)      # keep Y = y_S + (1/8pi^2) sum dGS ln y_a > 0 comfortably
        push(S, rand_T(), rand_phi(rng.uniform(0.002, 0.025)), dGS, u12_of(i), "E_deltaGS")

    # ---- family F : near-boundary
    for i in range(20):
        if i % 2 == 0:
            T = rng.uniform(-1.6, 1.6, 3) + 1j * rng.uniform(0.90, 1.10, 3)
        else:
            T = rng.uniform(-1.6, 1.6, 3) + 1j * rng.uniform(3.50, 4.00, 3)
        push(rand_S(lo=0.60, hi=1.20), T, rand_phi(0.050), z3, u12_of(i), "F_boundary")

    # ---- family G : anisotropic-extreme
    for i in range(20):
        ims = np.array([rng.uniform(0.95, 1.25), rng.uniform(1.6, 2.4), rng.uniform(3.4, 4.0)])
        rng.shuffle(ims)
        T = rng.uniform(-0.9, 0.9, 3) + 1j * ims
        push(rand_S(), T, rand_phi(rng.uniform(0.005, 0.030)), z3, u12_of(i), "G_aniso")

    # ---- the three sealed fixture points, replicated as regression anchors
    def fixture_phi(scale):
        j = np.arange(N_FIELDS)
        r = scale * (1.0 + (j % 7) / 10.0)
        th = 2.0 * np.pi * (j % 11) / 11.0
        return r * np.exp(1j * th)

    push(0.0 + 1.989437j, [2.005212j] * 3, fixture_phi(0.0), z3, "M_P", "P1_fixture")
    push(0.0 + 1.989437j, [2.005212j] * 3, fixture_phi(0.01), z3, "M_P", "P2_fixture")
    push(0.05 + 1.989437j, [0.1 + 2.005212j, 0.2 + 1.674530j, 0.3 + 1.343305j],
         fixture_phi(0.005), z3, "M_P", "P3_fixture")

    S = np.array(S_list)
    T = np.array(T_list)
    Phi = np.array(Phi_list)
    dGS = np.array(dGS_list)
    n = len(S_list)

    # ---- admissibility assertions (D1-D4, D12) before anything is written
    y_S = 2.0 * S.imag
    y = 2.0 * T.imag
    Y = y_S + (1.0 / (8.0 * np.pi ** 2)) * np.einsum("ia,ia->i", dGS, np.log(y))
    assert np.all(Y > 0), "D1 violated"
    assert np.all(y > 0), "D2 violated"
    assert np.all(S.imag > 0), "D3 violated (tree level Re f_a = k_a Im S)"
    mx = np.max(np.abs(Phi) ** 2, axis=1)
    assert np.all(mx < 3e-3), "D4: max |Phi|^2 = %.3e" % mx.max()
    assert set(u12_list) == {"M_P", "M_s"}, "D12: both arrangements must appear"

    np.savez_compressed(OUT, S=S, T=T, Phi=Phi, delta_GS=dGS,
                        u12=np.array(u12_list), family=np.array(fam_list))
    meta = dict(seed=SEED, n_points=n,
                families={f: int((np.array(fam_list) == f).sum())
                          for f in sorted(set(fam_list))},
                u12_counts={a: int((np.array(u12_list) == a).sum()) for a in ("M_P", "M_s")},
                ranges=dict(Im_S=[float(S.imag.min()), float(S.imag.max())],
                            Re_S=[float(S.real.min()), float(S.real.max())],
                            Im_T=[float(T.imag.min()), float(T.imag.max())],
                            Re_T=[float(T.real.min()), float(T.real.max())],
                            max_phi2=[float(mx.min()), float(mx.max())],
                            delta_GS=[float(dGS.min()), float(dGS.max())],
                            Y=[float(Y.min()), float(Y.max())]))
    with open(META, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
