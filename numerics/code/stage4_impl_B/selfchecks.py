"""
Stage 4 -- Implementation B.  Internal consistency checks (B-1... B-9), run before anything is
reported.  These are Implementation B's own checks; they are NOT the contract's cross-checks.
"""

from __future__ import annotations

import json
import re

import numpy as np

from frozen_inputs import IDX_PHI0, load_spectrum
from potential import Model, Params, Point, _NA_FACTORS
from run_implB import build_points


def main():
    sp = load_spectrum()
    m = Model(sp, Params())
    out = {}

    # B-1  the per-plane reconstruction of Y_t agrees with the frozen theta_product STRING
    #      (Sec.9.3 says "with Y_t(T) that row's theta_product"; the string is the literal reading,
    #       the plane records are the structural one -- they must agree).
    #      CONTRACT v2: the plane kind now comes from the machine-readable enum
    #      `fixture_factor_kind`, so this check has become a three-way agreement -- enum (planes),
    #      enum (Y_dressing, checked in the loader) and the prose string.  Under W4 the class-B
    #      `THETA_B1_a = const` tokens are gone from the string entirely.
    def _strip_brackets(s):
        out, depth = [], 0
        for ch in s:
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth = max(0, depth - 1)
            elif depth == 0:
                out.append(ch)
        return "".join(out)

    def parse(s):
        f = []
        for part in _strip_brackets(s).split(" * "):
            p = part.strip()
            if p in ("1", ""):
                continue
            mm = re.fullmatch(r"Theta_(0|c)\(T_(\d)\)", p)
            if mm:
                f.append(("TH0" if mm.group(1) == "0" else "THC", int(mm.group(2)) - 1))
                continue
            # the fixture constant of a class-B slot; a B1 slot's Theta_0 factor arrives
            # as its own token immediately after it
            if re.fullmatch(r"THETA_B[01]_\d = const", p):
                continue
            raise ValueError(repr(p))
        return sorted(f)

    bad = []
    for t, row in zip(sp.terms, sp.sp3["terms"]):
        want = sorted([(k, a) for a, k in enumerate(t.plane_kind) if k != "ONE"])
        got = parse(row["Y_dressing"]["theta_product"])
        if want != got:
            bad.append((t.term_id, want, got))
    out["B-1_theta_product_string_vs_plane_records"] = (not bad, len(bad))

    # B-2  the dressing-class / coset censuses reproduce the frozen headline numbers
    cls = {}
    cos = {"c=0": 0, "c!=0": 0}
    for row in sp.sp3["terms"]:
        for p in row["planes"]:
            cls[p["dressing_class"]] = cls.get(p["dressing_class"], 0) + 1
            if p["dressing_class"] == "A_three_localised":
                cos[p["coset_label"]] += 1
    out["B-2_class_census"] = (cls == {"A_three_localised": 468, "B_two_localised": 540,
                                       "C_none_localised": 72} and cos == {"c=0": 162, "c!=0": 306},
                               dict(classes=cls, cosetA=cos))

    # B-3  leading-eps census 162 / 126 / 36 / 36 reproduced from the plane records
    hist = {}
    for t in sp.terms:
        p = sum(1 for a, k in enumerate(t.plane_kind)
                if k == "THC")
        hist[p] = hist.get(p, 0) + 1
    out["B-3_leading_eps_census"] = (hist == {0: 162, 1: 126, 2: 36, 3: 36}, hist)

    # B-4  no repeated leg in any trilinear and no triple appears twice (the "no symmetry factor"
    #      premise of Sec.9.3)
    rep = sum(1 for t in sp.terms if len(set(t.legs)) != 3)
    dup = len(sp.terms) - len({tuple(sorted(t.legs)) for t in sp.terms})
    out["B-4_no_repeated_leg_no_duplicate_triple"] = (rep == 0 and dup == 0,
                                                      dict(repeated=rep, duplicates=dup))

    # B-5  the 4 eps_abc rows are present with their reason and carry N_t = 0
    dead = [t.term_id for t in m.dead]
    out["B-5_eps_abc_rows_carried"] = (len(dead) == 4 and len(m.live) == 356,
                                       dict(vanishing=dead, live=len(m.live)))

    # B-6  Z_I collapses bimodally at the isotropic point.  CONTRACT v2: the two VALUES are
    #      unchanged (0.0621755 = y^-2, 0.2493502 = y^-1) but the PARTITION moves -- W4 lifts the
    #      180 N=2-label rows from Sum n = -2 to -1, so the population is 63 / 195 where under the
    #      superseded W1(beta) it was 243 / 15.  [ref]'s collapse survives with the
    #      third partition {N=1} | {U + N=2} named by adopted_weight_rule.what_it_moved.
    y = np.array([4.010424] * 3)
    Z = np.exp(sp.n_adopted @ np.log(y))
    Zs = np.exp(sp.n_superseded @ np.log(y))
    def _hist(a):
        u, c = np.unique(np.round(a, 9), return_counts=True)
        return {f"{x:.9g}": int(n) for x, n in zip(u, c)}
    out["B-6_Z_bimodal_collapse"] = (len(set(np.round(Z, 6))) == 2 and _hist(Z) ==
                                     {"0.062175519": 63, "0.249350193": 195},
                                     dict(adopted_W4=_hist(Z), superseded_W1beta=_hist(Zs)))

    # B-7  V_D: U(1)^8 phase invariance, generator rescaling invariance, and the non-abelian
    #      block vanishing on a singlet-only configuration (sp2 checks F1, F5, F4)
    pts = build_points(sp.sp3)
    pt, _ = pts["P2_isotropic_matter"]
    ev = m.evaluate(pt)
    rng = np.random.default_rng(7)
    ph = rng.normal(size=8)
    Phi2 = pt.Phi * np.exp(1j * (sp.q_u1 @ ph))
    ev2 = m.evaluate(Point(pt.S, pt.T, Phi2))
    f1 = abs(ev2.V_D - ev.V_D) / ev.V_D
    # t_X -> 2 t_X rescales q_X by 2, k_X = 2 t.t by 4, and delta_GS^X = Tr Q_X/(96 pi^2) by 2,
    # so D_X doubles while g_X^2 quarters and V_D is unchanged (sp2 check F5).
    m5 = Model(sp, Params())
    m5.q = sp.q_u1.copy()
    m5.q[:, 0] *= 2.0
    m5.levels_u1 = sp.levels_u1.copy()
    m5.levels_u1[0] *= 4.0
    m5.delta_GS_X = sp.delta_GS_X * 2.0
    f5 = abs(m5.evaluate(pt).V_D - ev.V_D) / ev.V_D
    singlet = np.array([1.0 if all(abs(x) == 1 for x in r) else 0.0 for r in sp.reps])
    evs = m.evaluate(Point(pt.S, pt.T, pt.Phi * singlet))
    f4 = max(float(np.max(np.abs(v))) for v in evs.D_nonabelian.values())
    out["B-7_VD_invariances"] = (f1 < 1e-12 and f5 < 1e-12 and f4 == 0.0,
                                 dict(F1_U1_phase_rel=f1, F5_generator_rescale_rel=f5,
                                      F4_nonabelian_on_singlets=f4))

    # B-8  kappa_FI and the tree-level Re f_m reproduce sp2 Sec.3.1
    ref = [159.1552, 23.87328, 533.16992, 41587.25376, 1448.31232, 3342.2592, 79.5776, 119.3664]
    got = [m._re_f(pt, m.levels_u1[i], m.p.c_thresh[i]) for i in range(8)]   # C-9a: U(1)s are rows 0-7
    # the frozen table is quoted at Im S = 1.98944 (5 dp) while the test point is 1.989437,
    # so agreement is expected at the 1.5e-6 level, not to machine precision
    out["B-8_Re_f_m_tree_level"] = (max(abs(a - b) / b for a, b in zip(got, ref)) < 3e-6,
                                    dict(mine=got, frozen=ref,
                                         kappa_FI=ev.kappa_FI,
                                         kappa_frozen=0.12732374894736428))

    # B-9  D-flatness sanity: rank of the singlet charge matrix is 8, no fully neutral singlet
    Q = sp.q_u1[singlet.astype(bool)]
    out["B-9_singlet_charge_matrix"] = (Q.shape[0] == 135 and np.linalg.matrix_rank(Q) == 8
                                        and not np.any(np.all(Q == 0, axis=1)),
                                        dict(n=Q.shape[0], rank=int(np.linalg.matrix_rank(Q)),
                                             neutral=int(np.sum(np.all(Q == 0, axis=1)))))

    print(json.dumps({k: (v[0], v[1]) for k, v in out.items()}, indent=1, default=str))
    print("\nALL PASS:", all(v[0] for v in out.values()))
    return out


if __name__ == "__main__":
    main()
