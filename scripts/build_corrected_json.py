"""
Merge routes 1 and 2 into the phase deliverable
    catalogue/hypercharge_corrected.json

Route 1 (`route1_hypercharge.json`) is the orbifolder's own SM analysis, read
back and re-verified exactly.  Route 2 (`route2_hypercharge.json`) is the
offline reproduction of `CAnalyseModel::SM_GetHypercharges` over the E8 x E8
root system.  Per model the two must produce the SAME embedding; a disagreement
is a finding, never an average [ref] S2, outcome H-3).

The record schema deliberately mirrors
`u1_charges/superseded_fit/hypercharge_identification.json` in the one field the [ref]
filters read -- `alpha` (floats, Y = alpha. q) -- plus `n_valid`, so that
`scripts/prefilter.py` can consume it unchanged.  The old fit file is
never modified; it stands as the DATA-GAP S1 record.

Usage:  python scripts/build_corrected_json.py
"""

import json
import os
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)
from _pkg import PKG as ROOT, data_path, out_path
R1 = data_path("route1_hypercharge.json")
R2 = data_path("route2_hypercharge.json")
OLD = data_path("hypercharge_identification.json")
SMID = data_path("sm_identification.json")
OUT = out_path("hypercharge_corrected.json")
SMOUT = out_path("sm_identification_corrected.json")


def main():
    r1 = json.load(open(R1, encoding="utf-8", errors="replace"))
    r2 = json.load(open(R2, encoding="utf-8", errors="replace")) if os.path.exists(R2) else {}
    old = json.load(open(OLD, encoding="utf-8", errors="replace"))
    smid = json.load(open(SMID, encoding="utf-8", errors="replace"))
    out = {}
    for M, a in sorted(r1.items(), key=lambda kv: (len(kv[0]), kv[0])):
        rec = {"model": M,
               "provenance": ("derived: orbifolder 1.2.1 CAnalyseModel::"
                              "SM_GetHypercharges (route 1, primary) + offline "
                              "E8xE8 SU(5) reproduction (route 2, cross-check)"),
               "route1_status": a["status"],
               "checks": a.get("checks"),
               "gauge_banner": a.get("gauge_banner"),
               "factors": a.get("factors"),
               "n_u1": a.get("n_u1"),
               "tr_Q_anom": a.get("tr_Q_anom"),
               "anomalous_u1_indices": a.get("anomalous_u1_indices"),
               "flip_applied": a.get("flip_applied"),
               "colour_orientation": a.get("colour_orientation"),
               "beta_Y_exact": a.get("alpha"),
               "t_Y": a.get("t_Y"),
               "t_Y_sq": a.get("t_Y_sq"),
               "k_Y": a.get("k_Y"),
               "t_Y_dot_t_m": a.get("t_Y_dot_t_m"),
               "Tr_Y": a.get("Tr_Y"), "Tr_Y3": a.get("Tr_Y3"),
               "Tr_Y_TG2": a.get("Tr_Y_TG2"),
               "sm_net": a.get("sm_net"),
               "smconfig_values": a.get("smconfig_values"),
               "su5_origin": a.get("su5_origin"),
               "notes": list(a.get("notes", []))}

        # route agreement
        b = r2.get(M)
        rec["route2_status"] = b["status"] if b else "NOT_RUN"
        if b:
            rec["route2_B0_generators_reproduce_charges"] = \
                b.get("B0_printed_generators_reproduce_charges")
            gs = b.get("gs_orthogonal", [])
            rec["route2_n_candidates"] = b.get("n_candidates")
            rec["route2_n_gs_orthogonal"] = b.get("n_gs_orthogonal")
            rec["route2_alpha"] = [g["alpha"] for g in gs]
            rec["route2_rep_pos"] = [g["rep_pos"] for g in gs]
            a_alpha = a.get("alpha")
            if a_alpha is None:
                rec["routes_agree"] = None
            else:
                neg = [str(-F(x)) for x in a_alpha]
                rec["routes_agree"] = any(g["alpha"] == a_alpha or g["alpha"] == neg
                                          for g in gs)
                rec["routes_agree_up_to_sign_only"] = any(
                    g["alpha"] == neg for g in gs) and not any(
                    g["alpha"] == a_alpha for g in gs)
            # independent check of the observable-factor positions on disk
            sm = smid.get(M, {})
            disk = [sm.get("su3_pos"), sm.get("su2_pos")]
            rec["sm_identification_on_disk"] = disk
            poss = [list(p) for p in rec["route2_rep_pos"]]
            rec["route2_rep_pos_matches_disk"] = bool(poss) and disk in poss
            # uniqueness AT the observable factor pair the filters actually use
            at_disk = set()
            for g in gs:
                if list(g["rep_pos"]) != disk:
                    continue
                al = [F(x) for x in g["alpha"]]
                lead = next((x for x in al if x != 0), F(1))
                if lead < 0:
                    al = [-x for x in al]
                at_disk.add(tuple(str(x) for x in al))
            rec["route2_n_gs_at_disk_positions_up_to_sign"] = len(at_disk)
            rec["route2_n_gs_up_to_sign"] = b.get("n_gs_orthogonal_up_to_sign")
            # WHICH observable SU(3) x SU(2) the derived hypercharge belongs to:
            # the rep positions of the route-2 candidate that equals route 1's
            # embedding.  This is an independent determination of the observable
            # factor pair and is compared against sm_identification.json above.
            match_pos = sorted({tuple(g["rep_pos"]) for g in gs
                                if a_alpha is not None
                                and g["alpha"] in (a_alpha, neg)})
            rec["observable_positions_derived"] = [list(p) for p in match_pos]
            rec["observable_positions_unique"] = (len(match_pos) == 1)
        else:
            rec["routes_agree"] = None

        # what the filters consume
        if a.get("alpha_float") is not None and a["status"] == "OK":
            rec["alpha"] = a["alpha_float"]
            rec["n_valid"] = 1
            rec["status"] = "DERIVED_OK"
        else:
            rec["alpha"] = None
            rec["n_valid"] = 0
            rec["status"] = "OBSTRUCTED"
            rec["error"] = a["status"]

        # the superseded fit, for the record (never modified on disk)
        o = old.get(M, {})
        rec["superseded_fit_alpha"] = o.get("alpha")
        rec["superseded_fit_n_valid"] = o.get("n_valid")
        rec["superseded_fit_error"] = o.get("error")
        out[M] = rec

    # ---- corrected observable-factor positions -----------------------------
    # `catalogue/inputs/sm_identification.json` chose the observable SU(3) x SU(2)
    # independently of the hypercharge.  Route 2 determines, for each model, the
    # factor pair the DERIVED hypercharge actually belongs to.  Where the two
    # differ, using the disk pair with the corrected alpha would identify roles
    # under a gauge factor the hypercharge does not gauge -- so a corrected
    # override file is written here (the disk file is never modified).
    smid_out, moved = {}, []
    for M, o in smid.items():
        rec = dict(o)
        d = out.get(M, {})
        pos = d.get("observable_positions_derived") or []
        if len(pos) == 1 and [o.get("su3_pos"), o.get("su2_pos")] != pos[0]:
            rec["su3_pos_original_on_disk"] = o.get("su3_pos")
            rec["su2_pos_original_on_disk"] = o.get("su2_pos")
            rec["su3_pos"], rec["su2_pos"] = pos[0]
            rec["corrected_by"] = ("hypercharge_reextraction route 2: the "
                                   "derived SU(5)-normalised GS-orthogonal "
                                   "hypercharge gauges this factor pair")
            moved.append(M)
        smid_out[M] = rec
    json.dump(smid_out, open(SMOUT, "w"), indent=1, sort_keys=True)

    json.dump(out, open(OUT, "w"), indent=1, sort_keys=True)
    print("observable-factor positions corrected for %d models: %s"
          % (len(moved), moved))
    ok = [m for m, v in out.items() if v["status"] == "DERIVED_OK"]
    agree = [m for m, v in out.items() if v.get("routes_agree") is True]
    dis = [m for m, v in out.items() if v.get("routes_agree") is False]
    print("models: %d; DERIVED_OK: %d; routes agree: %d; disagree: %d"
          % (len(out), len(ok), len(agree), len(dis)))
    if dis:
        print("  DISAGREEMENTS (H-3):", dis)
    print("written:", OUT)


if __name__ == "__main__":
    main()
