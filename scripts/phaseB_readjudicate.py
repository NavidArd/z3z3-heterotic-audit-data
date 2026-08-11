"""
Re-adjudicate the three / Phase B near-misses (MSSM27, MSSM45, MSSM49)
under the CORRECTED hypercharge embeddings.

Phase B's per-model disqualifiers were stated at CreateCouplings level but every
one of them was read through a hypercharge (`catalogue/inputs/
hypercharge_identification.json`) that is now known to be an anomaly-blind fit.
MSSM49's disqualifier -- "net chiral d^c = 0, spectrum-level" -- is EXACTLY the
pathology that same fit produced for MSSM61 (referee-5 S1, S9), so it is the one
that has to be re-derived first.

This script re-runs, with the corrected `alpha` and nothing else changed:
  * the spectrum-level SM role census and chirality split (phaseB_audit
    semantics: a state is vector-like iff eaten in EVERY maximum point-group
    allowed pairing);
  * the exhaustive-CreateCouplings trilinear classification from the ALREADY
    ON-DISK orbifolder output `catalogue/near_miss_couplings/<M>/
    out_step3_all_trilinears.txt` (read-only; nothing under catalogue/ is
    written);
  * the frozen Phase B claims, restated side by side with the corrected result.

Usage:  python scripts/phaseB_readjudicate.py
Writes: data/phaseB_readjudication.json
"""

import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _pkg import PKG as ROOT, data_path, dir_path, out_path, load_json

from phaseB_audit import (left_states, match_states, chirality_split,  # noqa: E402
                          quark_block, lepton_block, Y_of)
from classify_trilinears_phaseB import parse_W, role_of                # noqa: E402

CORRECTED = data_path("hypercharge_corrected.json")
OUT = out_path("phaseB_readjudication.json")
ORBI = dir_path("catalogue/near_miss_couplings")
MODELS = ["MSSM27", "MSSM45", "MSSM49"]

FROZEN_CLAIM = {
    "MSSM27": "fails (c) on d^c: the chiral Q couples only to the single "
              "untwisted d^c F_18 -- no triplicated down leg",
    "MSSM45": "fails (b_lep): zero lepton Yukawas in the physical sigma = -1 "
              "orientation among all 428 W terms",
    "MSSM49": "fails (b_down): the allowed down coupling's d^c leg is "
              "vector-like; net chiral d^c = 0 under the model's unique valid "
              "hypercharge embedding -- vacuum-independent, spectrum-level",
}


def role_census(states, su3, su2, alpha):
    """Per orientation and role: candidate count, chiral count, labels."""
    out = {}
    for sgn in (+1, -1):
        spec = {"Q": (sgn * 3, 2, sgn / 6.0),
                "uc": (-sgn * 3, 1, -sgn * 2.0 / 3.0),
                "dc": (-sgn * 3, 1, sgn / 3.0),
                "L": (1, 2, -sgn * 0.5),
                "ec": (1, 1, float(sgn))}
        d = {}
        for role, (c3w, c2w, yw) in spec.items():
            cands = match_states(states, su3, su2, alpha, c3w, c2w, yw)
            a_c3 = -c3w if abs(c3w) == 3 else 1
            antis = match_states(states, su3, su2, alpha, a_c3, c2w, -yw)
            ch, _ = chirality_split(cands, antis)
            d[role] = {"n_candidates": len(cands), "n_antis": len(antis),
                       "n_chiral": len(ch),
                       "net": len(cands) - len(antis),
                       "chiral_labels": sorted(cands[j].label for j in ch),
                       "chiral_sectors": sorted(
                           {str(list(cands[j].sector)) for j in ch})}
        out[str(sgn)] = d
    return out


def classify(model, states_by_label, su3, su2, alpha):
    terms = parse_W(os.path.join(ORBI, model, "out_step3_all_trilinears.txt"))
    out = {"n_terms": len(terms), "up_type": [], "down_type": [],
           "lepton_type": []}
    census = defaultdict(int)
    for t in terms:
        done = False
        for sgn in (+1, -1):
            roles = [role_of(states_by_label[l], su3, su2, alpha, sgn) for l in t]
            if None in roles:
                continue
            rs = sorted(r for r in roles if r)
            trec = {"labels": t, "orientation": sgn, "roles": roles,
                    "sectors": [list(states_by_label[l].sector) for l in t]}
            if rs == ["Hu", "Q", "uc"]:
                out["up_type"].append(trec)
                census["up_type"] += 1
                done = True
            elif rs == ["LHd", "Q", "dc"]:
                out["down_type"].append(trec)
                census["down_type"] += 1
                done = True
            elif rs == ["LHd", "LHd", "ec"]:
                out["lepton_type"].append(trec)
                census["lepton_type"] += 1
                done = True
            if done:
                break
        if not done:
            census["other"] += 1
    out["census"] = dict(census)
    return out


def main():
    spectra = load_json(data_path("parsed_spectrum.json.gz"))
    sm = json.load(open(data_path("sm_identification_corrected.json"), encoding="utf-8", errors="replace"))
    corr = json.load(open(CORRECTED, encoding="utf-8", errors="replace"))
    old = json.load(open(data_path("hypercharge_identification.json"), encoding="utf-8", errors="replace"))

    report = {}
    for M in MODELS:
        su3, su2 = sm[M]["su3_pos"], sm[M]["su2_pos"]
        rec = {"model": M, "frozen_phaseB_claim": FROZEN_CLAIM[M],
               "su3_pos": su3, "su2_pos": su2,
               "corrected_status": corr[M]["status"],
               "beta_Y_exact": corr[M].get("beta_Y_exact"),
               "route1_sm_net_from_tool": corr[M].get("sm_net"),
               "superseded_fit_alpha": old.get(M, {}).get("alpha")}
        alpha = corr[M].get("alpha")
        if alpha is None:
            rec["verdict"] = "OBSTRUCTED — no derived embedding"
            report[M] = rec
            continue
        states = left_states(spectra[M])
        rec["n_left_chiral"] = len(states)
        rec["role_census_corrected"] = role_census(states, su3, su2, alpha)
        if old.get(M, {}).get("alpha"):
            rec["role_census_superseded_fit"] = role_census(
                states, su3, su2, old[M]["alpha"])
        rec["quark_block_corrected"] = quark_block(states, su3, su2, alpha)
        rec["lepton_block_corrected"] = lepton_block(states, su3, su2, alpha)
        sbl = {s.label: s for s in states}
        rec["trilinears_corrected"] = classify(M, sbl, su3, su2, alpha)
        report[M] = rec

    json.dump(report, open(OUT, "w"), indent=1, sort_keys=True)
    for M in MODELS:
        r = report[M]
        if "role_census_corrected" not in r:
            print(M, r.get("verdict"))
            continue
        print("=" * 72)
        print("%s  (corrected beta_Y = %s)" % (M, r["beta_Y_exact"]))
        print("  tool SMConfig net       :", r["route1_sm_net_from_tool"])
        for sgn in ("1", "-1"):
            d = r["role_census_corrected"][sgn]
            print("  sigma=%-3s corrected  " % sgn,
                  {k: (v["n_candidates"], v["n_chiral"], v["net"])
                   for k, v in d.items()}, " (n_cand, n_chiral, net)")
            if "role_census_superseded_fit" in r:
                d0 = r["role_census_superseded_fit"][sgn]
                print("  sigma=%-3s fit (old)  " % sgn,
                      {k: (v["n_candidates"], v["n_chiral"], v["net"])
                       for k, v in d0.items()})
        print("  trilinear census        :", r["trilinears_corrected"]["census"])
    print("\nwritten:", OUT)


if __name__ == "__main__":
    main()
