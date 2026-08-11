"""
/ Phase B — classify the exhaustive CreateCouplings trilinear scans
for the three Phase A near-miss models (MSSM27, MSSM45, MSSM49).

Parses the full renormalizable superpotential W printed by the orbifolder
(catalogue/near_miss_couplings/<model>/out_step3_all_trilinears.txt,
`create coupling(F F F)` = every trilinear among all left-chiral multiplets,
full selection rules: point group, space group/fixed-point rules, R-charge,
non-abelian tensor products, all U(1)s — see the coupling-run outputs in operators/orbifolder_couplings/
[ref] for the precedent) and classifies every
term by its SM gauge structure under the program-canonical hypercharge
embedding (u1_charges/superseded_fit/hypercharge_identification.json) and observable
factor positions (catalogue/inputs/sm_identification.json).

Classification per term (both global orientations sigma = +/-1 reported):
  up_type      (s3,2)_{s/6} x (-s3,1)_{-2s/3} x (1,2)_{s/2}    hidden-singlet
  down_type    (s3,2)_{s/6} x (-s3,1)_{s/3}  x (1,2)_{-s/2}    hidden-singlet
  lepton_type  (1,2)_{-s/2} x (1,1)_{s}      x (1,2)_{-s/2}    hidden-singlet
  other        everything else (hidden-charged, singlet tri-couplings,...)

For each Yukawa-type term the chirality status of each leg is annotated from
the Phase B audit (output/phaseB_audit_regenerated.json chirality semantics:
a state is vector-like iff eaten in every maximum PG-allowed pairing).

Output: catalogue/near_miss_couplings/<model>/trilinear_classification.json
        + stdout summary answering the Phase B questions:
        (1) does a chiral top trilinear exist at full selection-rule level?
        (2) down/lepton trilinears: existence + structure (permutation /
            column / generic) over the generation index;
        (3) does the Phase A near-miss leg fail at coupling level too?

Usage:  python scripts/classify_trilinears_phaseB.py  (from F:\\physics)
"""

import json
import re
import sys
from collections import defaultdict

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phaseB_audit import (left_states, hid_singlet, Y_of, chirality_split,
                          match_states, Y_TOL)

from _pkg import load_json as _ldj, data_path as _dp, dir_path as _dirp
SPECTRUM_FILE = _dp("parsed_spectrum.json.gz")
SM_FILE = _dp("sm_identification.json")
HY_FILE = _dp("hypercharge_identification.json")
ORBI_DIR = _dirp("catalogue/near_miss_couplings")
MODELS = ["MSSM27", "MSSM45", "MSSM49"]


def parse_W(path):
    """Extract the trilinear term list [[F_a, F_b, F_c],...] from the
    orbifolder `print superpotential` block."""
    text = open(path, encoding="utf-8", errors="replace").read()
    m = re.search(r"\bW\s*=\s*(.*?)(?:\n/|\n\s*\n/)", text, re.S)
    if not m:
        raise RuntimeError("no W block found in %s" % path)
    block = m.group(1)
    terms = []
    for chunk in block.split("+"):
        labs = re.findall(r"F_\d+", chunk)
        if labs:
            terms.append(labs)
    return terms


def role_of(s, su3, su2, alpha, sgn):
    """SM role label of a hidden-singlet state under orientation sgn, or None."""
    if not hid_singlet(s, su3, su2):
        return None
    c3, c2 = s.rep[su3], abs(s.rep[su2])
    Y = Y_of(s, alpha)

    def eq(y):
        return abs(Y - y) < Y_TOL

    if c3 == sgn * 3 and c2 == 2 and eq(sgn / 6.0):
        return "Q"
    if c3 == -sgn * 3 and c2 == 1 and eq(-sgn * 2.0 / 3.0):
        return "uc"
    if c3 == -sgn * 3 and c2 == 1 and eq(sgn / 3.0):
        return "dc"
    if abs(c3) == 1 and c2 == 2 and eq(-sgn * 0.5):
        return "LHd"
    if abs(c3) == 1 and c2 == 2 and eq(sgn * 0.5):
        return "Hu"
    if abs(c3) == 1 and c2 == 1 and eq(float(sgn)):
        return "ec"
    return None


def main():
    spectra = _ldj(SPECTRUM_FILE)
    sm = json.load(open(SM_FILE, encoding="utf-8", errors="replace"))
    hy = json.load(open(HY_FILE, encoding="utf-8", errors="replace"))

    for model in MODELS:
        su3, su2 = sm[model]["su3_pos"], sm[model]["su2_pos"]
        alpha = hy[model]["alpha"]
        states = {s.label: s for s in left_states(spectra[model])}

        # chirality flags per role (same semantics as phaseB_audit dossiers)
        chiral = {}
        for sgn in (+1, -1):
            spec = {"Q": (sgn * 3, 2, sgn / 6.0),
                    "uc": (-sgn * 3, 1, -sgn * 2.0 / 3.0),
                    "dc": (-sgn * 3, 1, sgn / 3.0),
                    "ec": (1, 1, float(sgn))}
            for role, (c3w, c2w, yw) in spec.items():
                cands = match_states(list(states.values()), su3, su2, alpha,
                                     c3w, c2w, yw)
                a_c3 = -c3w if abs(c3w) == 3 else 1
                antis = match_states(list(states.values()), su3, su2, alpha,
                                     a_c3, c2w, -yw)
                ch, _ = chirality_split(cands, antis)
                for j, c in enumerate(cands):
                    chiral[(sgn, role, c.label)] = j in ch

        terms = parse_W("%s/%s/out_step3_all_trilinears.txt" % (ORBI_DIR, model))
        out = {"model": model, "n_terms": len(terms),
               "up_type": [], "down_type": [], "lepton_type": []}
        census = defaultdict(int)
        for t in terms:
            classified = False
            for sgn in (+1, -1):
                roles = [role_of(states[l], su3, su2, alpha, sgn) for l in t]
                rs = sorted(r for r in roles if r)
                if None in roles:
                    continue
                trec = {"labels": t, "orientation": sgn,
                        "sectors": [list(states[l].sector) for l in t],
                        "fixed_points": [list(states[l].fp) for l in t],
                        "roles": roles}
                if rs == ["Hu", "Q", "uc"]:
                    trec["chiral_legs"] = {
                        l: chiral.get((sgn, r, l), None)
                        for l, r in zip(t, roles) if r in ("Q", "uc")}
                    out["up_type"].append(trec)
                    census["up_type"] += 1
                    classified = True
                elif rs == ["LHd", "Q", "dc"]:
                    trec["chiral_legs"] = {
                        l: chiral.get((sgn, r, l), None)
                        for l, r in zip(t, roles) if r in ("Q", "dc")}
                    out["down_type"].append(trec)
                    census["down_type"] += 1
                    classified = True
                elif rs == ["LHd", "LHd", "ec"]:
                    trec["chiral_legs"] = {
                        l: chiral.get((sgn, "ec", l), None)
                        for l, r in zip(t, roles) if r == "ec"}
                    out["lepton_type"].append(trec)
                    census["lepton_type"] += 1
                    classified = True
                if classified:
                    break
            if not classified:
                census["other"] += 1
        out["census"] = dict(census)

        opath = "%s/%s/trilinear_classification.json" % (ORBI_DIR, model)
        json.dump(out, open(opath, "w"), indent=1)

        print("=" * 72)
        print("%s: %d trilinear W terms; census %s" %
              (model, len(terms), dict(census)))
        for cat in ("up_type", "down_type", "lepton_type"):
            print("  -- %s (%d)" % (cat, len(out[cat])))
            for trec in out[cat]:
                print("     s=%+d %s roles=%s sect=%s chiral=%s" % (
                    trec["orientation"], trec["labels"], trec["roles"],
                    trec["sectors"], trec.get("chiral_legs")))
        print("  saved:", opath)


if __name__ == "__main__":
    main()
