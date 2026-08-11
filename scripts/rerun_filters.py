"""
Re-run the / Phase A flavour prefilter on the CORRECTED hypercharge
embeddings, and diff every per-model verdict against the frozen table.

The filter logic itself is NOT re-implemented: `scripts/prefilter.py`
is imported unchanged and only its hypercharge input is redirected to
`catalogue/hypercharge_corrected.json`.  Nothing under
the deposited catalogue/ tree is written; regenerated output goes to output/.

Note on the frozen validation harness: `prefilter.validate_mssm61` asserts the
MSSM61 outcomes.  Those assertions were written against the fitted
embedding; here they are EVALUATED AND RECORDED rather than allowed to abort the
run -- whether they still hold under the corrected embedding is itself part of
the result [ref] S9.2 predicts they
do: one up-type trilinear F_13 F_14 F_15, the three twisted down permutation
terms, the three lepton Yukawas).

Usage:  python scripts/rerun_filters.py
Writes: data/prefilter_corrected.json, data/filter_diff.json
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _pkg import load_json as _ldj, PKG as ROOT, data_path, out_path

import prefilter as pf              # noqa: E402

pf.HYPERCHARGE_FILE = data_path("hypercharge_corrected.json")
pf.SM_FILE = data_path("sm_identification_corrected.json")

OUT_JSON = out_path("prefilter_corrected.json")
DIFF_JSON = out_path("filter_diff.json")
FROZEN = data_path("prefilter_table_superseded.json")

KEYS = ("filter_a", "filter_b_down", "filter_b_lep", "filter_c", "filter_d")


def verdicts(rec):
    v = {"tier": rec.get("tier")}
    for k in KEYS:
        v[k] = rec.get(k, {}).get("pass") if isinstance(rec.get(k), dict) else None
    v["pass_abcd"] = rec.get("pass_abcd")
    return v


def main():
    spectra = _ldj(pf.SPECTRUM_FILE)
    sm = json.load(open(pf.SM_FILE, encoding="utf-8", errors="replace"))
    hy = json.load(open(pf.HYPERCHARGE_FILE, encoding="utf-8", errors="replace"))
    models = sorted(spectra.keys(), key=lambda x: int(x.replace("MSSM", "")))
    assert len(models) == 77, "expected 77 models, got %d" % len(models)

    rows = []
    for name in models:
        rec = pf.analyze_model(name, spectra[name], sm.get(name, {}), hy.get(name, {}))
        rows.append(rec)
        print("%-9s tier=%-17s a=%s b_down=%s b_lep=%s c=%s d=%s abcd=%s" % (
            name, rec["tier"],
            rec.get("filter_a", {}).get("pass", "-"),
            rec.get("filter_b_down", {}).get("pass", "-"),
            rec.get("filter_b_lep", {}).get("pass", "-"),
            rec.get("filter_c", {}).get("pass", "-"),
            rec.get("filter_d", {}).get("pass", "-"),
            rec.get("pass_abcd", "-")))

    by = {r["model"]: r for r in rows}
    m61 = by["MSSM61"]
    try:
        pf.validate_mssm61(m61)
        val = {"pass": True, "message": "MSSM61 assertions still hold"}
    except AssertionError as e:
        val = {"pass": False, "message": str(e)}
    print("\nMSSM61 frozen validation harness:", val)

    json.dump({"rows": rows, "mssm61_validation": val,
               "hypercharge_input": pf.HYPERCHARGE_FILE},
              open(OUT_JSON, "w"), indent=1, sort_keys=True)

    frozen = json.load(open(FROZEN, encoding="utf-8", errors="replace"))
    frows = frozen["models"] if isinstance(frozen, dict) and "models" in frozen else frozen
    fby = {r["model"]: r for r in frows}

    diff = {"models_changed": [], "per_model": {}, "flips_to_flavor_viable": [],
            "newly_evaluable": [], "newly_data_gap": []}
    for name in models:
        a, b = verdicts(fby.get(name, {})), verdicts(by[name])
        ch = {k: [a[k], b[k]] for k in b if a.get(k) != b[k]}
        diff["per_model"][name] = {"frozen": a, "corrected": b, "changed": ch}
        if ch:
            diff["models_changed"].append(name)
        if b["pass_abcd"] and not a.get("pass_abcd"):
            diff["flips_to_flavor_viable"].append(name)
        if a.get("tier") == "data_gap" and b["tier"] != "data_gap":
            diff["newly_evaluable"].append(name)
        if a.get("tier") != "data_gap" and b["tier"] == "data_gap":
            diff["newly_data_gap"].append(name)
    diff["n_changed"] = len(diff["models_changed"])
    diff["n_evaluable_corrected"] = sum(
        1 for n in models if by[n]["tier"] in ("full", "alpha_unvalidated"))
    diff["n_pass_abcd_corrected"] = sum(1 for n in models if by[n].get("pass_abcd"))
    json.dump(diff, open(DIFF_JSON, "w"), indent=1, sort_keys=True)

    print("\nchanged: %d models -> %s" % (diff["n_changed"], diff["models_changed"]))
    print("newly evaluable: %s" % diff["newly_evaluable"])
    print("newly data-gap : %s" % diff["newly_data_gap"])
    print("pass (a)&(b)&(c)&(d) under corrected embeddings: %d %s"
          % (diff["n_pass_abcd_corrected"], diff["flips_to_flavor_viable"]))
    print("written:", OUT_JSON, DIFF_JSON)


if __name__ == "__main__":
    main()
