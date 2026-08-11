"""
Exact-rational parser for the 77-model orbifolder catalogue raw print-out.

Source (read-only, never modified):
    orbifolder/data/orbifolder_raw_output.txt
        The verbatim `orbifolder` 1.2.1 print-out for all 77 models of
        /orbifolder/Z3xZ3_1_1-1WL-77PatricksModels.txt in vev-configuration
        "TestConfig1".  spectrum/mssm61_raw_block.txt is a slice of this
        same file, so the conventions of scripts/
        mssm61_parse.py apply verbatim.

Per model the parser returns
    gauge_banner   the "Gauge group in vev-configuration..." string
    factors        list of N for the non-abelian SU(N) factors, in rep-vector order
    n_u1           number of U(1)s
    tr_Q_anom      the tool's printed anomalous trace (float), or None
    summary        one dict per distinct left-chiral multiplet in the SUMMARY block
                   (mult, rep, chir, q)   -- the anomaly/trace basis
    fields         one dict per labelled state of the DETAIL block
                   (label, rep, chir, q)
    weights        label -> list of 16-component shifted left-moving weights

Conventions [ref] 5.19(i), stated once):
  * the rep tuple order is the order of the SU(N) factors in the gauge-group
    banner, reading "A x B and C x D" left to right;
  * a row's chirality tag `_l` / `_r` is kept verbatim; CPT partners are NOT
    independent degrees of freedom;
  * every charge and every weight is an exact `fractions.Fraction`.

Usage:  python scripts/parse_catalog.py   (self-test)
"""

import os
import re
from fractions import Fraction as F

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _pkg import PKG as ROOT, data_path, open_text
RAW = data_path("orbifolder_raw_output.txt.gz")

PROMPT = re.compile(r"/(MSSM\w+)[>/]")
BANNER = re.compile(r'Gauge group in vev-configuration "TestConfig1":\s*(.+?)\s*$')
ANOM = re.compile(r"First U\(1\) is anomalous with tr Q_anom\s*=\s*(-?\d+\.\d+)")
# summary / detail row:  <mult> ( r1,..., rn )_l  U(1) : ( q1,..., qk )  [label]
ROW = re.compile(
    r"^\s*(\d+)\s*\(([^)]*)\)_([lr])\s+U\(1\)\s*:\s*\(([^)]*)\)\s*(b?F_\d+)?\s*$")
# weight row:  ( 8 comps ),  ( 8 comps ), ( rep )_c  label
WROW = re.compile(
    r"^\s*\(([^)]*)\),\s*\(([^)]*)\),\s*\(([^)]*)\)_([lr])\s+(b?F_\d+)\s*$")


def parse_factors(banner):
    """SU(N) factor sizes, in rep-vector order, from the gauge-group banner."""
    out = []
    for chunk in banner.split(" and "):
        for tok in chunk.split(" x "):
            m = re.match(r"^SU\((\d+)\)$", tok.strip())
            if m:
                out.append(int(m.group(1)))
    return out


def _fracs(s):
    return [F(x.strip()) for x in s.split(",")]


def parse_catalog(path=RAW):
    """Return {model: record}.  One pass over the raw print-out."""
    models = {}
    cur = None
    with open_text(path) as fh:
        for line in fh:
            m = PROMPT.search(line)
            if m:
                name = m.group(1)
                if name not in models:
                    models[name] = dict(model=name, gauge_banner=None, factors=None,
                                        n_u1=None, tr_Q_anom=None, summary=[],
                                        fields=[], weights={})
                cur = models[name]
            if cur is None:
                continue
            b = BANNER.search(line)
            if b and cur["gauge_banner"] is None:
                cur["gauge_banner"] = b.group(1)
                cur["factors"] = parse_factors(b.group(1))
            a = ANOM.search(line)
            if a and cur["tr_Q_anom"] is None:
                cur["tr_Q_anom"] = float(a.group(1))
            r = ROW.match(line)
            if r:
                rec = dict(mult=int(r.group(1)),
                           rep=tuple(int(x) for x in r.group(2).split(",")),
                           chir=r.group(3),
                           q=_fracs(r.group(4)),
                           label=r.group(5))
                if cur["n_u1"] is None:
                    cur["n_u1"] = len(rec["q"])
                if rec["label"] is None:
                    cur["summary"].append(rec)
                else:
                    cur["fields"].append(rec)
                continue
            w = WROW.match(line)
            if w:
                p = _fracs(w.group(1)) + _fracs(w.group(2))
                assert len(p) == 16
                cur["weights"].setdefault(w.group(5), []).append(p)
    return models


def dim(rep):
    d = 1
    for r in rep:
        d *= abs(r)
    return d


if __name__ == "__main__":
    M = parse_catalog()
    print("models parsed: %d" % len(M))
    bad = [k for k, v in M.items() if not v["summary"] or not v["weights"]]
    print("models with empty summary or weights:", bad)
    for name in ("MSSM0", "MSSM49", "MSSM61"):
        r = M[name]
        print("\n%s  %s" % (name, r["gauge_banner"]))
        print("  factors=%s  n_u1=%s  trQanom=%s  summary=%d rows (%d states)"
              " fields=%d  labels-with-weights=%d"
              % (r["factors"], r["n_u1"], r["tr_Q_anom"], len(r["summary"]),
                 sum(s["mult"] * dim(s["rep"]) for s in r["summary"]),
                 len(r["fields"]), len(r["weights"])))
        trQ = [sum(F(s["mult"] * dim(s["rep"])) * s["q"][i] for s in r["summary"])
               for i in range(r["n_u1"])]
        print("  Tr Q (dim-weighted over summary) =", [str(x) for x in trQ])
