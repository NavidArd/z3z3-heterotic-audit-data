"""
Shared exact-rational parser for the MSSM61 raw orbifolder block, plus the eight
U(1) generators and the printed hypercharge embedding.

Everything is read from disk; nothing is hard-coded from memory except the
Standard Model hypercharge values themselves.

Sources
-------
spectrum/mssm61_raw_block.txt
    The raw `orbifolder` print-out for MSSM61.  It has two parts:
      * the SUMMARY block (between the '/MSSM61/spectrum>' prompt and the first
        '====' rule): one line per distinct left-chiral multiplet, of the form
            <mult> ( r4, r3, r3c, r2 )_l  U(1) : ( q1,..., q8 )
        These are the 258 left-chiral multiplets (sum of <mult>).
      * the DETAIL block: the same states re-listed sector by sector, each with a
        field label F_n (left-chiral) or bF_n (the CPT partner, printed '_r'),
        followed by the shifted left-moving weights.
u1_charges/sp2_vd.json :: B_u1_levels
    generators   -- the eight integer 16-vectors t_m
    gram_t_m_dot_t_n_diag -- t_m. t_m  (the Gram is exactly diagonal)
    level_matrix_diag     -- k_m = 2 t_m. t_m
u1_charges/superseded_fit/hypercharge_identification.json :: MSSM61.alpha
    the printed hypercharge embedding, as floats; rationalised here as
    alpha_m = n_m / k_m with n_m integral (the paper prints the same n_m).

Conventions fixed once [ref] 5.19(i)):
    * rep tuple order is (SU(4)_hid, SU(3)_hid, SU(3)_c, SU(2)_L), read off the
      gauge-group banner "SU(4) x SU(3) and SU(3) x SU(2)".
    * '_l' rows are the left-chiral half; '_r' rows in the DETAIL block are their
      CPT partners and are NOT independent degrees of freedom.
    * Y(f) = sum_m alpha_m q^m(f) = p_f. t_Y  with t_Y = sum_m alpha_m t_m.
"""

import json
import os
import re
from fractions import Fraction as F

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _pkg  # noqa: F401  (package path resolution)
from _pkg import PKG, data_path, dir_path, out_path, numerics_code
ROOT = PKG
RAW = data_path("mssm61_raw_block.txt")
SP2 = data_path("sp2_vd.json")
HYP = data_path("hypercharge_identification.json")

# (SU(4)_hid, SU(3)_hid, SU(3)_c, SU(2)_L)
I_SU4, I_SU3H, I_SU3C, I_SU2 = 0, 1, 2, 3

ROW = re.compile(
    r"^\s*(\d+)\s*\(\s*(-?\d+),\s*(-?\d+),\s*(-?\d+),\s*(-?\d+)\)_([lr])\s+"
    r"U\(1\)\s*:\s*\(([^)]*)\)\s*(?:(b?F_\d+))?\s*$"
)


def _frac(s):
    return F(s.strip())


def parse_raw():
    """Return (summary_rows, detail_rows).

    summary_rows : list of dicts for the SUMMARY block (all '_l'), keys
        mult (int), rep (4-tuple of int), chir ('l'), q (list of 8 Fraction)
    detail_rows  : same, plus label ('F_n' / 'bF_n') and sector info, for the
        per-sector DETAIL block.
    """
    lines = open(RAW, encoding="utf-8", errors="replace").read().split("\n")

    # SUMMARY block: everything before the first '====' rule.
    first_rule = next(i for i, l in enumerate(lines) if l.strip().startswith("=" * 10)
                      or "====" in l)
    summary, detail = [], []
    sector_label, sector_kind = None, None
    for i, line in enumerate(lines):
        if "Sector" in line and ("untwisted" in line or "twisted" in line):
            sector_kind = line.strip()
            sector_label = None
            continue
        m_lab = re.match(r"^\s*label:\s*(\S+)\s*$", line)
        if m_lab:
            sector_label = m_lab.group(1)
            continue
        m = ROW.match(line)
        if not m:
            continue
        rec = dict(
            mult=int(m.group(1)),
            rep=(int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))),
            chir=m.group(6),
            q=[_frac(x) for x in m.group(7).split(",")],
            label=m.group(8),
            sector=sector_label,
            kind=sector_kind,
            line_no=i + 1,
        )
        assert len(rec["q"]) == 8, line
        if i < first_rule:
            assert rec["chir"] == "l" and rec["label"] is None, line
            summary.append(rec)
        else:
            detail.append(rec)
    return summary, detail


def load_generators():
    """Return (t_m list of 16-vectors of Fraction, t_dot_t list, k list)."""
    d = json.load(open(SP2))["B_u1_levels"]
    gens = [[F(x) for x in g] for g in d["generators"]]
    tdt = [F(x) for x in d["gram_t_m_dot_t_n_diag"]]
    k = [F(x) for x in d["level_matrix_diag"]]
    assert all(k[m] == 2 * tdt[m] for m in range(8))
    return gens, tdt, k


def load_alpha(k):
    """Rationalise the printed float alpha as n_m / k_m; return (alpha, n)."""
    a_f = json.load(open(HYP))["MSSM61"]["alpha"]
    assert len(a_f) == 8
    n, alpha = [], []
    for a, kk in zip(a_f, k):
        v = a * float(kk)
        r = round(v)
        assert abs(v - r) < 1e-8, (a, kk, v)
        n.append(F(r))
        alpha.append(F(r) / kk)
    return alpha, n


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def dim(rep):
    """Total dimension of the four-factor representation (|entry| per factor)."""
    d = 1
    for r in rep:
        d *= abs(r)
    return d


def t_of(beta, gens):
    """t = sum_m beta_m t_m  in the 16-dimensional weight lattice."""
    return [sum(beta[m] * gens[m][i] for m in range(8)) for i in range(16)]


if __name__ == "__main__":
    summary, detail = parse_raw()
    gens, tdt, k = load_generators()
    alpha, n = load_alpha(k)
    print("summary rows          :", len(summary))
    print("sum of multiplicities :", sum(r["mult"] for r in summary))
    print("detail rows _l / _r   :",
          sum(1 for r in detail if r["chir"] == "l"),
          sum(1 for r in detail if r["chir"] == "r"))
    print("detail mult _l / _r   :",
          sum(r["mult"] for r in detail if r["chir"] == "l"),
          sum(r["mult"] for r in detail if r["chir"] == "r"))
    print("t_m. t_m             :", [str(x) for x in tdt])
    print("k_m                   :", [str(x) for x in k])
    print("n_m                   :", [str(x) for x in n])
    print("alpha_m               :", [str(x) for x in alpha])
    tY = t_of(alpha, gens)
    print("t_Y                   :", [str(x) for x in tY])
    print("t_Y. t_Y             :", dot(tY, tY), " k_Y = ", 2 * dot(tY, tY))
    print("t_Y. t_m             :", [str(dot(tY, gens[m])) for m in range(8)])
