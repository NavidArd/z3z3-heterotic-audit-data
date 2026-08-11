"""
Stage 1 (this project) — parse the rawest MSSM61 data on disk.

Source: orbifolder/data/orbifolder_raw_output.txt, lines 571247-581470
        (extracted verbatim to spectrum/mssm61_raw_block.txt).

Two independent listings live in that block:
  (A) the "summary" listing printed right after the gauge-group line, which is
      LEFT-CHIRAL ONLY (every entry carries the `_l` tag) -> already CPT-reduced;
  (B) the per-sector detail blocks (one chiral field per block), which carry BOTH
      `_l` and `_r` tags -> the CPT double-listing described in [ref] 5.18.

This script parses both and cross-checks them against each other.
No numbers are taken from any downstream/derived file.
"""
import re
import json
import os
from collections import defaultdict

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _pkg import data_path, out_path
RAW = data_path("mssm61_raw_block.txt")

# rep line, e.g.:  "    3 (  4, -3,  1,  1)_l  U(1) : (... )  F_41 "
REP_RE = re.compile(
    r"^\s*(\d+)\s*\(\s*(-?\d+),\s*(-?\d+),\s*(-?\d+),\s*(-?\d+)\)_(l|r)\s+U\(1\)\s*:\s*\((.*?)\)\s*(\S+)?\s*$"
)
SUMMARY_RE = re.compile(
    r"^\s*(\d+)\s*\(\s*(-?\d+),\s*(-?\d+),\s*(-?\d+),\s*(-?\d+)\)_(l|r)\s+U\(1\)\s*:\s*\((.*?)\)\s*$"
)
SECTOR_RE = re.compile(r"^\s*\((\d+),\s*(\d+)\)\s+twisted Sector\s+\((\d+),\s*(\d+)\)\s*\((.*?)\)")
LABEL_RE = re.compile(r"^\s*label:\s*(\S+)")
UNTW_RE = re.compile(r"^\s*untwisted Sector")


def parse():
    lines = open(RAW, encoding="utf-8", errors="replace").read().splitlines()

    # ---------- (A) summary listing ----------
    # runs from the "First U(1) is anomalous" line until the first "====" divider
    start = next(i for i, L in enumerate(lines) if "First U(1) is anomalous" in L)
    end = next(i for i, L in enumerate(lines) if i > start and L.startswith("/MSSM61/spectrum> ====="))
    summary = []
    for L in lines[start:end]:
        m = SUMMARY_RE.match(L)
        if m:
            summary.append(
                dict(
                    mult=int(m.group(1)),
                    rep=[int(m.group(k)) for k in (2, 3, 4, 5)],
                    chi=m.group(6),
                    u1=m.group(7).replace(" ", ""),
                )
            )

    # ---------- (B) per-sector detail blocks ----------
    fields = []
    cur_sector = None
    cur_label = None
    cur_wl = None
    for i, L in enumerate(lines[end:], start=end):
        if UNTW_RE.search(L):
            cur_sector = (0, 0)
            cur_wl = None
            continue
        ms = SECTOR_RE.search(L)
        if ms:
            cur_sector = (int(ms.group(1)), int(ms.group(2)))
            cur_wl = tuple(int(x) for x in ms.group(5).split(","))
            continue
        ml = LABEL_RE.match(L)
        if ml:
            cur_label = ml.group(1)
            continue
        m = REP_RE.match(L)
        if m and m.group(8):
            fields.append(
                dict(
                    mult=int(m.group(1)),
                    rep=[int(m.group(k)) for k in (2, 3, 4, 5)],
                    chi=m.group(6),
                    u1=m.group(7).replace(" ", ""),
                    name=m.group(8),
                    sector=cur_sector,
                    label=cur_label,
                    wilson=cur_wl,
                )
            )
    return summary, fields


def conj_u1(u1):
    out = []
    for t in u1.split(","):
        if "/" in t:
            n, d = t.split("/")
            n = -int(n)
            out.append(f"{n}/{d}")
        else:
            out.append(str(-int(t)))
    return ",".join(out)


if __name__ == "__main__":
    summary, fields = parse()
    print("summary entries:", len(summary), " total mult:", sum(s["mult"] for s in summary))
    print("detail blocks  :", len(fields), " total mult:", sum(f["mult"] for f in fields))
    print("  chirality tags in summary:", {s["chi"] for s in summary})
    from collections import Counter
    print("  chirality tags in detail :", Counter(f["chi"] for f in fields))
    print("  sectors:", sorted({(f["label"], f["sector"]) for f in fields}))
    # multiplicity distribution
    print("  summary mult histogram:", Counter(s["mult"] for s in summary))
    print("  detail  mult histogram:", Counter(f["mult"] for f in fields))
