"""Re-derive the deposited tables from the raw constructor output, and diff.

The four derived tables

    spectrum/mssm61_matter_modular_weights.md    258 per-field modular weights
    spectrum/sp1_map.json                        field roles and twisted classes
    u1_charges/sp2_vd.json                       U(1) generators, charges, V_D
    operators/sp3_vf_terms.json                  the 360 trilinears, per term

are deposited as data, but they are *derived* from `spectrum/mssm61_raw_block.txt` and
`operators/orbifolder_couplings/out_step3_all_trilinears.txt`.  This script runs the
generators that derive them, writing into `output/`, and then compares each regenerated
table with the deposited copy.

The comparison ignores free-text fields and compares everything else exactly: keys, list
lengths, and every number.  Prose is excluded because the deposited copies had their
internal document references replaced by the marker `[ref]` (README §5), which changes
text and nothing else.

Exit code 0 iff every table is reproduced.

    cd scripts && python regenerate_tables.py        # ~3 min
"""

import io
import json
import os
import subprocess
import sys

import _pkg  # noqa: F401  (package path resolution)
from _pkg import PKG, data_path, out_path

HERE = os.path.dirname(os.path.abspath(__file__))

GENERATORS = [
    ("parse_mssm61_raw.py", "parses the raw block: 516 listed states, 258 left-chiral"),
    ("stage3b_matter_kahler.py", "emits the 258-row modular-weight table"),
    ("sp1_blowup_matter_map.py", "emits the field-role and twisted-class map"),
    ("sp2_vd.py", "emits the U(1) generators, charge matrix and V_D structure"),
    ("sp3_extract.py", "emits the 360 trilinears with per-term data"),
]

# (deposited, regenerated)
TABLES = [
    ("mssm61_matter_modular_weights.md", "mssm61_matter_modular_weights.md"),
    ("sp1_map.json", "sp1_map.json"),
    ("sp2_vd.json", "sp2_vd.json"),
    ("sp3_vf_terms.json", "sp3_vf_terms.json"),
]

# Differences that are expected and benign, with the reason.
EXPECTED = {
    ".invariant_checks.I-22_adopted_rule_tag.weight_column_provenance"
    ".header_row_line_number":
        "the line number of the weight-table header inside the .md file; the deposited "
        "table carries a shorter, rewritten header than the one the generator emits",
}


def structural_diff(a, b, path="", out=None):
    """Every difference except between two strings."""
    out = [] if out is None else out
    if type(a) is not type(b):
        out.append((path, "type %s vs %s" % (type(a).__name__, type(b).__name__)))
    elif isinstance(a, dict):
        if set(a) != set(b):
            out.append((path, "keys differ: %s" % sorted(set(a) ^ set(b))[:5]))
        else:
            for k in a:
                structural_diff(a[k], b[k], path + "." + k, out)
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append((path, "length %d vs %d" % (len(a), len(b))))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                structural_diff(x, y, "%s[%d]" % (path, i), out)
    elif a != b and not isinstance(a, str):
        out.append((path, "%r vs %r" % (a, b)))
    return out


def rows(path):
    return [l for l in io.open(path, encoding="utf-8") if l.startswith("| F_")]


def main():
    print("re-deriving the four tables from the raw constructor output\n")
    for script, what in GENERATORS:
        r = subprocess.run([sys.executable, script], cwd=HERE,
                           capture_output=True, text=True, errors="replace")
        print("  %-6s %-28s %s" % ("OK" if r.returncode == 0 else "FAIL", script, what))
        if r.returncode != 0:
            print(r.stdout[-800:] + r.stderr[-800:])
            return 1

    print("\ncomparing each regenerated table with the deposited copy\n")
    bad = 0
    for dep_name, reg_name in TABLES:
        dep = data_path(dep_name)
        reg = os.path.join(PKG, "output", reg_name)
        if not os.path.exists(reg):
            print("  FAIL   %-38s not regenerated" % dep_name)
            bad += 1
            continue
        if dep_name.endswith(".md"):
            a, b = rows(dep), rows(reg)
            ok = a == b and len(a) == 258
            print("  %-6s %-38s %d data rows, identical=%s"
                  % ("OK" if ok else "FAIL", dep_name, len(a), a == b))
            bad += 0 if ok else 1
            continue
        A = json.load(io.open(dep, encoding="utf-8"))
        B = json.load(io.open(reg, encoding="utf-8"))
        d = structural_diff(A, B)
        unexpected = [(p, m) for p, m in d if p not in EXPECTED]
        print("  %-6s %-38s %d structural difference(s), %d unexpected"
              % ("OK" if not unexpected else "FAIL", dep_name, len(d), len(unexpected)))
        for p, m in d:
            if p in EXPECTED:
                print("           expected: %s -- %s" % (p.rsplit(".", 1)[-1], EXPECTED[p]))
        for p, m in unexpected[:5]:
            print("           %s : %s" % (p, m))
        bad += len(unexpected)

    print()
    if bad:
        print("TABLES NOT REPRODUCED")
        return 1
    print("ALL FOUR DERIVED TABLES RE-DERIVED FROM THE RAW OUTPUT")
    return 0


if __name__ == "__main__":
    sys.exit(main())
