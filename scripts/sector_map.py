"""Map the raw-block sector tags (T##/U) onto the T(k,l) labels used in the paper,
using the anchor fields whose T(k,l) sector is stated in
[ref] 2."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _pkg import data_path, dir_path, out_path  # noqa: F401
from mssm61_parse import parse_raw
_, detail = parse_raw()
by = {r["label"]: r.get("sector", "?") for r in detail if r["chir"] == "l"}
anchors = {"T(0,1)": ["F_16", "F_27", "F_38"], "T(0,2)": ["F_51", "F_67", "F_83", "F_54", "F_57"],
           "T(1,2)": ["F_109", "F_127", "F_145", "F_111", "F_112", "F_113"],
           "T(2,1)": ["F_152", "F_153", "F_157", "F_159", "F_172", "F_187"],
           "T(2,2)": ["F_203", "F_210", "F_224"], "U": ["F_4", "F_13", "F_14", "F_15"]}
for k, v in anchors.items():
    print("%-8s -> %s" % (k, ", ".join("%s@%s" % (l, by.get(l, "?")) for l in v)))
