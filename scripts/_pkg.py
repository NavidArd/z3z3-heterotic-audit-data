"""Path resolution for the Paper 13 reproduction package.

Every script in ``scripts/`` locates its inputs through this module, so that the
package is relocatable: the only assumption is that this file sits in
``<package>/scripts/``.  Nothing outside the package is ever read.

    data_path("mssm61_raw_block.txt")   ->  <package>/spectrum/mssm61_raw_block.txt
    out_path("prefilter.json")          ->  <package>/output/prefilter.json
    numerics_code("stage4_impl_A")      ->  <package>/numerics/code/stage4_impl_A

Regenerated artefacts are written to ``<package>/output/`` and never over the
deposited copies, so that a re-run can be diffed against the deposit.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)

#: directories searched by :func:`data_path`, in order
SEARCH = (
    "spectrum",
    "u1_charges",
    "u1_charges/orbifolder_confirm",
    "u1_charges/superseded_fit",
    "operators",
    "operators/orbifolder_couplings",
    "catalogue",
    "catalogue/orbifolder_distribution",
    "catalogue/orbifolder_distribution/Geometry",
    "catalogue/inputs",
    "catalogue/tables",
    "numerics/data",
    "numerics/data/stage5",
)


def data_path(name):
    """Absolute path of a deposited data file, found by basename."""
    for sub in SEARCH:
        p = os.path.join(PKG, sub.replace("/", os.sep), name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError("%s not found under %s" % (name, PKG))


def dir_path(rel):
    """Absolute path of a deposited directory, given package-relative ``rel``."""
    return os.path.join(PKG, rel.replace("/", os.sep))


def out_path(name):
    """Absolute path under ``<package>/output/``, creating the directory."""
    d = os.path.join(PKG, "output")
    if not os.path.isdir(d):
        os.makedirs(d)
    return os.path.join(d, name)


def open_text(path, encoding="utf-8", errors="replace"):
    """Open a deposited text file, transparently decompressing ``.gz``.

    Two of the raw tool outputs are deposited gzip-compressed because they are
    tens of megabytes uncompressed; every reader goes through this function so
    that the compression is invisible.
    """
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        path += ".gz"
    if path.endswith(".gz"):
        import gzip
        return gzip.open(path, "rt", encoding=encoding, errors=errors)
    return open(path, encoding=encoding, errors=errors)


def load_json(path):
    """``json.load`` on a deposited file, transparently decompressing ``.gz``."""
    import json
    with open_text(path) as fh:
        return json.load(fh)


def numerics_code(impl):
    """Put one of the twin implementations on ``sys.path`` and return its path."""
    p = os.path.join(PKG, "numerics", "code", impl)
    if p not in sys.path:
        sys.path.insert(0, p)
    return p


# scripts/ import each other by bare module name
if HERE not in sys.path:
    sys.path.insert(0, HERE)
