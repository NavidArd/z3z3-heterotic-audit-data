"""Referee-4 Charge A step 2: independent audit of the SUPPORT of the 36 frozen Stage-5 loci.

Question: at each of the 36 refined SUSY-Minkowski loci of
``[ref]``, which of the 258 Basis-C matter labels carry a
non-zero VEV, and are they exclusively NON-ABELIAN SINGLETS?

Why it matters: the Stage-4/5 numerics use ONE complex scalar per chiral MULTIPLET (262 = 4 + 258
coordinates), not one per gauge COMPONENT.  If the support of a locus is confined to non-abelian
singlets, then -- because gauge invariance forbids any trilinear with exactly ONE non-abelian leg --
the F-terms of every non-abelian direction and every non-abelian D-term vanish identically at that
point, and the locus is an EXACT solution of the full component-level theory.  If a locus carries a
charged VEV at label level, its D-flatness in the full theory is NOT established by the label-level
computation.

Inputs (read-only, none modified):
  numerics/data/stage5/loci.npz            (36, 262) complex coordinates
  numerics/data/stage5/classify_B_loci.json  per-locus tags and measured maxD_na
  spectrum/sp1_map.json  or the sp3 term table, for the rep of each field

Output: printed table.  No file is written into the deposited data.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _pkg import data_path, numerics_code
numerics_code("stage4_impl_A")

npz = np.load(data_path("loci.npz"), allow_pickle=True)
Z = npz["z"]                      # (36, 262)
tags = npz["tag"]
cls = json.load(open(data_path("classify_B_loci.json")))

# --- rep of each of the 258 fields, via the frozen loader -----------------------------------
from loaders import load_charges  # noqa: E402

q, rep = load_charges()
N = 258
reps = [rep[i] for i in range(1, N + 1)]
is_singlet = np.array([all(abs(r) == 1 for r in rr) for rr in reps])
print(f"non-abelian singlets among the {N} Basis-C labels : {int(is_singlet.sum())}")
print(f"non-abelian CHARGED labels                        : {int((~is_singlet).sum())}")
print()

PHI0 = 4  # index of Phi_1 in the 262-vector
CUTS = [1e-12, 1e-10, 1e-8, 1e-6]

print(f"{'#':>3} {'tag':<40} {'|Phi|max':>10} {'act@1e-8':>9} "
      f"{'chargedAct@1e-12':>17} {'maxChargedAmp':>14} {'maxD_na':>10}")
summary = {}
for i in range(Z.shape[0]):
    phi = Z[i, PHI0:]
    a = np.abs(phi)
    charged = a[~is_singlet]
    row = cls[i]
    n_act = int((a > 1e-8).sum())
    n_ch = int((charged > 1e-12).sum())
    print(f"{i:>3} {str(tags[i]):<40} {a.max():>10.3e} {n_act:>9d} "
          f"{n_ch:>17d} {charged.max():>14.3e} {row['maxD_na']:>10.2e}")
    summary[str(tags[i])] = (n_ch, float(charged.max()), float(row["maxD_na"]))

print()
exact_zero = [t for t, v in summary.items() if v[1] == 0.0]
print(f"loci with EXACTLY zero amplitude on every non-abelian-charged label: "
      f"{len(exact_zero)} of {Z.shape[0]}")
nonzero = {t: v for t, v in summary.items() if v[1] != 0.0}
print(f"loci with a NON-ZERO charged amplitude: {len(nonzero)}")
for t, v in nonzero.items():
    print(f"   {t:<40} n_charged_active={v[0]:<4d} maxAmp={v[1]:.3e} maxD_na={v[2]:.2e}")
