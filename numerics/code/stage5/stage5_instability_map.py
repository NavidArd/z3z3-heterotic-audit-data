"""Stage 5 -- WHERE the Phi = 0 instability lives.

At `Phi = 0` the canonical Hessian is pure D-term (`d^2 V_F == 0` exactly) and the 516 matter
eigenvalues are `m_I^2 = g_X^2 kappa_FI q_I^X`, each complex field contributing twice.  The sign is
therefore carried ENTIRELY by `sign(q_I^X)`, so the sign census is a property of the whole `Phi = 0`
locus and not of a point.  This module resolves the 91 tachyonic complex directions by
non-abelian rep, by twisted sector, and against the D-flat support the search actually uses.
Writes numerics/data/stage5/instability_map.json
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import collections                                                     # noqa: E402
import json                                                            # noqa: E402
import sys                                                             # noqa: E402
import numpy as np                                                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "stage4_impl_B")))
DATA5 = os.path.normpath(os.path.join(HERE, "..", "..", "data", "stage5"))
from frozen_inputs import load_spectrum                                # noqa: E402

spec = load_spectrum(adopted_rule="W4")
reps = np.array(spec.reps)
singlet = np.all(np.abs(reps) == 1, axis=1)
qX = spec.q_u1[:, 0]
sec = list(spec.sectors) if hasattr(spec, "sectors") else [""] * len(qX)

out = dict(n_fields=len(qX), n_singlets=int(singlet.sum()),
           qX_census=dict(neg=int((qX < 0).sum()), zero=int((qX == 0).sum()),
                          pos=int((qX > 0).sum())),
           real_direction_census=dict(neg=int(2 * (qX < 0).sum()),
                                      zero_from_matter=int(2 * (qX == 0).sum()),
                                      pos=int(2 * (qX > 0).sum())))
neg = qX < 0
out["tachyonic_by_gauge_class"] = dict(
    non_abelian_singlet=int((neg & singlet).sum()),
    non_abelian_charged=int((neg & ~singlet).sum()))
out["tachyonic_by_sector"] = dict(collections.Counter(
    [str(sec[i]) for i in np.flatnonzero(neg)]))
out["all_by_sector"] = dict(collections.Counter([str(s) for s in sec]))
out["qX_values_negative"] = sorted(set(float(x) for x in qX[neg]))
out["distinct_qX"] = len(set(float(x) for x in qX))
# the LP support the search lands on: does it use only q_X < 0 singlets?
d = np.load(os.path.join(DATA5, "loci.npz"), allow_pickle=True) if os.path.exists(
    os.path.join(DATA5, "loci.npz")) else None
if d is not None:
    sup = []
    for z in d["z"]:
        a = np.abs(z[4:])
        on = a > 1e-6 * max(a.max(), 1e-300)
        sup.append(dict(n_on=int(on.sum()), n_on_qXneg=int((on & neg).sum()),
                        n_on_qXpos=int((on & (qX > 0)).sum()),
                        n_on_qX0=int((on & (qX == 0)).sum()),
                        n_on_nonsinglet=int((on & ~singlet).sum())))
    out["locus_supports"] = sup
with open(os.path.join(DATA5, "instability_map.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "locus_supports"}, indent=1))
