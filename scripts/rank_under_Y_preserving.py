"""Referee-6 §6, quantified: the hidden mass-matrix rank ceilings when the vev is required
to preserve the OBSERVABLE gauge group, not merely the hidden one.

sec:decoupling admits any HIDDEN-NEUTRAL vev.  App. B shows many hidden-neutral fields carry
hypercharge.  This recomputes the renormalizable-order structural (term) rank of M_SU(4) and
M_SU(3) under three successively stronger conditions on the vev-carrying leg:

  (a) hidden-gauge singlet                          <- the paper's stated condition
  (b) hidden-gauge singlet AND Y = 0                <- also preserves U(1)_Y
  (c) full Standard Model singlet (SU(3)_c, SU(2)_L, U(1)_Y trivial) AND hidden singlet

Structural rank = maximum bipartite matching on the support (the generic rank of a matrix
with that support; it is an UPPER bound on the realised rank, per sec:W360).

Sources (read-only): operators/sp3_vf_terms.json, spectrum/mssm61_raw_block.txt
"""
import json, os, sys
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _pkg import data_path, dir_path, out_path  # noqa: F401
import mssm61_parse as P  # noqa: E402

terms = json.load(open(data_path("sp3_vf_terms.json")))["terms"]
summary, detail = P.parse_raw()
gens, tdt, k = P.load_generators()
beta = [F(x) / k[m] for m, x in enumerate((0, -2, 0, 0, 26, -20, 2, 2))]

I4, I3H, I3C, I2 = P.I_SU4, P.I_SU3H, P.I_SU3C, P.I_SU2
info = {}
for r in detail:
    if r["label"] and r["label"].startswith("F_"):
        info[r["label"]] = (r["rep"], sum(beta[m] * r["q"][m] for m in range(8)))
assert len(info) == 258

# four terms vanish identically by epsilon_abc (eq:epsilonzeros)
EPS_ZERO = {("F_2", "F_3", "F_4"), ("F_7", "F_8", "F_9"),
            ("F_5", "F_6", "F_11"), ("F_13", "F_14", "F_15")}


def hid_singlet(rep):
    return abs(rep[I4]) == 1 and abs(rep[I3H]) == 1


def y_neutral(y):
    return y == 0


def sm_singlet(rep, y):
    return abs(rep[I3C]) == 1 and abs(rep[I2]) == 1 and y == 0


def hopcroft(edges, L, R):
    """max bipartite matching, simple Kuhn's algorithm."""
    adj = {l: set() for l in L}
    for a, b in edges:
        adj[a].add(b)
    match = {}
    def try_k(u, seen):
        for v in adj[u]:
            if v in seen:
                continue
            seen.add(v)
            if v not in match or try_k(match[v], seen):
                match[v] = u
                return True
        return False
    n = 0
    for u in L:
        if try_k(u, set()):
            n += 1
    return n


def slots(factor):
    """(row_slots, col_slots) for the given hidden factor: one slot per (field, cross-index)."""
    rows, cols = [], []
    for lab, (rep, y) in info.items():
        n = rep[factor]
        if abs(n) != (4 if factor == I4 else 3):
            continue
        other = I3H if factor == I4 else I4
        mult = abs(rep[other])          # eq:crossfactor weight
        tgt = rows if n > 0 else cols
        for c in range(mult):
            tgt.append((lab, c))
    return rows, cols


for factor, name, dimn in ((I4, "SU(4)_hid", 4), (I3H, "SU(3)_hid", 3)):
    rows, cols = slots(factor)
    print(f"\n=== {name} ===")
    print(f"  fundamental slots {len(rows)}   antifundamental slots {len(cols)}")
    for cond, lab in ((lambda rep, y: hid_singlet(rep), "(a) hidden-singlet vev  [paper's condition]"),
                      (lambda rep, y: hid_singlet(rep) and y_neutral(y),
                       "(b) hidden-singlet AND Y=0 vev"),
                      (lambda rep, y: hid_singlet(rep) and sm_singlet(rep, y),
                       "(c) full SM-singlet vev")):
        edges = set()
        used = set()
        for t in terms:
            legs = t["legs"]
            if tuple(legs) in EPS_ZERO:
                continue
            if any(l not in info for l in legs):
                continue
            reps = [info[l][0] for l in legs]
            pos = [i for i, r in enumerate(reps) if r[factor] == (dimn)]
            neg = [i for i, r in enumerate(reps) if r[factor] == (-dimn)]
            if len(pos) != 1 or len(neg) != 1:
                continue
            rest = [i for i in range(3) if i not in pos + neg]
            if len(rest) != 1:
                continue
            srep, sy = info[legs[rest[0]]]
            if not cond(srep, sy):
                continue
            used.add((t["term_id"], legs[rest[0]], str(sy)))
            other = I3H if factor == I4 else I4
            for a in range(abs(reps[pos[0]][other])):
                for b in range(abs(reps[neg[0]][other])):
                    edges.add(((legs[pos[0]], a), (legs[neg[0]], b)))
        r = hopcroft(sorted(edges), sorted(rows), sorted(cols)) if edges else 0
        print(f"  {lab:<45} structural rank <= {r:>2}   ({len(used)} contributing trilinears)")
        if used and len(used) <= 8:
            for u in sorted(used):
                print(f"        {u[0]}  vev leg {u[1]}  Y={u[2]}")

print()
print("b_L consequences (b_L = 3C_2 - sum_R T_R n_R^light, sextets retained):")
for r4 in (9, 8):
    print(f"   SU(4): rank {r4} -> sum T = {16-r4}, b_L = {12-(16-r4)}")
for r3 in (1, 0):
    print(f"   SU(3): rank {r3} -> sum T = {13-r3}, b_L = {9-(13-r3)}")
