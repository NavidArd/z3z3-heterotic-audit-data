"""
The decisive computation for referee-5 charge 1.

Question
--------
The printed MSSM61 hypercharge  Y = sum_m alpha_m q^m  has  t_Y. t_1 = -3 and
dimension-weighted Tr Y = -36, i.e. it has a non-zero component along the unique
anomalous U(1) direction (Tr Q_m = 480 delta_{m1} on the 258 left-chiral
multiplets).  Under Green-Schwarz that direction is eaten: hypercharge would be
massive.  Is this an artefact of choosing the wrong representative inside the
affine family of embeddings that reproduce the Standard Model values, or is it
forced by the model?

Method (exact rationals throughout, fractions.Fraction)
------------------------------------------------------
Write  Y' = sum_m beta_m q^m.  Because the Gram t_m. t_n is exactly diagonal,
    t_{Y'}. t_1 = beta_1 (t_1. t_1) = 40 beta_1,
    Tr Y'        = beta_1 Tr Q_1     = 480 beta_1,
so BOTH the lattice-orthogonality condition and the trace condition reduce to the
single linear condition  beta_1 = 0.

For a constraint set C (a list of (field, required Y)) the admissible beta form
the affine space  {beta : q(f).beta = Y_f for all f in C}.  We compute it exactly
(particular solution + kernel basis) and then ask whether beta_1 = 0 is
attainable inside it.  Adding the row e_1 with right-hand side 0 and re-solving
decides this: it is attainable iff the augmented system is consistent.  If e_1
lies in the row space of the constraint matrix, e_1 = sum_f c_f q(f), then
beta_1 = sum_f c_f Y_f is FIXED by the Standard Model values alone and the
obstruction is exhibited by the certificate c.

Constraint sets examined
------------------------
  (c) FIT      -- the set actually used by the superseded least-squares fit
                  to produce alpha: the (1,1,3,2) quark doublets, the (1,1,-3,2)
                  states it treated as anti-Q_L, and the colour (anti)triplet
                  SU(2) singlets, each assigned its currently realised value.
  (b) APPENDIX -- every field of an SM gauge structure (SU(4)_hid and SU(3)_hid
                  both trivial), each holding its currently realised value.  This
                  is Paper 13 v3 Appendix C read as a per-field statement.
  (a) MINIMAL  -- only the coloured/weak-charged fields, i.e. the appendix set
                  minus the total-SM-singlet structure (1,1,1,1); the Y of a
                  complete singlet is not directly observable in the gauge
                  structure, so this is the weakest set that still fixes the
                  Standard Model quantum numbers of every charged state.
  (a0) QUARKS  -- only (1,1,3,2) and (1,1,-3,1): the minimal set that fixes
                  hypercharge on the quark sector at all.

Run from this directory.
"""

from fractions import Fraction as F

from mssm61_parse import (parse_raw, load_generators, load_alpha, dot, dim, t_of)

SM_STRUCT_KEY = lambda rep: (rep[0] == 1 and rep[1] == 1)


# ----------------------------------------------------------------- linear algebra
def rref(rows, rhs):
    """Exact reduced row echelon form of [rows | rhs].  Returns (R, b, pivots)."""
    R = [list(r) for r in rows]
    b = list(rhs)
    n = len(R[0]) if R else 0
    piv = []
    r = 0
    for c in range(n):
        p = next((i for i in range(r, len(R)) if R[i][c] != 0), None)
        if p is None:
            continue
        R[r], R[p] = R[p], R[r]
        b[r], b[p] = b[p], b[r]
        inv = F(1) / R[r][c]
        R[r] = [x * inv for x in R[r]]
        b[r] = b[r] * inv
        for i in range(len(R)):
            if i != r and R[i][c] != 0:
                f = R[i][c]
                R[i] = [x - f * y for x, y in zip(R[i], R[r])]
                b[i] = b[i] - f * b[r]
        piv.append(c)
        r += 1
        if r == len(R):
            break
    return R, b, piv


def solve_affine(rows, rhs, n=8):
    """Return (consistent, particular, kernel_basis)."""
    if not rows:
        return True, [F(0)] * n, [[F(1) if i == j else F(0) for i in range(n)]
                                  for j in range(n)]
    R, b, piv = rref(rows, rhs)
    for i in range(len(R)):
        if all(x == 0 for x in R[i]) and b[i] != 0:
            return False, None, None
    part = [F(0)] * n
    for i, c in enumerate(piv):
        part[c] = b[i]
    free = [c for c in range(n) if c not in piv]
    ker = []
    for fc in free:
        v = [F(0)] * n
        v[fc] = F(1)
        for i, c in enumerate(piv):
            v[c] = -R[i][fc]
        ker.append(v)
    return True, part, ker


# ----------------------------------------------------------------- report helper
def analyse(name, cons, gens, tdt, note=""):
    """cons: list of (label, q-vector, required Y)."""
    rows = [c[1] for c in cons]
    rhs = [c[2] for c in cons]
    ok, part, ker = solve_affine(rows, rhs)
    print("\n" + "=" * 74)
    print("CONSTRAINT SET %s   (%d field constraints)%s" % (name, len(cons),
                                                            "  " + note if note else ""))
    print("=" * 74)
    if not ok:
        print("  inconsistent -- no embedding at all reproduces these values")
        return
    print("  rank of constraint matrix : %d   kernel dimension : %d"
          % (8 - len(ker), len(ker)))
    if ker:
        print("  kernel basis (beta directions vanishing on every constrained field):")
        for v in ker:
            print("     ", [str(x) for x in v])
    nz = [v for v in ker if v[0] != 0]
    print("  kernel directions with non-zero component 1 : %d" % len(nz))

    ok2, part2, ker2 = solve_affine(rows + [[F(1)] + [F(0)] * 7], rhs + [F(0)])
    print("  ---> beta_1 = 0 attainable inside this family : %s" % ("YES" if ok2 else "NO"))
    if ok2:
        print("       one such solution beta' :", [str(x) for x in part2])
        print("       remaining freedom       : dim %d" % len(ker2))
    else:
        # exhibit the obstruction certificate: e_1 = sum_f c_f q(f)
        cert = certificate(rows, rhs)
        if cert is not None:
            c, val = cert
            print("       OBSTRUCTION CERTIFICATE: e_1 = sum_f c_f q(f) with")
            for (lab, _, y), cf in zip(cons, c):
                if cf != 0:
                    print("         c[%-8s] = %-12s  Y_f = %s" % (lab, str(cf), str(y)))
            print("       hence beta_1 = sum_f c_f Y_f = %s, identically, for every"
                  % str(val))
            print("       embedding reproducing these Standard Model values.")
    return ok2


def certificate(rows, rhs):
    """Find c with sum_f c_f q(f) = e_1; return (c, sum_f c_f Y_f)."""
    # solve A^T c = e_1  where A has rows q(f)
    nf = len(rows)
    AT = [[rows[f][m] for f in range(nf)] for m in range(8)]
    e1 = [F(1)] + [F(0)] * 7
    R, b, piv = rref(AT, e1)
    for i in range(len(R)):
        if all(x == 0 for x in R[i]) and b[i] != 0:
            return None
    c = [F(0)] * nf
    for i, col in enumerate(piv):
        c[col] = b[i]
    assert all(sum(c[f] * rows[f][m] for f in range(nf)) == (1 if m == 0 else 0)
               for m in range(8))
    return c, sum(c[f] * rhs[f] for f in range(nf))


# ----------------------------------------------------------------- main
def main():
    summary, detail = parse_raw()
    gens, tdt, k = load_generators()
    alpha, n = load_alpha(k)
    L = [r for r in detail if r["chir"] == "l"]

    for r in L:
        r["Y"] = sum(alpha[m] * r["q"][m] for m in range(8))

    # inventory of the SM gauge structures actually present
    from collections import defaultdict
    struct = defaultdict(list)
    for r in L:
        if SM_STRUCT_KEY(r["rep"]):
            struct[r["rep"]].append(r)
    print("Standard Model gauge structures present among the 258 (SU(4)_hid ="
          " SU(3)_hid = 1):")
    for rep in sorted(struct, key=lambda x: (-x[2], -x[3])):
        ys = sorted({str(r["Y"]) for r in struct[rep]})
        print("   %-16s  n = %3d   Y values realised: %s"
              % (str(rep), len(struct[rep]), ys))
    nonSM = [r for r in L if not SM_STRUCT_KEY(r["rep"])]
    print("   (%d further multiplets carry hidden SU(4)/SU(3) charge)" % len(nonSM))

    def cons_from(reps):
        out = []
        for rep in reps:
            for r in struct.get(rep, []):
                out.append((r["label"], r["q"], r["Y"]))
        return out

    quark_reps = [(1, 1, 3, 2), (1, 1, -3, 1), (1, 1, 3, 1), (1, 1, -3, 2)]
    charged_reps = [rep for rep in struct if rep != (1, 1, 1, 1)]
    all_reps = list(struct)

    analyse("(a0) QUARKS  (1,1,+-3,*) only", cons_from(quark_reps), gens, tdt)
    analyse("(a) MINIMAL  all non-singlet SM structures", cons_from(charged_reps),
            gens, tdt)
    analyse("(b) APPENDIX  every SM-structure field", cons_from(all_reps), gens, tdt)

    # (c) the set the original fit used
    fit_reps = [(1, 1, 3, 2), (1, 1, -3, 2), (1, 1, -3, 1), (1, 1, 3, 1)]
    analyse("(c) FIT  as in identify_hypercharge.py", cons_from(fit_reps), gens, tdt)

    # rank of the full 258 charge matrix, for the record
    ok, part, ker = solve_affine([r["q"] for r in L], [F(0)] * len(L))
    print("\nRank of the full 258 x 8 charge matrix: %d (kernel dim %d)"
          % (8 - len(ker), len(ker)))


if __name__ == "__main__":
    main()
