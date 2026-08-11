"""
Exhaustive structure-level search: is ANY Green-Schwarz-orthogonal hypercharge
embedding compatible with Paper 13 v3's Appendix C table?

kernel_solve.py showed that once the Y VALUE of each individual field is frozen
at what the printed alpha gives it, the embedding is unique (rank 8 already on
the quark sector), so beta_1 = -3/40 is forced.  But Appendix C is a
STRUCTURE-level statement: it says only that the values realised on each gauge
structure lie in the Standard Model list.  Which particular (1,1,-3,1) state is
u^c (-2/3) and which is d^c (+1/3) is not fixed by the table, and a different
assignment gives a different right-hand side and hence a different embedding.
This script decides, exhaustively and over exact rationals, whether any
assignment admits beta_1 = 0.

Allowed value sets (deliberately the LOOSEST reading of Appendix C, including
both global orientations Y -> -Y and 3 <-> 3bar, so that a negative result is
not an artefact of a sign convention):

    (1,1, 3,2) and (1,1,-3,2)   Y in {+1/6, -1/6}
    (1,1, 3,1) and (1,1,-3,1)   Y in {+2/3, -2/3, +1/3, -1/3}
    (1,1, 1,2)                  Y in {+1/2, -1/2}
    (1,1, 1,1)                  Y in {0, +1, -1}

Fields carrying hidden SU(4)/SU(3) charge are left unconstrained, exactly as in
Appendix C, which tabulates only the Standard Model structures.

Algorithm.  Maintain the affine solution space for beta as (particular solution,
kernel basis) over Q.  Fields are processed one at a time.  If q(f) is orthogonal
to the whole current kernel then Y(f) is already determined and we simply test
membership in the allowed set; otherwise Y(f) is a free coordinate and we branch
over the allowed values, each branch reducing the kernel dimension by one.  The
branching therefore has depth at most 7 (8 minus the beta_1 = 0 row), so the
search is genuinely exhaustive, not a sample.

Two runs are performed:
    CONTROL   -- no beta_1 = 0 row.  Must recover the printed alpha, which
                 validates the search and the allowed-value sets.
    GS        -- with the beta_1 = 0 row.  This is the question.

Run from this directory.
"""

import itertools
from fractions import Fraction as F

from mssm61_parse import parse_raw, load_generators, load_alpha, dot, dim, t_of
from kernel_solve import solve_affine

ALLOWED = {
    (1, 1, 3, 2): [F(1, 6), F(-1, 6)],
    (1, 1, -3, 2): [F(1, 6), F(-1, 6)],
    (1, 1, 3, 1): [F(2, 3), F(-2, 3), F(1, 3), F(-1, 3)],
    (1, 1, -3, 1): [F(2, 3), F(-2, 3), F(1, 3), F(-1, 3)],
    (1, 1, 1, 2): [F(1, 2), F(-1, 2)],
    (1, 1, 1, 1): [F(0), F(1), F(-1)],
}


def project(part, ker, q):
    """Return (fixed_value or None, coefficients of q on the kernel basis)."""
    coeffs = [dot(q, kv) for kv in ker]
    if all(c == 0 for c in coeffs):
        return dot(q, part), coeffs
    return None, coeffs


def restrict(part, ker, q, y):
    """Impose q.beta = y on the affine space (part, ker).  Returns new (part,ker)
    or None if inconsistent."""
    coeffs = [dot(q, kv) for kv in ker]
    cur = dot(q, part)
    if all(c == 0 for c in coeffs):
        return (part, ker) if cur == y else None
    j = next(i for i, c in enumerate(coeffs) if c != 0)
    # solve for the j-th kernel coordinate
    kj, cj = ker[j], coeffs[j]
    shift = (y - cur) / cj
    newpart = [a + shift * b for a, b in zip(part, kj)]
    newker = []
    for i, kv in enumerate(ker):
        if i == j:
            continue
        f = coeffs[i] / cj
        newker.append([a - f * b for a, b in zip(kv, kj)])
    return newpart, newker


def search(fields, part0, ker0, node_cap=5_000_000):
    """Depth-first exhaustive search.  Returns list of solutions (part, ker)."""
    sols = []
    nodes = [0]

    def rec(i, part, ker):
        nodes[0] += 1
        if nodes[0] > node_cap:
            raise RuntimeError("node cap exceeded")
        if i == len(fields):
            sols.append((part, ker))
            return
        r = fields[i]
        q, allowed = r["q"], ALLOWED[r["rep"]]
        fixed, _ = project(part, ker, q)
        if fixed is not None:
            if fixed in allowed:
                rec(i + 1, part, ker)
            return
        for y in allowed:
            nxt = restrict(part, ker, q, y)
            if nxt is not None:
                rec(i + 1, nxt[0], nxt[1])

    rec(0, part0, ker0)
    return sols, nodes[0]


def main():
    summary, detail = parse_raw()
    gens, tdt, k = load_generators()
    alpha, n = load_alpha(k)
    L = [r for r in detail if r["chir"] == "l"]
    sm = [r for r in L if r["rep"] in ALLOWED]
    print("Standard Model-structure fields constrained : %d of 258" % len(sm))

    # order: fields whose charge vectors are most likely to pin dimensions first,
    # i.e. the structures with the fewest allowed values.
    sm.sort(key=lambda r: (len(ALLOWED[r["rep"]]), int(r["label"][2:])))

    full_id = [[F(1) if i == j else F(0) for i in range(8)] for j in range(8)]

    for tag, extra_rows, extra_rhs in [
        ("CONTROL (no GS condition)", [], []),
        ("GS-ORTHOGONAL (beta_1 = 0)", [[F(1)] + [F(0)] * 7], [F(0)]),
    ]:
        ok, part, ker = solve_affine(extra_rows, extra_rhs) if extra_rows else \
            (True, [F(0)] * 8, full_id)
        sols, nodes = search(sm, part, ker)
        print("\n" + "=" * 74)
        print("%s : %d solution branch(es)   [%d search nodes]"
              % (tag, len(sols), nodes))
        print("=" * 74)
        uniq = []
        for p, kk in sols:
            key = (tuple(p), tuple(tuple(v) for v in kk))
            if key not in uniq:
                uniq.append(key)
        seen = set()
        for p, kk in sols:
            if len(kk) != 0:
                print("  residual freedom dim %d at particular solution %s"
                      % (len(kk), [str(x) for x in p]))
            key = tuple(p)
            if key in seen:
                continue
            seen.add(key)
            tY = t_of(list(p), gens)
            trY = sum(dim(r["rep"]) * dot(r["q"], list(p)) for r in L)
            print("  beta = %s" % [str(x) for x in p])
            print("        t_Y.t_1 = %s   Tr Y = %s   k_Y = 2 t_Y^2 = %s"
                  % (dot(tY, gens[0]), trY, 2 * dot(tY, tY)))
            print("        equals printed alpha : %s" % (list(p) == alpha))
        if not sols:
            print("  NO SOLUTION.  No embedding orthogonal to the anomalous")
            print("  direction assigns Standard Model hypercharges to the")
            print("  Standard Model gauge structures of MSSM61.")


if __name__ == "__main__":
    main()
