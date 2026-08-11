"""
Minimal exact linear algebra over the rationals (fractions.Fraction).

Written for the hypercharge re-extraction so that no step of the derivation
passes through floating point [ref] 4, and the S5.21 lesson: a fit with a
1e-30 residual can still be the wrong object).

solve_affine(A, b)  ->  (solvable, particular, kernel_basis)
    exact RREF of the augmented system A x = b.
rref(A)             ->  (R, pivots)
"""

from fractions import Fraction as F


def rref(M):
    """Row-reduce a list of rows (lists of Fraction) in place; return pivot cols."""
    R = [list(r) for r in M]
    rows, cols = len(R), (len(R[0]) if R else 0)
    piv, r = [], 0
    for c in range(cols):
        p = next((i for i in range(r, rows) if R[i][c] != 0), None)
        if p is None:
            continue
        R[r], R[p] = R[p], R[r]
        inv = F(1) / R[r][c]
        R[r] = [x * inv for x in R[r]]
        for i in range(rows):
            if i != r and R[i][c] != 0:
                f = R[i][c]
                R[i] = [a - f * b for a, b in zip(R[i], R[r])]
        piv.append(c)
        r += 1
        if r == rows:
            break
    return R, piv


def solve_affine(A, b, n=None):
    """Solve A x = b exactly.

    Returns (solvable, particular_solution, kernel_basis).  `n` is the number of
    unknowns (defaults to the width of A).
    """
    if n is None:
        n = len(A[0]) if A else 0
    aug = [list(row) + [rhs] for row, rhs in zip(A, b)]
    if not aug:
        return True, [F(0)] * n, [[F(1) if j == i else F(0) for j in range(n)]
                                  for i in range(n)]
    R, piv = rref(aug)
    if n in piv:                      # pivot in the augmented column
        return False, None, None
    part = [F(0)] * n
    for i, c in enumerate(piv):
        part[c] = R[i][n]
    free = [c for c in range(n) if c not in piv]
    ker = []
    for fcol in free:
        v = [F(0)] * n
        v[fcol] = F(1)
        for i, c in enumerate(piv):
            v[c] = -R[i][fcol]
        ker.append(v)
    return True, part, ker


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))
