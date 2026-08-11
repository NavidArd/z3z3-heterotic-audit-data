"""
Referee-7 triage, charges 2.8 and 2.12(5) -- independent numerical/symbolic check.

(A) Charge 2.8.  Paper13 v3 Eq. (42) [tex line 663, label eq:runaway] writes, for W = W_0
    constant,
        V_F = e^K ( sum_z K^{z zbar} K_z K_zbar - 3 ) |W_0|^2 = e^K |W_0|^2,
    with the sum running over the four moduli {S, T_1, T_2, T_3} only.  The paper's own
    Kaehler potential, Eq. (5) [tex line 143, label eq:K], is

        K = -ln[-i(S-Sbar)] - sum_a ln[-i(T_a-Tbar_a)] + sum_I Z_I(T,Tbar) |Phi_I|^2 + O(|Phi|^4)
        Z_I = prod_a (2 Im T_a)^{n_I^{(a)}}      [Eq. (7), label eq:ZI]

    so it contains 258 matter fields.  This script builds the FULL (4 + N) x (4 + N) Kaehler
    metric including matter and moduli-matter mixing, inverts it exactly (numerically), and
    evaluates

        G  =  K^{A Bbar} K_A K_Bbar,        G - 3  =  V_F / ( e^K |W_0|^2 ).

    Claim under test: G - 3 = 1 exactly (paper), vs. G - 3 = 1 + sum_I (1 + n_I) Z_I |Phi_I|^2
    + O(|Phi|^4) with n_I = sum_a n_I^{(a)} the TOTAL modular weight (this script's prediction).
    For Z3xZ3, n_I = -1 (untwisted, and twisted rotating two planes) or n_I = -2 (twisted
    rotating all three planes), so the coefficient (1+n_I) is 0 or -1 respectively.

(B) Charge 2.12 item 5.  Paper13 v3 tex line 836 states that the Theorem-2 inequality
    "survives the neglected quartic terms... |3+n|^2 >= 3M survives for any correction small
    compared with 3", with n = sum_I Phi_I K_I and M = K_{I Jbar} v^I vbar^J, v^I = Phi_I.
    This script checks whether the condition |3+n|^2 >= 3M in fact holds UNCONDITIONALLY for
    an arbitrary real quartic (bidegree (2,2)) correction, by Euler homogeneity, and finds
    the exact degree at which it would first fail.

No paper file is modified by this script.
"""

import numpy as np
import sympy as sp

rng = np.random.default_rng(20260804)


# ----------------------------------------------------------------------------- (A)

def build_K_data(yS, y, n_w, Phi):
    """Return (K_A vector, K_{A Bbar} matrix) for
       K = -ln yS - sum_a ln y_a + sum_I Z_I |Phi_I|^2,  Z_I = prod_a y_a^{n_I^a}.

    Coordinate order: S, T_1, T_2, T_3, Phi_1... Phi_N.
    Convention M of the paper: y = -i(z - zbar) = 2 Im z, so dy/dz = -i, dy/dzbar = +i.
    """
    N = len(Phi)
    Z = np.prod(y[None, :] ** n_w, axis=1)            # Z_I
    s = Z * np.abs(Phi) ** 2                          # per-field Z_I |Phi_I|^2
    sig_a = n_w.T @ s                                 # sigma_a = sum_I n_I^a Z_I |Phi_I|^2
    tau = (n_w * s[:, None]).T @ n_w                  # tau_ab = sum_I n_I^a n_I^b Z_I|Phi_I|^2

    dim = 4 + N
    K_A = np.zeros(dim, dtype=complex)
    K_A[0] = 1j / yS
    K_A[1:4] = 1j / y * (1.0 - sig_a)
    K_A[4:] = Z * np.conj(Phi)

    H = np.zeros((dim, dim), dtype=complex)
    H[0, 0] = 1.0 / yS ** 2
    for a in range(3):
        for b in range(3):
            H[1 + a, 1 + b] = tau[a, b] / (y[a] * y[b])
        H[1 + a, 1 + a] += (1.0 - sig_a[a]) / y[a] ** 2
    for a in range(3):
        H[1 + a, 4:] = -1j * n_w[:, a] * Z * Phi / y[a]
        H[4:, 1 + a] = np.conj(H[1 + a, 4:])
    H[4:, 4:] = np.diag(Z.astype(complex))
    return K_A, H, Z, s


def G_of(K_A, H):
    """G = K^{A Bbar} K_A K_Bbar = k^dagger H^{-1} k  (checked against the 1-modulus case)."""
    return np.real(np.conj(K_A) @ np.linalg.solve(H, K_A))


def run_A():
    print("=" * 78)
    print("(A) charge 2.8 : G - 3 with the 258 matter fields included")
    print("=" * 78)

    # Ibanez-Lust weights for Z3xZ3, Eqs. (8)-(9) of the paper:
    #   untwisted plane j            : n^i = -delta^i_j          -> total n = -1
    #   twisted, all three planes     : theta = (1/3,1/3,1/3) -> n^i = -2/3 each, total n = -2
    #   twisted, two planes           : theta = (1/3,2/3,0)   -> n = (-2/3,-1/3,0), total n = -1
    families = {
        "untwisted  (n=-1)": np.array([-1.0, 0.0, 0.0]),
        "twisted 3pl (n=-2)": np.array([-2 / 3, -2 / 3, -2 / 3]),
        "twisted 2pl (n=-1)": np.array([-2 / 3, -1 / 3, 0.0]),
    }

    for name, nvec in families.items():
        for scale in (1e-3, 1e-2, 1e-1):
            N = 12
            n_w = np.tile(nvec, (N, 1))
            yS = 4.0
            y = np.array([2.6866, 3.2, 4.0104])        # 2*Im T at the paper's flavour targets
            Phi = scale * (rng.normal(size=N) + 1j * rng.normal(size=N))
            K_A, H, Z, s = build_K_data(yS, y, n_w, Phi)
            G = G_of(K_A, H)
            pred = 1.0 + (1.0 + nvec.sum()) * s.sum()
            print(f"  {name}  |Phi|~{scale:<6.0e}  sigma={s.sum():.6e}   "
                  f"G-3 = {G-3:.12f}   predicted = {pred:.12f}   "
                  f"resid/sigma^2 = {abs((G-3)-pred)/max(s.sum()**2,1e-300):.3f}")

    # mixed realistic case: all three families at once
    print("\n  mixed 258-field configuration (86 of each family):")
    N = 258
    n_w = np.vstack([np.tile(families["untwisted  (n=-1)"], (86, 1)),
                     np.tile(families["twisted 3pl (n=-2)"], (86, 1)),
                     np.tile(families["twisted 2pl (n=-1)"], (86, 1))])
    for scale in (1e-3, 1e-2, 3e-2):
        yS, y = 4.0, np.array([2.6866, 3.2, 4.0104])
        Phi = scale * (rng.normal(size=N) + 1j * rng.normal(size=N))
        K_A, H, Z, s = build_K_data(yS, y, n_w, Phi)
        G = G_of(K_A, H)
        ntot = n_w.sum(axis=1)
        pred = 1.0 + np.sum((1.0 + ntot) * s)
        print(f"    |Phi|~{scale:<6.0e}  sigma={s.sum():.6e}  G-3 = {G-3:.12f}  "
              f"pred = {pred:.12f}  (paper says exactly 1)")

    # how large must the n=-2 matter be to drive V_F to zero?
    print("\n  zero-crossing search (n=-2 fields only, exact metric, no |Phi|^4 in K):")
    nvec = families["twisted 3pl (n=-2)"]
    for target in (0.25, 0.5, 0.9, 1.0, 1.2):
        N = 12
        n_w = np.tile(nvec, (N, 1))
        yS, y = 4.0, np.array([2.6866, 3.2, 4.0104])
        Zc = float(np.prod(y ** nvec))
        # choose |Phi|^2 so that sigma = target
        mod = np.sqrt(target / (N * Zc))
        Phi = mod * np.exp(1j * rng.uniform(0, 2 * np.pi, N))
        K_A, H, Z, s = build_K_data(yS, y, n_w, Phi)
        G = G_of(K_A, H)
        print(f"    sigma = {s.sum():.4f}   G-3 = V_F/(e^K|W0|^2) = {G-3:+.6f}")


# ----------------------------------------------------------------------------- (B)

def run_B():
    print()
    print("=" * 78)
    print("(B) charge 2.12 item 5 : does |3+n|^2 >= 3M need 'small compared with 3'?")
    print("=" * 78)

    sig, Q, lam = sp.symbols('sigma Q lamda', real=True)

    # matter Kaehler potential k = sigma  +  Q, with Q the real quartic (bidegree (2,2)).
    # Euler homogeneity: Phi_I d_I (bidegree (d,d) piece) = d * (piece)
    #                    Phi_I Phibar_J d_I d_Jbar (bidegree (d,d) piece) = d^2 * (piece)
    n_expr = 1 * sig + 2 * Q          # n = sum_I Phi_I K_I
    M_expr = 1 * sig + 4 * Q          # M = K_{I Jbar} Phi_I Phibar_J
    expr = sp.expand((3 + n_expr) ** 2 - 3 * M_expr)
    print("  |3+n|^2 - 3M  =", sp.factor(sp.collect(expr, Q)))
    print("  as a quadratic in Q:", sp.Poly(expr, Q).all_coeffs(),
          " discriminant =", sp.simplify(sp.discriminant(expr, Q)))
    print("  -> discriminant = -16*(3*sigma+9) < 0 for sigma >= 0, leading coeff 4 > 0,")
    print("     so |3+n|^2 - 3M > 0 for EVERY real Q, of either sign and any magnitude.")
    print("     The quartic's linear term (12Q) cancels EXACTLY against 3M's (12Q).")

    # explicit check with the paper's own named correction lambda * sum Z_I^2 |Phi_I|^4
    print("\n  direct numerical check with k = sum Z|Phi|^2 + lam*sum Z^2|Phi|^4, "
          "lam swept over 12 decades:")
    N = 20
    Zv = rng.uniform(0.2, 1.5, N)
    Phi = 0.3 * (rng.normal(size=N) + 1j * rng.normal(size=N))
    a2 = Zv * np.abs(Phi) ** 2
    for lamv in (-1e6, -1e3, -1.0, 0.0, 1.0, 1e3, 1e6):
        q = lamv * np.sum(Zv ** 2 * np.abs(Phi) ** 4)
        nn = a2.sum() + 2 * q
        MM = a2.sum() + 4 * q
        print(f"    lam = {lamv:>10.0e}   n = {nn:+.4e}  M = {MM:+.4e}   "
              f"|3+n|^2 - 3M = {abs(3+nn)**2 - 3*MM:+.6e}   "
              f"{'OK' if abs(3+nn)**2 - 3*MM > 0 else 'FAILS'}")

    # where does it first fail?  bidegree (d,d) piece c_d
    print("\n  general bidegree-(d,d) correction c_d (n = sum d c_d, M = sum d^2 c_d):")
    d, c = sp.symbols('d c', real=True)
    lin = sp.expand((3 + sig + d * c) ** 2 - 3 * (sig + d ** 2 * c))
    lin = sp.expand(sp.diff(lin, c).subs(c, 0))   # coefficient linear in c at c=0
    print("    d(|3+n|^2-3M)/dc at c=0  =", sp.simplify(lin))
    for dv in (1, 2, 3, 4):
        print(f"      d={dv}: {sp.simplify(lin.subs(d, dv))}   "
              f"(at sigma=0: {sp.simplify(lin.subs([(d,dv),(sig,0)]))})")
    print("    -> d=2 (quartic) is the unique degree whose linear term vanishes identically.")
    print("       d>=3 (sextic and higher) DO enter at linear order with a negative sign;")
    print("       the paper only drops a quartic, so its claim is safe -- and stronger than stated.")


if __name__ == "__main__":
    run_A()
    run_B()
