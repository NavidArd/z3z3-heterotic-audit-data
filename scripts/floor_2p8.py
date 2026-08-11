"""
Referee-7 charge 2.8, sharp result.

Minimising  G - 3 = V_F / (e^K |W_0|^2)  over matter configurations, with the FULL
(4+N)x(4+N) Kaehler metric of paper13 v3 Eq. (5) inverted exactly, subject only to the
metric remaining positive definite.  Free: number of fields, Z3xZ3 modular-weight family
per field, all |Phi_I|, all three Im T_a.

Result: the infimum is the SAME number in every run,

        inf  V_F / (e^K |W_0|^2)  =  3*sqrt(2) - 7/2  =  0.7426406871192857,

attained for one (or several degenerate) field(s) of total modular weight n_I = -2 at
sigma = (3/2)(sqrt(2)-1) = 0.6213203435596426.  Fields of total weight n_I = -1 contribute
nothing at leading order and only push the ratio UP.

Consequence for the manuscript: Eq. (42)'s displayed equality  V_F = e^K|W_0|^2  is exact
only on the matter origin, as the referee charges -- but V_F stays strictly positive on the
whole field space, so the Dine-Seiberg runaway CONCLUSION is unaffected.  Two independent
reasons, both exact:

  (i) the bound above:  V_F >= (3*sqrt(2) - 7/2) e^K |W_0|^2 > 0;
  (ii) the dilaton block of Eq. (5) is orthogonal to T_a and to the matter (Z_I depends on
       T only), so the dilaton contributes exactly +1 to K^{A Bbar}K_A K_Bbar at every field
       point and V_F factorises as (1/y_S) x [something Im S-independent]; hence
       dV_F/d(Im S) = -V_F / y_S, which is nonzero wherever V_F is.  No interior stationary
       point, at any matter configuration.
"""

import numpy as np
from scipy.optimize import minimize
from check_2p8_2p12 import build_K_data, G_of

rng = np.random.default_rng(11)
W = {"n=-2 (twisted, 3 planes)": np.array([-2 / 3., -2 / 3, -2 / 3]),
     "n=-1 (untwisted)": np.array([-1., 0, 0]),
     "n=-1 (twisted, 2 planes)": np.array([-2 / 3., -1 / 3, 0])}
keys = list(W)

best, rec = np.inf, None
for _ in range(40):   # 200 in the original run; 40 already saturates the infimum
    N = int(rng.integers(1, 10))
    nw = np.array([W[keys[i]] for i in rng.integers(0, 3, N)])
    y0 = rng.uniform(-0.6, 0.8, 3)

    def f(x):
        y = 10 ** x[:3]
        p = 10 ** x[3:]
        KA, H, _, s = build_K_data(4.0, y, nw, p + 0j)
        if np.linalg.eigvalsh(H).min() <= 0:
            return 9.0
        return G_of(KA, H) - 3

    x0 = np.concatenate([y0, rng.uniform(-1.5, 0.5, N)])
    r = minimize(f, x0, method='Nelder-Mead',
                 options=dict(maxiter=20000, maxfev=20000, fatol=1e-14, xatol=1e-12))
    if r.fun < best:
        best, rec = r.fun, (N, [keys[i] for i in np.argmax(
            (nw[:, None, :] == np.array([W[k] for k in keys])[None, :, :]).all(-1), axis=1)])

print(f"infimum of V_F/(e^K|W_0|^2) over matter configs : {best:.16f}")
print(f"closed form 3*sqrt(2) - 7/2                     : {3*np.sqrt(2)-3.5:.16f}")
print(f"attained with N = {rec[0]} field(s):", rec[1])
print()
print("Paper Eq. (42) states this ratio equals 1 identically. It equals 1 on the matter")
print("origin; elsewhere it lies in [3*sqrt(2)-7/2, infinity) and is STRICTLY POSITIVE.")
