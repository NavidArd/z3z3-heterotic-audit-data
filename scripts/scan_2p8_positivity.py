"""
Referee-7 charge 2.8, follow-up: can the matter-included  G - 3 = V_F/(e^K|W_0|^2)
ever reach zero or turn negative, inside the region where the Kaehler metric of Eq. (5)
is still positive definite?

Broad random scan over: number of fields, Z3xZ3 modular-weight families (Ibanez-Lust
Eqs. (8)-(9) of the paper), moduli values, and matter VEVs from |Phi|~1e-3 up to values
far outside the |Phi|^4-truncation domain.  Reports the global minimum of G-3 found and
whether the metric stayed positive definite there.
"""

import numpy as np
from check_2p8_2p12 import build_K_data, G_of

rng = np.random.default_rng(7)

WEIGHTS = [
    np.array([-1.0, 0.0, 0.0]),          # untwisted plane 1        n = -1
    np.array([0.0, -1.0, 0.0]),          # untwisted plane 2        n = -1
    np.array([0.0, 0.0, -1.0]),          # untwisted plane 3        n = -1
    np.array([-2 / 3, -2 / 3, -2 / 3]),  # twisted, three planes    n = -2
    np.array([-2 / 3, -1 / 3, 0.0]),     # twisted, two planes      n = -1
    np.array([-1 / 3, -2 / 3, 0.0]),     # twisted, two planes      n = -1
    np.array([0.0, -2 / 3, -1 / 3]),     # twisted, two planes      n = -1
]

best = (np.inf, None)
neg_pd = 0
trials = 40000
for t in range(trials):
    N = rng.integers(1, 25)
    n_w = np.array([WEIGHTS[i] for i in rng.integers(0, len(WEIGHTS), N)])
    yS = 10 ** rng.uniform(-0.5, 1.2)
    y = 10 ** rng.uniform(-0.5, 1.0, 3)
    scale = 10 ** rng.uniform(-3, 0.8)
    Phi = scale * (rng.normal(size=N) + 1j * rng.normal(size=N))
    K_A, H, Z, s = build_K_data(yS, y, n_w, Phi)
    ev = np.linalg.eigvalsh(H)
    pd = ev.min() > 0
    if not pd:
        neg_pd += 1
        continue
    G = G_of(K_A, H)
    if G - 3 < best[0]:
        best = (G - 3, dict(N=int(N), yS=yS, y=y.copy(), sigma=float(s.sum()),
                            maxPhi2=float(np.max(np.abs(Phi) ** 2)),
                            minev=float(ev.min())))

print(f"trials with positive-definite K metric : {trials - neg_pd} / {trials}")
print(f"minimum of  G-3 = V_F/(e^K |W_0|^2)    : {best[0]:.6f}")
print("attained at:", best[1])
print()
print("Paper Eq. (42) asserts this quantity is exactly 1 at every field point.")
print("Observed range of departures from 1 in the scan is reported above;")
print("the sign of the leading departure is  sum_I (1 + n_I) Z_I |Phi_I|^2,")
print("i.e. ZERO for every n_I = -1 field and NEGATIVE for every n_I = -2 field.")

# targeted push: only n=-2 fields, very large sigma, wildly unequal VEVs
print("\ntargeted push (n=-2 fields only, hierarchical VEVs, sigma up to ~50):")
worst = np.inf
for t in range(20000):
    N = rng.integers(1, 12)
    n_w = np.tile(WEIGHTS[3], (N, 1))
    yS = 10 ** rng.uniform(-0.5, 1.2)
    y = 10 ** rng.uniform(-1.0, 1.0, 3)
    Phi = 10 ** rng.uniform(-2, 1.2, N) * np.exp(1j * rng.uniform(0, 2 * np.pi, N))
    K_A, H, Z, s = build_K_data(yS, y, n_w, Phi)
    if np.linalg.eigvalsh(H).min() <= 0:
        continue
    G = G_of(K_A, H)
    if G - 3 < worst:
        worst = G - 3
        wrec = dict(N=int(N), sigma=float(s.sum()))
print(f"  worst G-3 found = {worst:.6f}   at {wrec}")
