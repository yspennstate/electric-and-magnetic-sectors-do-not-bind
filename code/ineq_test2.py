"""Two controls for G_{ZA XB} <= G_{ZA} G_{XB}.

(1) finite temperature: G_O(t) = Tr[e^{-(beta-t)H} O^+ e^{-tH} O] / Tr e^{-beta H}  (should hold);
(2) with sigma^y terms added, which destroy the sign-free representation (should fail somewhere).
"""
import numpy as np

from ineq_test import product_ops

rng = np.random.default_rng(7)


def y_string(n, mask):
    """Product over the sites of mask of sigma^y."""
    y = np.array([[0, -1j], [1j, 0]])
    m = np.ones((1, 1))
    for site in range(n - 1, -1, -1):
        m = np.kron(m, y if mask >> site & 1 else np.eye(2))
    return m


def run(trials, y_terms):
    worst, checks, bad = -np.inf, 0, 0
    for _ in range(trials):
        n = int(rng.integers(2, 5))
        x, z = product_ops(n)
        h = np.zeros((1 << n, 1 << n), dtype=complex)
        for op in (x, z):
            for _ in range(int(rng.integers(1, 2 * n))):
                h -= rng.exponential() * op(int(rng.integers(1, 1 << n)))
        if y_terms:
            h -= rng.exponential() * y_string(n, 1 << int(rng.integers(n)))
        e, v = np.linalg.eigh(h)
        za = z(int(rng.integers(1, 1 << n)))
        xb = x(int(rng.integers(1, 1 << n)))
        for beta in (0.5, 2.0, 8.0):
            weights = np.exp(-beta * (e - e[0]))
            partition = weights.sum()
            for frac in (0.1, 0.5, 0.9):
                t = frac * beta

                def g(op):
                    mat = np.abs(v.conj().T @ op @ v) ** 2
                    left = np.exp(-(beta - t) * (e - e[0]))
                    right = np.exp(-t * (e - e[0]))
                    return float(right @ mat @ left) / partition

                diff = g(za @ xb) - g(za) * g(xb)
                worst = max(worst, diff)
                checks += 1
                bad += diff > 1e-9
    return checks, worst, bad


if __name__ == "__main__":
    print("thermal, sign free: checks %d, largest excess %.3e, violations %d" % run(700, False))
    print("with a sigma^y term: checks %d, largest excess %.3e, violations %d" % run(700, True))
