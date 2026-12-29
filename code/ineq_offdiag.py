"""Entry-by-entry form of the inequality, on random small systems with Z_N spins.

G(O, P; t) = Tr[e^{-(beta-t)H} O^+ e^{-tH} P] / Tr e^{-beta H}.  Checked:
    |G(Z^a X^b, Z^a' X^b'; t)| <= G(Z^a, Z^a'; t) * G(X^b, X^b'; t),
with both factors on the right real and non-negative.
"""
import numpy as np


def operators(N, n):
    """Return functions vector -> matrix for clock products Z^v and shift products X^u."""
    states = np.array(np.unravel_index(np.arange(N ** n), (N,) * n)).T
    weights = N ** np.arange(n - 1, -1, -1)
    omega = np.exp(2j * np.pi / N)

    def clock(v):
        return np.diag(omega ** ((states @ v) % N))

    def shift(u):
        m = np.zeros((N ** n, N ** n))
        m[((states + u) % N) @ weights, np.arange(N ** n)] = 1.0
        return m

    return clock, shift


def run(trials, seed):
    rng = np.random.default_rng(seed)
    checks, worst, min_right, max_imag = 0, -np.inf, np.inf, 0.0
    for _ in range(trials):
        N = int(rng.choice([2, 3, 4]))
        n = int(rng.integers(2, {2: 5, 3: 4, 4: 3}[N]))
        clock, shift = operators(N, n)

        def vector():
            v = rng.integers(0, N, n)
            if not v.any():
                v[int(rng.integers(n))] = 1
            return v

        shifts = [vector() for _ in range(int(rng.integers(1, 2 * n)))]
        h = np.zeros((N ** n, N ** n), dtype=complex)
        for u in shifts:
            m = shift(u)
            h -= rng.exponential() * (m + m.T)
        for _ in range(int(rng.integers(1, 2 * n))):
            m = clock(vector())
            h -= rng.exponential() * (m + m.conj())
        e, w = np.linalg.eigh(h)

        def power(t):
            return (w * np.exp(-t * (e - e[0]))) @ w.conj().T

        a1, a2, b1 = vector(), vector(), vector()
        # half of the time b' - b is a sum of shifts present in H, so that the flux factor is not zero
        if rng.random() < 0.7:
            b2 = (b1 + sum(int(rng.integers(N)) * u for u in shifts)) % N
        else:
            b2 = vector()
        for beta in (0.6, 3.0):
            partition = np.exp(-beta * (e - e[0])).sum()
            for frac in (0.2, 0.5, 0.8):
                left, right = power(beta * (1 - frac)), power(beta * frac)

                def g(o, p):
                    return np.trace(left @ o.conj().T @ right @ p) / partition

                both = g(clock(a1) @ shift(b1), clock(a2) @ shift(b2))
                ge = g(clock(a1), clock(a2))
                gm = g(shift(b1), shift(b2))
                checks += 1
                worst = max(worst, abs(both) - (ge * gm).real)
                min_right = min(min_right, ge.real, gm.real)
                max_imag = max(max_imag, abs(ge.imag), abs(gm.imag))
    return checks, worst, min_right, max_imag


if __name__ == "__main__":
    checks, worst, min_right, max_imag = run(500, 11)
    print("checks %d, largest |G_em| - G_e G_m %.3e, smallest factor %.3e, largest imaginary part of a factor %.3e"
          % (checks, worst, min_right, max_imag))
