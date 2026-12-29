"""Ground energies of symmetry sectors: E(a,m) + E(0,0) >= E(a,0) + E(0,m).

Z_N spins, H = -sum J (X^u + h.c.) - sum K (Z^v + h.c.) with J, K >= 0.  p and q are vectors with p.q = 0,
every clock term has p.v = 0 and every shift term has q.u = 0, so X^p and Z^q are commuting symmetries.
"""
import numpy as np

from ineq_offdiag import operators


def sector_energies(N, n, p, q, h):
    """Lowest eigenvalue of h in each joint eigenspace X^p = w^a, Z^q = w^m."""
    states = np.array(np.unravel_index(np.arange(N ** n), (N,) * n)).T
    weights = N ** np.arange(n - 1, -1, -1)
    omega = np.exp(2j * np.pi / N)
    step = ((states + p) % N) @ weights
    xp = np.zeros((N ** n, N ** n))
    xp[step, np.arange(N ** n)] = 1.0
    charge_of_q = (states @ q) % N
    out = np.full((N, N), np.nan)
    for a in range(N):
        projector = sum(omega ** (-a * k) * np.linalg.matrix_power(xp, k) for k in range(N)) / N
        for m in range(N):
            sub = projector[:, charge_of_q == m]
            if sub.size == 0:
                continue
            left, size, _ = np.linalg.svd(sub, full_matrices=False)
            # X^p keeps Z^q, so these singular vectors already live on the states with Z^q = w^m
            if size.max() <= 1e-8:
                continue
            basis = left[:, size > 0.5 * size.max()]
            out[a, m] = np.linalg.eigvalsh(basis.conj().T @ h @ basis)[0]
    return out


def random_model(rng, control=False):
    """A random model with one charge symmetry and one flux symmetry; control flips the sign of one clock term."""
    while True:
        N = int(rng.choice([2, 3]))
        n = int(rng.integers(3, {2: 7, 3: 5}[N]))
        states = np.array(np.unravel_index(np.arange(N ** n), (N,) * n)).T[1:]
        p = states[rng.integers(len(states))]
        allowed_q = states[(states @ p) % N == 0]
        if len(allowed_q) == 0:
            continue
        q = allowed_q[rng.integers(len(allowed_q))]
        clocks = states[(states @ p) % N == 0]
        shifts = states[(states @ q) % N == 0]
        if len(clocks) and len(shifts):
            break
    clock, shift = operators(N, n)
    h = np.zeros((N ** n, N ** n), dtype=complex)
    for _ in range(int(rng.integers(2, 3 * n))):
        m = shift(shifts[rng.integers(len(shifts))])
        h -= rng.exponential() * (m + m.T)
    for k in range(int(rng.integers(2, 3 * n))):
        m = clock(clocks[rng.integers(len(clocks))])
        sign = -1.0 if control and k == 0 else 1.0
        h -= sign * rng.exponential() * (m + m.conj())
    return N, n, p, q, h


def run(trials, seed, control=False):
    rng = np.random.default_rng(seed)
    used, checks, worst, bad, strict = 0, 0, -np.inf, 0, 0
    while used < trials:
        N, n, p, q, h = random_model(rng, control)
        e = np.linalg.eigvalsh(h)
        if e[1] - e[0] < 1e-6:
            continue
        s = sector_energies(N, n, p, q, h)
        if np.isnan(s).any() or abs(s[0, 0] - e[0]) > 1e-8:
            if not control:
                raise SystemExit("ground state outside the trivial sector: %s %s %s" % (N, p, q))
            continue
        used += 1
        for a in range(1, N):
            for m in range(1, N):
                excess = s[a, 0] + s[0, m] - s[a, m] - s[0, 0]
                checks += 1
                worst = max(worst, excess)
                bad += excess > 1e-8
                strict += excess < -1e-6
    return checks, worst, bad, strict


if __name__ == "__main__":
    print("sign-free: checks %d, largest excess %.3e, violations %d, strict %d" % run(900, 5))
    print("one clock term of the wrong sign: checks %d, largest excess %.3e, violations %d, strict %d"
          % run(900, 5, control=True))
