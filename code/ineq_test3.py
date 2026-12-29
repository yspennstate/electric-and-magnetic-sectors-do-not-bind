"""Z_N version: H = -sum J (X^S + X^-S) - sum K (Z^T + Z^-T), J, K >= 0.

Test |G_{Z^a X^b}(t)| <= G_{Z^a}(t) G_{X^b}(t), G_O(t) = <O psi0| exp(-t(H-E0)) |O psi0>,
and the finite temperature form with a trace.
"""
import numpy as np

rng = np.random.default_rng(11)


def operators(N, n):
    dim = N ** n
    digits = np.array([[(i // N ** s) % N for s in range(n)] for i in range(dim)])
    powers = N ** np.arange(n)

    def x(vec):
        m = np.zeros((dim, dim))
        image = ((digits + vec) % N) @ powers
        m[image, np.arange(dim)] = 1.0
        return m

    def z(vec):
        return np.diag(np.exp(2j * np.pi * (digits @ vec) / N))

    return x, z


def main():
    for N in (3, 4, 5, 6):
        worst, checks, strict = -np.inf, 0, 0
        for _ in range(150):
            n = 2 if N > 4 else int(rng.integers(2, 4))
            x, z = operators(N, n)
            h = np.zeros((N ** n, N ** n), dtype=complex)
            for op in (x, z):
                for _ in range(int(rng.integers(1, 2 * n + 1))):
                    m = op(rng.integers(0, N, n))
                    h -= rng.exponential() * (m + m.conj().T)
            e, v = np.linalg.eigh(h)
            if e[1] - e[0] < 1e-6:
                continue
            za = z(rng.integers(0, N, n))
            xb = x(rng.integers(0, N, n))
            ground = v[:, 0]
            for t in (0.1, 0.7, 3.0):
                w = np.exp(-t * (e - e[0]))

                def g0(op):
                    return float(w @ np.abs(v.conj().T @ (op @ ground)) ** 2)

                lhs, rhs = g0(za @ xb), g0(za) * g0(xb)
                worst, checks, strict = max(worst, lhs - rhs), checks + 1, strict + (lhs < 0.99 * rhs)
                beta = 2 * t
                pw = np.exp(-beta * (e - e[0]))

                def gb(op):
                    mat = np.abs(v.conj().T @ op @ v) ** 2
                    return float(w @ mat @ np.exp(-(beta - t) * (e - e[0]))) / pw.sum()

                lhs, rhs = gb(za @ xb), gb(za) * gb(xb)
                worst, checks = max(worst, lhs - rhs), checks + 1
        print(f"Z_{N}: checks {checks}, largest excess {worst:.3e}, strict cases {strict}")


if __name__ == "__main__":
    main()
