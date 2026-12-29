"""Test G_{ZA XB}(t) <= G_{ZA}(t) G_{XB}(t) for H = -sum J X(S) - sum K Z(T), J, K >= 0.

G_O(t) = <psi0| O^dagger exp(-t (H - E0)) O |psi0>.  Random supports, random couplings, small systems.
"""
import numpy as np

rng = np.random.default_rng(20261224)


def product_ops(n):
    dim = 1 << n
    idx = np.arange(dim)

    def x(mask):
        m = np.zeros((dim, dim))
        m[idx ^ mask, idx] = 1.0
        return m

    def z(mask):
        sign = np.array([1.0 - 2.0 * (bin(i & mask).count("1") & 1) for i in range(dim)])
        return np.diag(sign)

    return x, z


def main(trials=4000):
    worst = -np.inf
    count = 0
    ratios = []
    for trial in range(trials):
        n = int(rng.integers(2, 6))
        x, z = product_ops(n)
        h = np.zeros((1 << n, 1 << n))
        for _ in range(int(rng.integers(1, 2 * n + 1))):
            h -= rng.exponential() * x(int(rng.integers(1, 1 << n)))
        for _ in range(int(rng.integers(1, 2 * n + 1))):
            h -= rng.exponential() * z(int(rng.integers(1, 1 << n)))
        e, v = np.linalg.eigh(h)
        if e[1] - e[0] < 1e-6:
            continue
        ground = v[:, 0]
        a, b = int(rng.integers(1, 1 << n)), int(rng.integers(1, 1 << n))
        za, xb = z(a), x(b)
        for t in (0.05, 0.3, 1.0, 3.0, 10.0):
            weight = np.exp(-t * (e - e[0]))

            def g(vec):
                return float(np.sum(weight * (v.T @ vec) ** 2))

            gz, gx = g(za @ ground), g(xb @ ground)
            gzx = g(za @ (xb @ ground))
            worst = max(worst, gzx - gz * gx)
            count += 1
            if gz * gx > 1e-8:
                ratios.append(gzx / (gz * gx))
    print(f"checks {count}, largest G_ZX - G_Z G_X = {worst:.3e}, "
          f"ratio max {max(ratios):.12f} min {min(ratios):.3e}, strict below 0.99: "
          f"{sum(r < 0.99 for r in ratios)}")


if __name__ == "__main__":
    main()
