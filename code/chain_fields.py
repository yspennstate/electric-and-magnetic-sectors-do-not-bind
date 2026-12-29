"""Order, disorder and their product on small Ising (N=2) and clock (N=3) chains; writes figs/chain.tex.

H = -sum (Z_i Z_{i+1}^* + h.c.)/2 - h sum (X_i + X_i^*)/2 - f sum (Z_i + Z_i^*)/2, open chain.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, expm_multiply

from make_data_figs import axis, figure

TIMES = np.linspace(0.0, 6.0, 25)


def ratios(N, n, h, f):
    dim = N ** n
    index = np.arange(dim)
    digits = np.array([(index // N ** s) % N for s in range(n)])
    clock = np.exp(2j * np.pi * digits / N)

    def shift(sites):
        image = index.copy()
        for s in sites:
            image += (((digits[s] + 1) % N) - digits[s]) * N ** s
        return sp.csr_matrix((np.ones(dim), (image, index)), shape=(dim, dim))

    diag = np.zeros(dim)
    for s in range(n - 1):
        diag -= np.real(clock[s] * clock[s + 1].conj())
    for s in range(n):
        diag -= f * np.real(clock[s])
    ham = sp.diags(diag)
    for s in range(n):
        move = shift([s])
        ham = ham - 0.5 * h * (move + move.T)
    ham = ham.tocsr()
    vals, vecs = eigsh(ham, k=1, which="SA", tol=1e-12, ncv=40)
    ground = vecs[:, 0]
    shifted = ham - vals[0] * sp.identity(dim, format="csr")
    middle = n // 2
    order = sp.diags(clock[middle]).tocsr()
    disorder = shift(range(middle + 1))
    states = np.column_stack([order @ ground, disorder @ ground, order @ (disorder @ ground)])
    current = states.copy()
    rows = [np.real(np.sum(states.conj() * current, axis=0))]
    step = TIMES[1] - TIMES[0]
    for _ in TIMES[1:]:
        current = expm_multiply(-step * shifted, current)
        rows.append(np.real(np.sum(states.conj() * current, axis=0)))
    g = np.array(rows).T
    return g, g[2] / (g[0] * g[1])


def main():
    styles = ["thick", "thick,dashed", "thick,dotted", "thick,dash dot"]
    out = []
    for N, n, label, name in [(2, 12, "fig:ising-data", "quantum Ising chain of $12$ sites"),
                              (3, 7, "fig:clock-data", "three-state clock chain of $7$ sites")]:
        series, worst = [], 0.0
        for style, (h, f) in zip(styles, [(0.5, 0.0), (1.0, 0.0), (2.0, 0.0), (1.0, 0.3)]):
            _, ratio = ratios(N, n, h, f)
            worst = max(worst, float(ratio.max()))
            series.append((style, f"$h={h:g}$, $f={f:g}$", TIMES, np.maximum(ratio, 1e-12)))
            print(N, h, f, "largest ratio", float(ratio.max()), "last", float(ratio[-1]), flush=True)
        out.append(figure(label,
                          f"Fermion or parafermion correlator divided by the product of the order and disorder "
                          f"correlators, {name}. Here $h$ multiplies the shifts and $f$ is a longitudinal "
                          f"field. The largest value is ${worst:.6f}$.",
                          axis("ymode=log,xlabel={$\\tau$},ylabel={ratio},legend pos=south west", series)))
    target = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figs", "chain.tex")
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        handle.write("\n".join(out))


if __name__ == "__main__":
    main()
