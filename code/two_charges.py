"""Random ferromagnets on Z_N^n with weights exp(sum c cos chi). Prints the smallest value found of
<cos(a+b)> - <cos a><cos b> (two excitations of one type) and of the averaged form, which is Ginibre's
inequality. Needs NumPy; runs in a few minutes."""
import itertools

import numpy as np

rng = np.random.default_rng(7)
for N in [2, 3, 4, 5]:
    worst, worst_avg, what = 1.0, 1.0, None
    for n in [2, 3, 4]:
        states = np.array(list(itertools.product(range(N), repeat=n)))
        chars = states[1:]
        table = 2 * np.pi / N * ((states @ chars.T) % N)
        cos = np.cos(table)
        for _ in range(6000):
            k = int(rng.integers(1, 7))
            pick = rng.choice(len(chars), size=min(k, len(chars)), replace=False)
            c = rng.exponential(1.0, size=len(pick)) * rng.choice([0.3, 1.0, 3.0])
            w = np.exp(cos[:, pick] @ c)
            w /= w.sum()
            i, j = rng.integers(0, len(chars), size=2)
            a, b = table[:, i], table[:, j]
            ea, eb = w @ np.cos(a), w @ np.cos(b)
            plus, minus = w @ np.cos(a + b), w @ np.cos(a - b)
            d = plus - ea * eb
            worst_avg = min(worst_avg, (plus + minus) / 2 - ea * eb)
            if d < worst:
                worst, what = d, (n, chars[pick].tolist(), np.round(c, 3).tolist(), chars[i].tolist(), chars[j].tolist())
    print("N", N, "min <cos(a+b)> - <cos a><cos b> = %.6f" % worst, "| averaged form min = %.2e" % worst_avg)
    if worst < -1e-9:
        print("   example", what)
