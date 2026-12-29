"""Exact diagonalisation of small random clock models; writes figs/random.tex of the paper (eleven figures).

H = -sum J_u (X^u + X^-u) - sum K_v (Z^v + Z^-v) on n sites with N states.  Matrices have at most 125 rows.
Run from anywhere: python random_models.py   (numpy; fixed seed, so the figures are reproducible).
"""
import itertools
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
UP = os.path.dirname(HERE)
OUT = os.path.join(UP, "figs", "random.tex")
SIZE = {2: 5, 3: 4, 5: 3}          # number of sites used for each order N


class Model:
    def __init__(self, N, n):
        self.N, self.n, self.D = N, n, N ** n
        self.states = np.array(list(itertools.product(range(N), repeat=n)))
        self.weights = N ** np.arange(n - 1, -1, -1)
        self.omega = np.exp(2j * np.pi / N)

    def op(self, a, b):
        """Matrix of Z^a X^b: first shift by b, then multiply by the clock phases."""
        target = ((self.states + b) % self.N) @ self.weights
        phase = self.omega ** (((self.states + b) @ a) % self.N)
        m = np.zeros((self.D, self.D), complex)
        m[target, np.arange(self.D)] = phase
        return m

    def hamiltonian(self, shifts, clocks, extra=None):
        zero = np.zeros(self.n, int)
        h = np.zeros((self.D, self.D), complex)
        for J, u in shifts:
            m = self.op(zero, u)
            h -= J * (m + m.conj().T)
        for K, v in clocks:
            m = self.op(v, zero)
            h -= K * (m + m.conj().T)
        if extra is not None:
            h += extra
        return h


class Thermal:
    def __init__(self, h):
        self.E, self.V = np.linalg.eigh(h)
        self.E = self.E - self.E[0]

    def rotate(self, m):
        return self.V.conj().T @ m @ self.V

    def corr(self, O, P, beta, tau):
        """G_beta(O, P; tau) for O, P already in the energy basis."""
        left = np.exp(-(beta - tau) * self.E)
        right = np.exp(-tau * self.E)
        return np.sum(left[:, None] * right[None, :] * O.conj().T * P.T) / np.sum(np.exp(-beta * self.E))


def random_vectors(rng, N, n, count):
    out = []
    while len(out) < count:
        v = np.zeros(n, int)
        for i in rng.choice(n, size=rng.integers(1, 3), replace=False):
            v[i] = rng.integers(1, N)
        out.append(v)
    return out


def instance(rng, N):
    model = Model(N, SIZE[N])
    n = model.n
    shifts = [(rng.random(), u) for u in random_vectors(rng, N, n, n + 1)]
    clocks = [(rng.random(), v) for v in random_vectors(rng, N, n, n + 1)]
    return model, shifts, clocks


def labels(rng, model):
    while True:
        a = rng.integers(0, model.N, model.n) * (rng.random(model.n) < 0.5)
        b = rng.integers(0, model.N, model.n) * (rng.random(model.n) < 0.5)
        if a.any() and b.any():
            return a, b


def triple(model, th, a, b, beta, tau):
    zero = np.zeros(model.n, int)
    ops = [th.rotate(model.op(x, y)) for x, y in ((a, b), (a, zero), (zero, b))]
    return [th.corr(o, o, beta, tau).real for o in ops]


# ---------- drawing ----------
def coords(points):
    return "".join("(%.5g,%.5g)" % (x, y) for x, y in points)


def axis(options, plots, caption, label):
    return "\n".join(["\\begin{figure}[ht]", "\\centering", "\\begin{tikzpicture}",
                      "\\begin{axis}[width=0.72\\textwidth,height=5.6cm,legend style={font=\\footnotesize}," + options + "]"]
                     + plots + ["\\end{axis}", "\\end{tikzpicture}",
                                "\\caption{%s}\\label{%s}" % (caption, label), "\\end{figure}", ""])


def scatter(points, mark):
    return "\\addplot[only marks,mark=%s,mark size=0.9pt] coordinates {%s};" % (mark, coords(points))


def line(points, style, legend=None):
    text = "\\addplot[%s] coordinates {%s};" % (style, coords(points))
    return text + ("\n\\addlegendentry{%s}" % legend if legend else "")


def diagonal():
    return "\\addplot[gray,dashed,domain=0:1] {x};"


def pair_points(rng, N, count):
    pts = []
    while len(pts) < count:
        model, shifts, clocks = instance(rng, N)
        th = Thermal(model.hamiltonian(shifts, clocks))
        beta = float(rng.uniform(0.3, 4.0))
        tau = float(rng.uniform(0, beta))
        for _ in range(4):
            a, b = labels(rng, model)
            pair, ga, gb = triple(model, th, a, b, beta, tau)
            pts.append((ga * gb, pair))
    return pts


def main():
    rng = np.random.default_rng(20261225)
    figures, worst = [], []

    two = pair_points(rng, 2, 320)
    figures.append(axis("xlabel={$G_\\beta(Z^a;\\tau)\\,G_\\beta(X^b;\\tau)$},ylabel={$G_\\beta(Z^aX^b;\\tau)$},xmin=0,xmax=1,ymin=0,ymax=1",
                        [scatter(two, "*"), diagonal()],
                        "Theorem~\\ref{thm:main} on random models with $N=2$ on five sites: 320 choices of couplings, strings, "
                        "$\\beta$ and $\\tau$. No point lies above the dashed diagonal.", "fig:r2"))
    three, five = pair_points(rng, 3, 240), pair_points(rng, 5, 160)
    figures.append(axis("xlabel={$G_\\beta(Z^a;\\tau)\\,G_\\beta(X^b;\\tau)$},ylabel={$G_\\beta(Z^aX^b;\\tau)$},xmin=0,xmax=1,ymin=0,ymax=1,legend pos=north west",
                        [scatter(three, "*") + "\n\\addlegendentry{$N=3$}", scatter(five, "o") + "\n\\addlegendentry{$N=5$}", diagonal()],
                        "The same test for clock models with $N=3$ on four sites and $N=5$ on three sites.", "fig:r35"))
    allp = two + three + five
    ratios = np.array([y / x for x, y in allp if x > 1e-12])
    worst.append(("ratio", float(ratios.max())))
    hist, edges = np.histogram(ratios, bins=20, range=(0.0, 1.0 + 1e-9))
    bars = [(float(edges[i] + 0.025), int(hist[i])) for i in range(len(hist))]
    figures.append(axis("ybar,bar width=4pt,xlabel={left side over right side of~\\eqref{eq:main}},ylabel={number of cases},xmin=0,xmax=1.02,ymin=0",
                        ["\\addplot[fill=gray] coordinates {%s};" % coords(bars)],
                        "All %d cases of Figures~\\ref{fig:r2} and~\\ref{fig:r35} by the quotient of the two sides. The largest "
                        "value is %.6f." % (len(allp), ratios.max()), "fig:rhist"))

    model, shifts, clocks = instance(rng, 3)
    th = Thermal(model.hamiltonian(shifts, clocks))
    a, b = np.array([1, 0, 0, 0]), np.array([0, 0, 1, 0])
    beta = 6.0
    vals = [triple(model, th, a, b, beta, t) for t in np.linspace(0, beta, 41)]
    ts = [float(t) for t in np.linspace(0, beta, 41)]
    figures.append(axis("xlabel={$\\tau$},ylabel={correlator},ymode=log,legend pos=north east",
                        [line([(t, v[1] * v[2]) for t, v in zip(ts, vals)], "thick", "$G_\\beta(Z^a)\\,G_\\beta(X^b)$"),
                         line([(t, v[0]) for t, v in zip(ts, vals)], "thick,dashed", "$G_\\beta(Z^aX^b)$")],
                        "One random model with $N=3$ and $\\beta=6$, as a function of $\\tau\\in[0,\\beta]$.", "fig:rtau"))

    betas = [float(x) for x in np.linspace(0.2, 8, 30)]
    curves = []
    for k, style in enumerate(("thick", "thick,dashed", "thick,dotted")):
        while True:  # a model in which the two strings feel each other
            model, shifts, clocks = instance(rng, 3)
            th = Thermal(model.hamiltonian(shifts, clocks))
            pair, ga, gb = triple(model, th, a, b, 4.0, 2.0)
            if pair / (ga * gb) < 0.95:
                break
        pts = []
        for beta in betas:
            pair, ga, gb = triple(model, th, a, b, beta, beta / 2)
            pts.append((beta, pair / (ga * gb)))
        curves.append(line(pts, style, "model %d" % (k + 1)))
    figures.append(axis("xlabel={$\\beta$},ylabel={quotient at $\\tau=\\beta/2$},ymin=0,ymax=1.05,legend pos=south west",
                        curves, "The quotient of the two sides of~\\eqref{eq:main} at $\\tau=\\beta/2$ for three random models with $N=3$, picked among random ones so that the two "
                        "strings do interact.",
                        "fig:rbeta"))

    curves = []
    factors = [float(x) for x in np.linspace(0.0, 3.0, 31)]
    for N, style in ((2, "thick"), (3, "thick,dashed"), (5, "thick,dotted")):
        while True:  # a model in which this quotient really depends on the couplings
            model, shifts, clocks = instance(rng, N)
            za, xb = np.zeros(model.n, int), np.zeros(model.n, int)
            za[0], xb[0] = 1, 1
            pair, ga, gb = triple(model, Thermal(model.hamiltonian(shifts, clocks)), za, xb, 4.0, 2.0)
            if pair / (ga * gb) < 0.9:
                break
        pts = []
        for f in factors:
            th = Thermal(model.hamiltonian([(f * J, u) for J, u in shifts], clocks))
            pair, ga, gb = triple(model, th, za, xb, 4.0, 2.0)
            pts.append((f, pair / (ga * gb)))
        curves.append(line(pts, style, "$N=%d$" % N))
    figures.append(axis("xlabel={common factor on all $J_u$},ylabel={quotient},ymin=0,ymax=1.05,legend pos=south east",
                        curves, "The quotient as the shift couplings are scaled up, with both strings on the same site, $\\beta=4$, $\\tau=2$. Each model was picked so that its quotient is below $0.9$ at factor $1$.",
                        "fig:rfactor"))

    pts = []
    while len(pts) < 400:
        model, shifts, clocks = instance(rng, 3)
        th = Thermal(model.hamiltonian(shifts, clocks))
        beta = float(rng.uniform(0.3, 3.0))
        tau = float(rng.uniform(0, beta))
        for _ in range(5):
            (a, b), (a2, b2) = labels(rng, model), labels(rng, model)
            zero = np.zeros(model.n, int)
            get = lambda x, y: th.rotate(model.op(x, y))
            lhs = abs(th.corr(get(a, b), get(a2, b2), beta, tau))
            fz = th.corr(get(a, zero), get(a2, zero), beta, tau)
            fx = th.corr(get(zero, b), get(zero, b2), beta, tau)
            assert fz.real > -1e-9 and fx.real > -1e-9 and abs(fz.imag) < 1e-9 and abs(fx.imag) < 1e-9
            pts.append((fz.real * fx.real, lhs))
    worst.append(("entry", float(max(y - x for x, y in pts))))
    top = max(x for x, _ in pts)
    figures.append(axis("xlabel={$G_\\beta(Z^a,Z^{a'};\\tau)\\,G_\\beta(X^b,X^{b'};\\tau)$},ylabel={$|G_\\beta(Z^aX^b,Z^{a'}X^{b'};\\tau)|$},xmin=0,ymin=0",
                        [scatter(pts, "*"), "\\addplot[gray,dashed,domain=0:%.4f] {x};" % top],
                        "Theorem~\\ref{thm:entry} with different strings at the two ends: 400 random cases with $N=3$.", "fig:rentry"))

    # sectors: N = 2, random U and V on six sites, P inside the annihilator of V, Q inside that of U
    gaps, example = [], None
    model = Model(2, 6)
    space = [np.array(x) for x in itertools.product(range(2), repeat=6)][1:]
    while len(gaps) < 300:
        U = [space[i] for i in rng.choice(len(space), 4, replace=False)]
        V = [space[i] for i in rng.choice(len(space), 4, replace=False)]
        ps = [p for p in space if all(p @ v % 2 == 0 for v in V)]
        qs = [q for q in space if all(q @ u % 2 == 0 for u in U)]
        pairs = [(p, q) for p in ps for q in qs if p @ q % 2 == 0]
        if not pairs:
            continue
        p, q = pairs[rng.integers(len(pairs))]
        zero = np.zeros(6, int)
        h = model.hamiltonian([(rng.random(), u) for u in U], [(rng.random(), v) for v in V])
        xp, zq = model.op(zero, p), model.op(q, zero)
        E = {}
        for al in (1, -1):
            for mu in (1, -1):
                proj = (np.eye(64) + al * xp) @ (np.eye(64) + mu * zq) / 4
                w, vec = np.linalg.eigh(proj)
                basis = vec[:, w > 0.5]
                E[al, mu] = float(np.linalg.eigvalsh(basis.conj().T @ h @ basis)[0])
        gap = E[-1, -1] + E[1, 1] - E[-1, 1] - E[1, -1]
        gaps.append(gap)
        if example is None and gap > 0.15 and E[-1, 1] - E[1, 1] > 0.3 and E[1, -1] - E[1, 1] > 0.3:
            example = E
    worst.append(("sector", float(min(gaps))))
    top = max(gaps)
    assert min(gaps) > -1e-9
    hist, edges = np.histogram(np.clip(gaps, 0.0, None), bins=20, range=(0.0, top + 1e-9))
    assert hist.sum() == len(gaps)
    bars = [(float((edges[i] + edges[i + 1]) / 2), int(hist[i])) for i in range(len(hist))]
    figures.append(axis("ybar,bar width=4pt,xlabel={$E(\\alpha,\\mu)+E(1,1)-E(\\alpha,1)-E(1,\\mu)$},ylabel={number of models},ymin=0",
                        ["\\addplot[fill=gray] coordinates {%s};" % coords(bars)],
                        "Theorem~\\ref{thm:sectors} on 300 random models with $N=2$ on six sites. The smallest value found is %.2g, "
                        "which is zero to rounding." % (0.0 if abs(min(gaps)) < 1e-9 else min(gaps)), "fig:rsector"))
    base = example[1, 1]
    names = [((1, 1), "(1,1)"), ((-1, 1), "(\\alpha,1)"), ((1, -1), "(1,\\mu)"), ((-1, -1), "(\\alpha,\\mu)")]
    bars = ["\\addplot[very thick] coordinates {(%.2f,%.4f)(%.2f,%.4f)};" % (i + 0.15, example[k] - base, i + 0.85, example[k] - base)
            for i, (k, _) in enumerate(names)]
    both = example[-1, 1] + example[1, -1] - 2 * base
    bars.append("\\addplot[thick,dashed] coordinates {(3.15,%.4f)(3.85,%.4f)};" % (both, both))
    figures.append(axis("ylabel={energy above $E(1,1)$},xtick={0.5,1.5,2.5,3.5},xticklabels={%s},xmin=0,xmax=4"
                        % ",".join("{$%s$}" % s for _, s in names), bars,
                        "The lowest energy in each of four sectors for one of these models. The dashed line is the sum of the "
                        "two single sector energies; the pair lies above it.", "fig:rlevels"))

    # what fails without the hypotheses
    fields = [float(x) for x in np.linspace(0.0, 2.0, 11)]
    frac_y = []
    seeds = []
    for _ in range(60):
        model, shifts, clocks = instance(rng, 2)
        a, b = labels(rng, model)
        seeds.append((model, shifts, clocks, a, b, float(rng.uniform(1.0, 4.0))))
    for k in fields:
        big_y = 0.0
        for model, shifts, clocks, a, b, beta in seeds:
            n = model.n
            unit = np.eye(n, dtype=int)
            sy = sum(1j * model.op(np.zeros(n, int), unit[i]) @ model.op(unit[i], np.zeros(n, int)) for i in range(n))
            sy = (sy + sy.conj().T) / 2
            pair, ga, gb = triple(model, Thermal(model.hamiltonian(shifts, clocks, -k * sy)), a, b, beta, beta / 2)
            big_y += pair > ga * gb + 1e-10
        frac_y.append((k, big_y / len(seeds)))
    worst.append(("y", frac_y))
    figures.append(axis("xlabel={field $k$ along $y$},ylabel={fraction of cases violating~\\eqref{eq:main}},ymin=0",
                        [line(frac_y, "thick,mark=*")],
                        "Sixty random models with $N=2$ with an added term $-k\\sum_i\\sigma^y_i$, which is not of the "
                        "form~\\eqref{eq:H}. The fraction of cases in which the left side of~\\eqref{eq:main} exceeds the right.",
                        "fig:ry"))

    # couplings of either sign: ten terms of each kind on four qubits, so that the signs cannot be removed by a change of basis
    model = Model(2, 4)
    space = [np.array(x) for x in itertools.product(range(2), repeat=4)][1:]
    seeds = []
    for _ in range(400):
        U = [space[i] for i in rng.choice(len(space), 10, replace=False)]
        V = [space[i] for i in rng.choice(len(space), 10, replace=False)]
        a, b = labels(rng, model)
        seeds.append(([(rng.random(), u, rng.random()) for u in U], [(rng.random(), v) for v in V], a, b))
    frac_neg = []
    for p in [float(x) for x in np.linspace(0.0, 0.5, 11)]:
        bad = 0
        for U, clocks, a, b in seeds:
            shifts = [(-J if r < p else J, u) for J, u, r in U]
            pair, ga, gb = triple(model, Thermal(model.hamiltonian(shifts, clocks)), a, b, 3.0, 1.5)
            bad += pair > ga * gb + 1e-10
        frac_neg.append((p, bad / len(seeds)))
    worst.append(("neg", frac_neg))
    figures.append(axis("xlabel={probability that a coupling $J_u$ is negative},ylabel={fraction of cases violating~\\eqref{eq:main}},ymin=0",
                        [line(frac_neg, "thick,mark=*")],
                        "Four hundred models with $N=2$ on four sites with ten shift terms and ten clock terms, each $J_u$ made "
                        "negative with the probability on the horizontal axis, $\\beta=3$, $\\tau=3/2$. The hypothesis $J_u\\ge0$ "
                        "cannot be dropped.", "fig:rneg"))

    with open(OUT, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(figures))
    for name, value in worst:
        print(name, value)


if __name__ == "__main__":
    main()
