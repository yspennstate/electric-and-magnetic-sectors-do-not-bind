"""Figures for the sector theorem (figs/sector.tex): XY chain, and random models with and without the sign."""
import os

import numpy as np

from ineq_offdiag import operators
from ineq_sector import random_model, sector_energies
from make_data_figs import axis, figure

HERE = os.path.dirname(os.path.abspath(__file__))


def graph_excess(n, k):
    """E(odd,odd) + E(even,even) - E(odd,even) - E(even,odd) for -sum_{i<j} (XX + k ZZ) / (n-1)."""
    clock, shift = operators(2, n)
    h = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for i in range(n):
        for j in range(i + 1, n):
            bond = np.zeros(n, dtype=int)
            bond[i] = bond[j] = 1
            h -= (shift(bond) + k * clock(bond)) / (n - 1)
    ones = np.ones(n, dtype=int)
    e = sector_energies(2, n, ones, ones, h)
    return float(e[1, 1] + e[0, 0] - e[1, 0] - e[0, 1])


def scatter(control, trials, seed):
    """Points (sum of the two single sectors, joint sector), energies measured from the neutral sector."""
    rng = np.random.default_rng(seed)
    points, used = [], 0
    while used < trials:
        N, n, p, q, h = random_model(rng, control)
        e = np.linalg.eigvalsh(h)
        if e[1] - e[0] < 1e-6:
            continue
        s = sector_energies(N, n, p, q, h)
        if np.isnan(s).any() or abs(s[0, 0] - e[0]) > 1e-8:
            continue
        used += 1
        points.append((s[1, 0] + s[0, 1] - 2 * s[0, 0], s[1, 1] - s[0, 0]))
    return points


def main():
    ks = [0.05 * i for i in range(1, 41)]
    series = []
    for n, style in ((4, "thick"), (6, "thick,dashed"), (8, "thick,dotted")):
        values = [graph_excess(n, k) for k in ks]
        print("complete graph", n, "excess from", min(values), "to", max(values), flush=True)
        series.append((style, "$n=%d$" % n, ks, values))
    out = [figure("fig:xy",
                  "Example~\\ref{ex:xz} on the complete graph with $n$ vertices, $J_{ij}=1/(n-1)$ and $K_{ij}=K/(n-1)$. The excess "
                  "$E_{--}+E_{++}-E_{-+}-E_{+-}$ is never negative.",
                  axis("xlabel={$K$},ylabel={excess},legend pos=north east", series))]
    good, bad = scatter(False, 250, 21), scatter(True, 250, 22)
    def shown(points):
        return sum(x <= 12.0 and y - x <= 4.0 for x, y in points)

    def marks(points):
        return "".join("(%.3f,%.3f)" % (x, y - x) for x, y in points if x <= 12.0 and y - x <= 4.0)

    below = [sum(y < x - 1e-8 for x, y in pts) for pts in (good, bad)]
    print("below the line: sign-free", below[0], "wrong sign", below[1])
    body = ("\\begin{tikzpicture}\n\\begin{axis}[width=0.74\\textwidth,height=6cm,xlabel={sum of the two single sectors},"
            "ylabel={joint sector minus that sum},legend pos=north east,legend style={font=\\footnotesize}]\n"
            "\\addplot[only marks,mark=*,mark size=0.9pt] coordinates {%s};\n\\addlegendentry{ferromagnetic signs}\n"
            "\\addplot[only marks,mark=x,mark size=2.2pt] coordinates {%s};\n\\addlegendentry{one wrong sign}\n"
            "\\draw[thick] (axis cs:-6,0) -- (axis cs:12,0);\n\\end{axis}\n\\end{tikzpicture}"
            % (marks(good), marks(bad)))
    out.append(figure("fig:scatter",
                      "Sector energies, measured from the neutral sector, for $250$ random models with one "
                      "electric and one magnetic symmetry (dots) and $250$ with the sign of one clock term "
                      "reversed (crosses). Theorem~\\ref{thm:sectors} puts every dot on or above the line; "
                      "$%d$ of the crosses lie below it. The window shows the $%d$ dots and $%d$ crosses with "
                      "abscissa at most $12$ and ordinate at most $4$; $%d$ of the $%d$ are among them."
                      % (below[1], shown(good), shown(bad),
                         sum(y < x - 1e-8 and x <= 12.0 and y - x <= 4.0 for x, y in bad), below[1]), body))
    with open(os.path.join(HERE, "..", "figs", "sector.tex"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(out))
    if below[0]:
        raise SystemExit("a sign-free point lies below the diagonal")


if __name__ == "__main__":
    main()
