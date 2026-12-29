"""Turn surface_results.json into the pgfplots figures of the paper (figs/data.tex)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def coords(xs, ys):
    return "".join(f"({x:.3f},{y:.6g})" for x, y in zip(xs, ys))


def axis(options, series):
    body = "\n".join(f"\\addplot[{style}] coordinates {{{coords(xs, ys)}}};\n\\addlegendentry{{{name}}}"
                     for style, name, xs, ys in series)
    return ("\\begin{tikzpicture}\n\\begin{axis}[width=0.74\\textwidth,height=5.4cm,"
            f"legend style={{font=\\footnotesize}},{options}]\n{body}\n\\end{{axis}}\n\\end{{tikzpicture}}")


def figure(label, caption, body):
    return (f"\\begin{{figure}}[t]\n\\centering\n{body}\n\\caption{{{caption}}}\\label{{{label}}}\n"
            "\\end{figure}\n")


def main():
    with open(os.path.join(HERE, "surface_results.json")) as handle:
        data = json.load(handle)
    t = data["times"]
    curves = data["curves"]

    def pair(key, which=0):
        return curves[key]["pairs"][which]

    def ratio(key, which=0):
        ge, gm, gp = pair(key, which)
        return [p / (a * b) for a, b, p in zip(ge, gm, gp)]

    ge, gm, gp = pair("0.3,0.3,0")
    out = [figure("fig:curves",
                  "The correlators at $g=h=0.3$, $k=0$. The pair (dashed) stays below the product of the charge "
                  "and the flux correlators (thick).",
                  axis("ymode=log,xlabel={$\\tau$},ylabel={correlator},legend pos=south west",
                       [("thin", "$G_e$", t, ge), ("thin,dotted", "$G_m$", t, gm),
                        ("very thick", "$G_eG_m$", t, [a * b for a, b in zip(ge, gm)]),
                        ("thick,dashed", "$G_{em}$", t, gp)]))]
    styles = ["thick", "thick,dashed", "thick,dotted", "thick,dash dot"]
    keys = ["0.1,0.1,0", "0.3,0.3,0", "0.6,0.6,0", "0.3,0.1,0"]
    labels = ["$g=h=0.1$", "$g=h=0.3$", "$g=h=0.6$", "$g=0.3$, $h=0.1$"]
    out.append(figure("fig:ratio",
                      "The ratio $G_{em}/(G_eG_m)$ without a $\\sigma^y$ field. It starts at $1$ and never "
                      "exceeds it.",
                      axis("xlabel={$\\tau$},ylabel={ratio},ymax=1.02,legend pos=south west",
                           [(s, n, t, ratio(k)) for s, n, k in zip(styles, labels, keys)])))
    out.append(figure("fig:far",
                      "The same ratio for a charge and a flux created by strings of two qubits each, which "
                      "cross.",
                      axis("xlabel={$\\tau$},ylabel={ratio},ymax=1.02,legend pos=south west",
                           [(s, n, t, ratio(k, 1)) for s, n, k in zip(styles, labels, keys)])))
    keys = ["0.3,0.3,0.3", "0.1,0.1,0.3", "0.0,0.0,0.3"]
    labels = ["$g=h=k=0.3$", "$g=h=0.1$, $k=0.3$", "$g=h=0$, $k=0.3$"]
    out.append(figure("fig:yfield",
                      "The ratio with a $\\sigma^y$ field. For some choices of the fields it exceeds $1$, by orders of magnitude when the "
                      "$\\sigma^y$ field is alone and moves the charge and the flux together.",
                      axis("ymode=log,xlabel={$\\tau$},ylabel={ratio},legend pos=north west",
                           [(s, n, t, ratio(k)) for s, n, k in zip(styles, labels, keys)])))
    rows = data["map"]
    grid = sorted({row[0] for row in rows})
    cells = []
    low = min(row[3] for row in rows)
    for g, h, _, last in rows:
        i, j = grid.index(h), grid.index(g)
        shade = int(round(70 * (1 - last) / max(1 - low, 1e-9)))
        cells.append(f"\\fill[black!{shade}] ({i},{j}) rectangle ++(1,1);"
                     f"\\node[font=\\tiny] at ({i + 0.5},{j + 0.5}) {{{last:.3f}}};")
    ticks = "".join(f"\\node[font=\\tiny] at ({i + 0.5},-0.35) {{{v}}};\\node[font=\\tiny] at (-0.45,{i + 0.5}) {{{v}}};"
                    for i, v in enumerate(grid))
    size = len(grid)
    body = ("\\begin{tikzpicture}[scale=0.82]\n" + "\n".join(cells) +
            f"\n\\draw[black!50] (0,0) grid ({size},{size});\n{ticks}\n"
            f"\\node at ({size / 2},-1) {{$h$}};\\node at (-1.3,{size / 2}) {{$g$}};\n\\end{{tikzpicture}}")
    worst = max(row[2] for row in rows)
    out.append(figure("fig:map",
                      f"The ratio $G_{{em}}/(G_eG_m)$ at $\\tau=6$ over the fields $g,h$, with $k=0$. The "
                      f"largest value over all $\\tau$ and all cells is ${worst:.6f}$.", body))
    target = os.path.join(HERE, "..", "figs")
    os.makedirs(target, exist_ok=True)
    with open(os.path.join(target, "data.tex"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(out))
    print("largest sign-free ratio", worst, "cells", len(rows), "smallest ratio at tau=6", low)


if __name__ == "__main__":
    main()
