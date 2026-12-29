"""Compute the cells of the coupling map that surface_results.json does not hold yet."""
import json
import os

import numpy as np

from surface_fields import PAIRS, correlators

GRID = [0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3]


def main():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "surface_results.json")
    with open(path) as handle:
        result = json.load(handle)
    have = {(row[0], row[1]) for row in result["map"]}
    missing = [(g, h) for g in GRID for h in GRID if (g, h) not in have]
    print("cells present", len(have), "missing", len(missing), flush=True)
    for g, h in missing:
        _, out = correlators(g, h, 0, PAIRS[:1], np.linspace(0.0, 6.0, 7))
        ge, gm, gp = map(np.array, out[0])
        ratio = gp / (ge * gm)
        result["map"].append([g, h, float(ratio.max()), float(ratio[-1])])
        with open(path, "w") as handle:
            json.dump(result, handle)
        print(g, h, float(ratio.max()), float(ratio[-1]), flush=True)


if __name__ == "__main__":
    main()
