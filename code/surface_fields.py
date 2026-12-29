"""Distance 3 surface code (13 qubits) in a field: exact correlators of an e, an m and both.

H = sum_checks (1 - S)/2 - h sum X - g sum Z - k sum Y.  With k = 0 the couplings are sign free.
G_O(t) = <O psi0| exp(-t (H - E0)) |O psi0>.
"""
import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, expm_multiply

QUBITS = [(r, c) for r in range(5) for c in range(5) if (r + c) % 2 == 0]
N = len(QUBITS)
DIM = 1 << N
INDEX = np.arange(DIM)


def mask(sites):
    return sum(1 << QUBITS.index(s) for s in sites)


def neighbours(r, c):
    return [s for s in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)) if s in QUBITS]


STARS = [mask(neighbours(r, c)) for r in (0, 2, 4) for c in (1, 3)]
PLAQUETTES = [mask(neighbours(r, c)) for r in (1, 3) for c in (0, 2, 4)]


def parity(bits):
    out = np.zeros(DIM, dtype=np.int8)
    for q in range(N):
        if bits >> q & 1:
            out ^= (INDEX >> q & 1).astype(np.int8)
    return 1.0 - 2.0 * out


def x_op(bits):
    return sp.csr_matrix((np.ones(DIM), (INDEX ^ bits, INDEX)), shape=(DIM, DIM))


def z_op(bits):
    return sp.diags(parity(bits)).tocsr()


def y_op(q):
    phase = 1j * parity(1 << q)
    return sp.csr_matrix((phase, (INDEX ^ (1 << q), INDEX)), shape=(DIM, DIM))


DIAG_B = sum((1.0 - parity(p)) / 2 for p in PLAQUETTES)
SUM_A = sum(x_op(s) for s in STARS)
SUM_X = sum(x_op(1 << q) for q in range(N))
DIAG_Z = sum(parity(1 << q) for q in range(N))
SUM_Y = sum(y_op(q) for q in range(N))


def hamiltonian(g, h, k=0.0):
    ham = sp.diags(DIAG_B + len(STARS) / 2 - g * DIAG_Z) - 0.5 * SUM_A - h * SUM_X
    if k:
        ham = ham - k * SUM_Y
    return ham.tocsr()


def correlators(g, h, k, pairs, times):
    """For each (O_e, O_m) pair return arrays G_e, G_m, G_psi on the time grid."""
    ham = hamiltonian(g, h, k)
    vals, vecs = eigsh(ham, k=1, which="SA", tol=1e-12, ncv=40)
    e0, ground = vals[0], vecs[:, 0]
    shifted = ham - e0 * sp.identity(DIM, format="csr")
    step = times[1] - times[0]
    out = []
    for oe, om in pairs:
        states = np.column_stack([oe @ ground, om @ ground, oe @ (om @ ground)])
        current = states.astype(complex if k else float)
        rows = [np.real(np.sum(states.conj() * current, axis=0))]
        for _ in times[1:]:
            current = expm_multiply(-step * shifted, current)
            rows.append(np.real(np.sum(states.conj() * current, axis=0)))
        out.append(np.array(rows).T.tolist())
    return float(e0), out


PAIRS = [(z_op(mask([(2, 0)])), x_op(mask([(0, 2)]))),
         (z_op(mask([(2, 0), (2, 2)])), x_op(mask([(0, 2), (2, 2)])))]
TIMES = np.linspace(0.0, 8.0, 33)


def main():
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "surface_results.json")
    result = {"times": TIMES.tolist(), "curves": {}, "map": []}

    def save():
        with open(out_path, "w") as handle:
            json.dump(result, handle)

    for g, h, k in [(0.1, 0.1, 0), (0.3, 0.3, 0), (0.6, 0.6, 0), (0.3, 0.1, 0), (0.3, 0.3, 0.3),
                    (0.1, 0.1, 0.3), (0.0, 0.0, 0.3)]:
        e0, out = correlators(g, h, k, PAIRS, TIMES)
        result["curves"][f"{g},{h},{k}"] = {"E0": e0, "pairs": out}
        ge, gm, gp = map(np.array, out[0])
        print(g, h, k, "max ratio", float(np.max(gp / (ge * gm))), "min", float(np.min(gp / (ge * gm))), flush=True)
        save()
    grid = [0.0, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.3]
    for g in grid:
        for h in grid:
            _, out = correlators(g, h, 0, PAIRS[:1], np.linspace(0.0, 6.0, 7))
            ge, gm, gp = map(np.array, out[0])
            ratio = gp / (ge * gm)
            result["map"].append([g, h, float(ratio.max()), float(ratio[-1])])
        print("map row", g, "largest ratio", max(row[2] for row in result["map"]), flush=True)
        save()


if __name__ == "__main__":
    main()
