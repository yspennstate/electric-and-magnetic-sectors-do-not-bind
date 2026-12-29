# Electric and magnetic sectors do not bind

Yitzchak Shmalo. The paper is `electric-and-magnetic-sectors-do-not-bind.pdf` (source `electric-and-magnetic-sectors-do-not-bind.tex`, pictures in `figs/`).

The programs are in `code/` and need Python 3 with numpy and scipy.

Pictures:

- `surface_fields.py`: exact correlators of an e excitation, an m excitation and both in the distance 3 surface code
  in a field. Its results are in `surface_results.json`; `fill_map.py` computes the cells of the coupling map that
  the file does not hold yet.
- `make_data_figs.py`: draws `figs/data.tex` from `surface_results.json`.
- `chain_fields.py`: order, disorder and their product on small Ising and clock chains (`figs/chain.tex`).
- `make_sector_figs.py`: the pictures for the sector theorem (`figs/sector.tex`).
- `random_models.py`: exact diagonalisation of small random clock models (`figs/random.tex`).

Checks of the inequalities on random small systems:

- `ineq_test.py`, `ineq_test2.py`, `ineq_test3.py`: the product bound at zero and positive temperature, with a
  control where the sign condition fails, and the Z_N form.
- `ineq_offdiag.py`: the entry-by-entry form.
- `ineq_sector.py`: ground energies of symmetry sectors.
- `two_charges.py`: two excitations of one type in random ferromagnets on Z_N.
