[README.md](https://github.com/user-attachments/files/35300683/README.md)
# MPS
MPS — Matrix Product States

A small Python library for one-dimensional quantum lattice systems written as
**matrix product states (MPS)**, built step by step while working through

- U. Schollwöck, *The density-matrix renormalization group in the age of matrix
  product states*, Annals of Physics 326, 96 (2011)
- F. Verstraete, D. Porras, J. I. Cirac, *DMRG and periodic boundary conditions:
  a quantum information perspective*, Phys. Rev. Lett. 93, 227205 (2004)

The goal is understanding, not speed: every algorithm is written out explicitly
and checked against exact results.

---

## Repository structure

```
mps/
├── mps.py          # the library: helper functions and the MPS class
├── experiments/    # scripts that use the library (tests, plots, physics)
├── archive/        # earlier learning scripts, kept for reference
└── README.md
```

---

## Conventions

These hold everywhere in the code.

| Item | Convention |
|---|---|
| Site tensor | 3-index NumPy array, shape `(left bond, spin, right bond)` |
| MPS | Python list of site tensors, site 0 first |
| Edges | first tensor has left bond 1, last tensor has right bond 1 |
| Spin-1/2 basis | index 0 = ↑, index 1 = ↓ (so `Sz = diag(+1/2, -1/2)`) |
| Spin-1 basis | index 0 = +1, index 1 = 0, index 2 = −1 |
| Bond `k` | the cut between site `k` and site `k+1` (bonds 0 … N−2) |
| Full vector ordering | site 0 is the most significant digit (same as `np.kron`) |
| Overlaps | `a.overlap(b)` = ⟨a\|b⟩, i.e. `a` is the (conjugated) bra |
| Environments | matrices of shape `(bra bond, ket bond)` |
| Truncation tolerance | relative: singular values below `tol * s[0]` are dropped |

**Canonical form.** An MPS with `center = c` is in mixed-canonical form: tensors
left of `c` are left-normalized, tensors right of `c` are right-normalized, and
the whole norm sits in the tensor at `c`. `center = None` means the MPS is not
(known to be) canonical.

---

## The `MPS` class

### Creating states

| Method | Description |
|---|---|
| `MPS(tensors, center=None)` | wrap a list of site tensors |
| `MPS.random(N, d, D, seed=None)` | random Gaussian tensors, bond dimension `D` |
| `MPS.product("udud")` | product state from a string of `u`/`d` |
| `MPS.aklt(L)` | AKLT state (spin-1, bond dimension 2), open boundaries |
| `MPS.from_vector(psi, M, D_max, tol)` | MPS from a full state vector by successive SVDs |
| `psi + phi` | sum of two MPS (bond dimensions add) |
| `psi.copy()` | independent copy |

### Canonical forms and compression

| Method | Description |
|---|---|
| `canonicalize(center=None)` | bring into mixed-canonical form (default: middle site); state unchanged |
| `move_right(D_max, tol)` | shift the center one site right (with optional truncation) |
| `move_left(D_max, tol)` | shift the center one site left (with optional truncation) |
| `compress(D_max, tol)` | SVD compression: canonicalize at 0, sweep right with truncation |

### Measurements

| Method | Description |
|---|---|
| `norm()` | ⟨ψ\|ψ⟩ |
| `expect(ops)` | ⟨ψ\|O\|ψ⟩ for a product of single-site operators, e.g. `{4: Sz, 5: Sz}` |
| `overlap(other, ops=None)` | ⟨self\|O\|other⟩ |
| `sv(bond)` | Schmidt weights s² across a bond |
| `ent(bond)` | von Neumann entanglement entropy across a bond |
| `bond_dims()` | shapes of all site tensors |
| `vecize()` | full state vector (small systems only, guarded by `max_entries`) |

Note: `expect` and `overlap` return unnormalized values; divide by `norm()` for
expectation values of unnormalized states.

---

## Helper functions in `mps.py`

| Function | Purpose |
|---|---|
| `zipper(bra, ket, ops)` | full contraction ⟨bra\|O\|ket⟩ site by site |
| `left_env(bra, ket, cut, ops)` | contraction of sites 0 … cut−1 |
| `right_env(bra, ket, cut, ops)` | contraction of sites cut+1 … N−1 |
| `canonicalize(mps, center)` | left and right sweeps with SVD (no truncation) |
| `truncate(U, s, Vh, D_max, tol)` | keep the largest singular values (at least one) |
| `move_right`, `move_left` | single center moves on a tensor list |
| `retro(mps)` | contract an MPS into its full vector |
| `decompose(psi, N, M, D_max, tol)`, `to_mps(U, A, V)` | vector → MPS |

---

## Quick example

```python
import numpy as np
from mps import MPS

Sz = np.diag([1.0, 0.0, -1.0])          # spin-1

psi = MPS.aklt(100)
n = psi.norm()
print(psi.expect({50: Sz, 51: Sz}) / n)  # -4/9
print(psi.ent(50))                       # ln 2
```

---

## Verified results

Checks that the code reproduces:

- **Exact reconstruction**: `MPS.from_vector(psi).vecize()` equals `psi`
- **Heisenberg chain (N = 12)**: ground-state energy −5.1421 from the MPS
  alone; energy error vs. bond dimension matches the full-vector result
- **AKLT (L = 100)**: norm ½ + ½(−1/3)^L, correlations
  ⟨S^z_i S^z_{i+r}⟩ = (4/3)(−1/3)^r, ⟨S⁺S⁻⟩ = 2⟨S^z S^z⟩ (SU(2) symmetry),
  entanglement ln 2 in the bulk
- **Entanglement**: product states 0, cat state ln 2 at every bond
- **Canonical forms**: state unchanged, normalization conditions satisfied,
  norm in the center tensor, for every choice of center
- **Addition and compression**: ψ + ψ compresses back to the original bond
  dimension without loss; ψ − ψ has norm ~10⁻²⁹ relative to ψ
- **Environments**: `left_env` and `right_env` combine to the full overlap at
  every bond

---

## Requirements

- Python 3.10+
- NumPy ≥ 2.0 (`np.linalg.svdvals`)
- Matplotlib (for the experiments)

---

## Roadmap

- [x] MPS from state vectors, truncation (Schollwöck §4.1)
- [x] Overlaps, expectation values, correlations, transfer matrices (§4.2)
- [x] Adding MPS (§4.3)
- [x] Left-, right- and mixed-canonical forms (§4.4)
- [x] SVD compression (§4.5.1)
- [x] Entanglement entropy from the MPS
- [ ] Iterative (variational) compression (§4.5.2)
- [ ] Matrix product operators (MPO) (§5)
- [ ] Variational ground-state search / DMRG (§6)
- [ ] Time evolution (TEBD / TDVP)
- [ ] Periodic boundary conditions (Verstraete–Porras–Cirac)
