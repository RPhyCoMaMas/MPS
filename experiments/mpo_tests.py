# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 01:48:16 2026

@author: lalat
"""

import numpy as np

from mps import MPS, retro
from mpo import heisenberg_mpo, mpo_to_mtx, MPO_MPS
from exact import build_hamiltonian

# MPO vs full Hamiltonian
for N in range(2, 9):
    mpo = heisenberg_mpo(N, 1.0, 1.0, 0.0)
    print(N, np.allclose(mpo_to_mtx(mpo), build_hamiltonian(N)))

# MPO applied to an MPS vs matrix times vector
N = 6
mpo = heisenberg_mpo(N, 1.0, 1.0, 0.0)
A = MPS.random(N, 2, 4, seed=1).tensor

new = MPO_MPS(mpo, A)
print(np.allclose(retro(new), mpo_to_mtx(mpo) @ retro(A)))