# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 01:47:25 2026

@author: lalat
"""

import numpy as np
from operators import Id, Sz, Sp, Sm

def build_hamiltonian(N):
    """Dense Heisenberg Hamiltonian (J = Jz = 1, h = 0), for small N(<12 ideally) only."""
    h = np.kron(Sz, Sz) + 0.5 * (np.kron(Sp, Sm) + np.kron(Sm, Sp))
    H = np.zeros((2**N, 2**N))
    for i in range(N - 1):
        H += np.kron(np.kron(np.eye(2**i), h), np.eye(2**(N - i - 2)))
    return H