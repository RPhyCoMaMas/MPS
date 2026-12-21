# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 01:53:30 2026

@author: lalat
"""

import numpy as np

from mpo import heisenberg_mpo
from dmrg import DMRG

psi, energies = DMRG(heisenberg_mpo(12, 1.0, 1.0, 0.0), 2, 16, 4, seed=1)
print(energies)        # should settle at -5.1420905740

for N in [12, 20, 30, 50]:
    psi, energies = DMRG(heisenberg_mpo(N, 1.0, 1.0, 0.0), 2, 16, 4, seed=1)
    print(N, energies[-1], energies[-1] / N)