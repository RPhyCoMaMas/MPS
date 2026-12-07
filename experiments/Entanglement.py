# -*- coding: utf-8 -*-
"""
Created on Sat Nov 21 20:38:47 2026

@author: lalat
"""

import numpy as np
from mps import MPS, add_mps

k = 25 # Center
N = 50
d = 2
D = 12
seed = 121

psi = MPS.random(N, d, D,seed=seed)
psi0 = psi.copy()
psi0.canonicalize(k)

print(np.isclose(psi.norm(),psi0.norm()))




