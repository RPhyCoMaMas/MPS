# -*- coding: utf-8 -*-
"""
Created on Sat Nov 21 20:46:24 2026

@author: lalat
"""
import numpy as np
from mps import MPS, add_mps

psi1 = MPS.random(50,2,12,seed=121)
psi2 = MPS.random(50,2,12,seed=122)

a = psi1.copy()
b = psi2.copy()

c = MPS(add_mps(a.tensor, b.tensor))
print(max(T.shape[2] for T in c.tensor))
n_before = c.norm()

for _ in [24,12,11,10,9,6]:
    c.compress(_,1e-12)
    print(max(T.shape[2] for T in c.tensor))
    print(np.isclose(c.norm(), n_before, rtol=1e-10, atol=0))
    print(np.isclose(c.norm(), 4 * a.norm(), rtol=1e-10, atol=0))
    print(c.norm()/n_before)

b.tensor[0] = -b.tensor[0]

c = MPS(add_mps(a.tensor, b.tensor))
print(max(T.shape[2] for T in c.tensor))
n_before = c.norm()

for _ in [24,12,11,10,9,6]:
    c.compress(_,1e-12)
    print(max(T.shape[2] for T in c.tensor))
    print(np.isclose(c.norm(), n_before, rtol=1e-10, atol=0))
    print(np.isclose(c.norm(), 4 * a.norm(), rtol=1e-10, atol=0))
    print(c.norm()/(a.norm()))