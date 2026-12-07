# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 15:45:48 2026

@author: lalat
"""

import numpy as np
from mps import MPS

Sz1 = np.diag([1.0,0.0,-1.0])
Sp1 = np.sqrt(2)* np.array([[0.0,1.0,0.0],[0.0,0.0,1.0],[0.0,0.0,0.0]])
Sm1 = Sp1.T

psi = MPS.aklt(100)
n = psi.norm()

# should reproduce correlations expectations as (4/3)(-1/3)**r
for r in range(1,10):
    zz = psi.expect({50: Sz1, 50+r: Sz1})/n 
    pm = psi.expect({50: Sp1, 50+r: Sm1}) /n
    print(r,(4/3)*(-1/3)**r,zz,pm/zz)

# Should reproduce the 0.5+0.5*(-1/3)**L behaviour
for L in range(2,10):
    psi = MPS.aklt(L)
    print(0.5+0.5*(-1/3)**L, psi.norm())    