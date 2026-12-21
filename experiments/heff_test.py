# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 01:51:29 2026

@author: lalat
"""

import numpy as np

from mps import MPS
from mpo import heisenberg_mpo, MPO_env_left, MPO_env_right
from exact import build_hamiltonian

N = 12
k = 2
H = build_hamiltonian(N)
E, V = np.linalg.eigh(H)
gs = MPS.from_vector(V[:,0],12,6,64,1e-14)

gs.canonicalize(k)
mpo = heisenberg_mpo(N, 1.0, 1.0, 0.0)
L = MPO_env_left(mpo, gs.tensor, gs.tensor, k)
R = MPO_env_right(mpo, gs.tensor, gs.tensor, k)

H_eff = np.einsum('awc,wstv,bvd->asbctd', L,mpo[k],R) 

n = gs.tensor[k].size
Hm = H_eff.reshape(n,n)
v = gs.tensor[k].reshape(-1)

print(v @ Hm @ v)
print(np.allclose(Hm @ v, E[0] *v))
print(np.linalg.eigvalsh(Hm)[0],E[0])