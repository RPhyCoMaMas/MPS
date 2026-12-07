# -*- coding: utf-8 -*-
"""
Created on Mon Nov 23 16:51:41 2026

@author: lalat
"""

import numpy as np
from mps import MPS

psi = MPS.random(10,2,15)
phi = MPS.random(10,2,15)

print(psi.norm())
print(phi.norm())

print(psi.overlap(phi))

print(np.abs(psi.overlap(phi))/np.sqrt(psi.norm()*phi.norm()))

def left_env(bra, ket, cut, ops=None):
    if ops is None:
        ops = {}
    d = bra[0].shape[1]
    C = np.array([[1.0]]) 
    for k in range(cut):
        B, K = bra[k], ket[k]
        O = ops.get(k,np.eye(d))
        C_new = 0
        for s in range(d):
            for sp in range(d):
                if O[s,sp] != 0:
                    C_new = C_new + O[s,sp] * (B[:,s,:].conj().T @ C @ K[:,sp,:])
        C = C_new
    return C
    

def right_env(bra, ket, cut, ops=None):
    if ops is None:
        ops = {}
    d = bra[0].shape[1]
    C = np.array([[1.0]]) 
    for k in range(len(bra)-1,cut,-1):
        B, K = bra[k], ket[k]
        O = ops.get(k,np.eye(d))
        C_new = 0
        for s in range(d):
            for sp in range(d):
                if O[s,sp] != 0:
                    C_new = C_new + O[s,sp] * (B[:,s,:].conj() @ C @ K[:,sp,:].T)
        C  = C_new
    return C

N = len(psi.tensor)

L = [left_env(psi.tensor, phi.tensor, _, {}) for _ in range(N+1)]
R = [right_env(psi.tensor, phi.tensor, _, {}) for _ in range(N)]

for k in range(N):
    print(np.sum(L[k + 1] * R[k]))

for k in range(N):
    print(k, np.isclose(np.sum(L[k + 1] * R[k]), psi.overlap(phi), rtol=1e-14, atol=0))
                                                             