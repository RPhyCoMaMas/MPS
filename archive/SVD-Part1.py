# -*- coding: utf-8 -*-
"""
Created on Fri Oct 16 17:26:05 2026

@author: lalat
"""

import numpy as np
from functools import reduce

up, down = np.array([1.0,0.0]),np.array([0.0,1.0])


def vector(s):
    up, down = np.array([1.0,0.0]),np.array([0.0,1.0])
    s = str(s).lower()
    
    map = {"u": up, "d": down}

    if not all(c in map for c in s):
        raise ValueError("Input must contain only 'u' and 'd'.")
    M = reduce(np.kron, (map[c] for c in s))
    
    return len(s),M
a = 0
b = 1         
L, psi1 = vector("ududu")
L, psi2 = vector("dudud")
L, psi3 = vector("uddud")
L, psi4 = vector("duudd")

psi = ((psi1-psi2)/np.sqrt(2)-(psi3-psi4)/np.sqrt(2))/np.sqrt(2)

U = np.empty(L, dtype=object)
psi_n = psi
for a in range(L):
    A = psi_n.reshape(2*b,2**(L-(a+1)))
    Ui, s, Vh = np.linalg.svd(A, full_matrices=False)
    D = 0
    for k in range(len(s)):
        if s[k] > 1e-6:
            D += 1
        else:
            Ui = Ui[:, :D]
            Vh = Vh[:D, :]
            s = s[:D]
            break
        
    b = len(s[:D])
    psi_n = np.diag(s[:D]) @ Vh
    U[a] = Ui
    
for a in range(4):
    print(U[a].shape)

if a < L - 1:
    p = s[:D]**2
    S = -np.sum(p * np.log2(p))
    print(f"cut after site {a+1}: D = {D}, S = {abs(S):.4f} bits")


B = psi.reshape(2*a,2**(L-2))
U2, s, Vh = np.linalg.svd(B, full_matrices=False)
a = len(s)

psi_n = np.diag(s) @ Vh
C = psi_n.reshape(2*a,2**(L-3))
U3, s, Vh = np.linalg.svd(C, full_matrices=False)
a = len(s)

psi_n = np.diag(s) @ Vh
D = psi_n.reshape(2*a,2**(L-4))
U4, s, Vh = np.linalg.svd(D, full_matrices=False)
