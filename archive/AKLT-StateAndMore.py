# -*- coding: utf-8 -*-
"""
Created on Thu Oct 29 00:53:40 2026

@author: lalat
"""

import numpy as np
from functools import reduce

def basis(s):
    s = str(s).lower()
    
    p = np.array([1.0,0.0,0.0])
    o = np.array([0.0,1.0,0.0])
    m = np.array([0.0,0.0,1.0])
    
    map = {"p": p, "o": o, "m": m}

    if not all(c in map for c in s):
        raise ValueError("Input must contain only 'u' and 'd'.")    
    M = reduce(np.kron, (map[c] for c in s))
    
    return len(s),M

z = (1.0,0.0,-1.0)
T = np.array([0.0,1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0])

Sz = np.diag(z)
Tp = np.sqrt(2)*T.reshape(3,3)
Tm = np.sqrt(2)*T.reshape(3,3).T

A = np.kron(Sz,Sz) + 0.5*(np.kron(Tp,Tm)+np.kron(Tm,Tp)) 

AA = A + (1/3)*(A@A)


# This might seem like random 2x2 matrices, but they form an orthogonal basis
# for the 4 states required to describe the spin 1 system required for the AKLT
Mp = np.array([[1,0],[0,0]])
Mo = np.array([[0,1/np.sqrt(2)],[1/np.sqrt(2),0]])
Mm = np.array([[0,0],[0,1]])
Sigma = np.array([[0,1/np.sqrt(2)],[-1/np.sqrt(2),0]])

# Another interesting fact is that the multiplicatioin of the M with the sigma 
# can be used to create the actual matrices needed for the AKLT

Ap = Mp @ Sigma
Ao = Mo @ Sigma
Am = Mm @ Sigma

# Check the normalization..
I = np.zeros(4)
I = I.reshape(2,2)
A = np.empty(3, dtype=object)
A[0] = Ap  
A[1] = Ao
A[2] = Am

for _ in range(3):
    I += A[_].conj().T @ A[_] 

norm = np.sqrt(3/4)

for _ in range(3):
   A[_] = A[_]/norm 
    
I = np.zeros(4)
I = I.reshape(2,2)
for _ in range(3):
    I += A[_].conj().T @ A[_] 

print(I)

E = np.zeros(16)
E = E.reshape(4,4)
for _ in range(3):
    E += np.kron(A.conj()[_], A[_])

e, v = np.linalg.eig(E)

EV = 1/e