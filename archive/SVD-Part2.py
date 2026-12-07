# -*- coding: utf-8 -*-
"""
Created on Sat Oct 24 12:43:04 2026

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
#========================================================================
#============== Right Side ==============================================
#========================================================================
n, psi_1 = vector("ududu")
n, psi_2 = vector("dudud")

psi_0 = (psi_1-psi_2)/np.sqrt(2)
 
U = np.empty(n, dtype=object)
psi_n = psi_0
m=1
for d in range(n):
    # print(d,"d")
    A = psi_n.reshape(2*(m),2**(n-(d+1)))
    Ui, s, Vh = np.linalg.svd(A, full_matrices=False)
    U[d] = Ui
    m = len(s)
    # print(m,"m")
    psi_n = np.diag(s) @ Vh
    
for a in range(n):
    x, y = U[a].shape
    print(x*y)
#========================================================================
#============== Left Side ===============================================
#========================================================================
n, psi_1 = vector("ududu")
n, psi_2 = vector("dudud")

psi_0 = (psi_1+psi_2)/np.sqrt(2)
 
V = np.empty(n, dtype=object)
psi_n = psi_0
m=1
for d in range(n):
    # print(d,"d")
    A = psi_n.reshape(2**(n-(d+1)),2*(m))
    Uh, s, Vi = np.linalg.svd(A, full_matrices=False)
    V[d] = Vi
    m = len(s)
    # print(m,"m")
    psi_n = Uh @ np.diag(s)
    
for a in range(n):
    x, y = V[a].shape
    print(x*y)
#========================================================================
#============== Both Sides ==============================================
#========================================================================

    
U[0] = U[0].reshape(1,2,2)
U1 = U[0][:,1,:]
U[1] = U[1].reshape(2,4,2)
U2 = U[1][:,0,:]
U[2] = U[2].reshape(2,8,2)    
U3 = U[2][:,1,:]
U[3] = U[3].reshape(2,4,2)    
U4 = U[3][:,0,:]
U[4] = U[4].reshape(2,2,1)    
U5 = U[4][:,1,:]

U_translated = []

for a in range(n):
    x, y = U[a].shape
    U_reshaped = U[a].reshape(x // 2, 2, y) if a > 0 else U[a].reshape(1, 2, y)

    U_translated.append(U_reshaped[:, a % 2, :])

for a in range(len(U) - 1):
    result = U_translated[a] @ U_translated[a + 1]


A = np.empty(3,dtype=object)
A[0] = np.array([[0.0,np.sqrt(2/3)],[0.0,0.0]]) 
A[1] = np.array([[-1/np.sqrt(3),0.0],[0.0,1/np.sqrt(3)]])
A[2] = np.array([[0.0,0.0],[-np.sqrt(2/3),0.0]])

E = np.zeros(16)
E = E.reshape(4,4)

for _ in range(3):
    E += np.kron(A[_].conj(),A[_])
    
A = np.empty(3,dtype=object)
A[0] = np.array([[0.0,np.sqrt(1/2)],[0.0,0.0]]) 
A[1] = np.array([[-1/2,0.0],[0.0,1/2]])
A[2] = np.array([[0.0,0.0],[-np.sqrt(1/2),0.0]])

E = np.zeros(16)
E = E.reshape(4,4)

for _ in range(3):
    E += np.kron(A[_].conj(),A[_])
    



