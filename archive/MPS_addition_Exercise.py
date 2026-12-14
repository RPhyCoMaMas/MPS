# -*- coding: utf-8 -*-
"""
Created on Tue Nov 17 21:40:22 2026

@author: lalat
"""

import numpy as np

Id = np.eye(2)
Sz = 1/2*np.array([[1.0,0.0],[0.0,-1.0]])
Sp = np.array([[0.0,1.0],[0.0,0.0]])
Sm = np.array([[0.0,0.0],[1.0, 0.0]])


def build_hamiltonian(N):
    Id = np.eye(2)
    Sz = 1/2*np.array([[1.0,0.0],[0.0,-1.0]])
    Sp = np.array([[0.0,1.0],[0.0,0.0]])
    Sm = np.array([[0.0,0.0],[1.0, 0.0]])
    H = np.zeros((2**N,2**N))
    h = np.kron(Sz, Sz) + 0.5 * (np.kron(Sp, Sm) + np.kron(Sm, Sp))


    for i in range(N-1):
        left = np.eye(2**i)    
        right = np.eye(2**(N-i-2))
        H += np.kron(np.kron(left,h),right)
    return H
def decompose(psi, N, M, D_max, tol):        
    b = 1
    U = np.empty(M-1, dtype = object)
    psi_l = psi
    for a in range(M-1):
        A = psi_l.reshape(2*b,2**(N-(a+1)))
        Ui, s, Vh = np.linalg.svd(A, full_matrices=False)
        D = 0
        for k in range(len(s)):
            if s[k] > tol and D < D_max:
                D += 1
            else:
                Ui = Ui[:, :D]
                Vh = Vh[:D, :]
                s = s[:D]
                break
        U[a] = Ui
        b = len(s)
        psi_l = np.diag(s) @ Vh
        
    d = 1
    V = np.empty(N-M, dtype = object)
    psi_r = psi_l
    for a in range(N-M):
        A = psi_r.reshape(-1,2*d)
        Uh, s, Vi = np.linalg.svd(A, full_matrices=False)
        D = 0
        for k in range(len(s)):
            if s[k] > tol and D < D_max:
                D += 1
            else:
                Vi = Vi[:D, :]
                Uh = Uh[:, :D]
                s = s[:D]
                break
        
        V[a] = Vi
        d = len(s)
        psi_r =  Uh @ np.diag(s)

    dim_l = psi_l.shape[0]
    dim_r = psi_r.shape[1]
    A = psi_r.reshape(dim_l,2, dim_r)
    
    return U, A, V
def to_mps(U,A,V):
    mps = []
    for Uk in U:
        rows, cols = Uk.shape
        mps.append(Uk.reshape(rows//2,2,cols))
    mps.append(A)
    for Vk in reversed(V):
        rows, cols = Vk.shape
        mps.append(Vk.reshape(rows, 2, cols//2))
    return mps
def add_mps(mps_a, mps_b):
    N = len(mps_a)
    mps = [np.concatenate((mps_a[0],mps_b[0]), axis = 2)]
    for k in range(1,N-1):
        Dl_a, d, Dr_a = mps_a[k].shape
        Dl_b, _, Dr_b = mps_b[k].shape
        bl = np.zeros((Dl_a+Dl_b, d, Dr_a+Dr_b))
        bl[:Dl_a,:,:Dr_a] = mps_a[k]
        bl[Dl_a:,:,Dr_a:] = mps_b[k]
        mps.append(bl)
    mps.append(np.concatenate((mps_a[N-1],mps_b[N-1]), axis = 0))
    return mps
def expectation(mps, ops):
    d = mps[0].shape[1]
    C = np.array([[1.0]])
    for k,T in enumerate(mps):
        O = ops.get(k,np.eye(d))
        C_new = 0
        for s in range(d):
            for sp in range(d):
                if O[s,sp] != 0:
                    C_new = C_new + O[s,sp] * (T[:,s,:].conj().T @ C @ T[:,sp,:])
        C = C_new
    return C[0,0]
# Rebuild SVD U,A,V to a state (U and or V to Psi, (left and right zippers))
def rebuild(U,A,V):
    dim_l,_, dim_r = A.shape
    L = U[0]
    for k in range(1, len(U)):
        rows, cols = U[k].shape
        Uk = U[k].reshape(rows//2,2*cols)
        L = (L @ Uk).reshape(-1,cols)
            
    R = V[0]
    for k in range(1,len(V)):
        rows, cols = V[k].shape
        Vk = V[k].reshape(rows*2, cols//2)
        R = (Vk @ R).reshape(rows, -1)
        
    A = A.reshape(dim_l,2*dim_r)
    Psi = ((L @ A).reshape(-1,dim_r) @ R).reshape(-1)
    
    return Psi
# General version of rebuild (from mps -> psi)
def retro(mps):
    _,x,y = mps[0].shape
    L = mps[0].reshape(x,y)
    for k in range(1,len(mps)):
        l, d, r = mps[k].shape
        U = mps[k].reshape(l,d*r)
        L = (L @ U).reshape(-1,r)
    psi = L.reshape(-1)
    return psi

N = 10
M = 3
D_max = 32
tol = 1e-12

H = build_hamiltonian(N)

E_n, Vecs = np.linalg.eigh(H)
E_0, psi1_0, psi2_0 = E_n[0], Vecs[:,0], Vecs[:,1]

U1, A1, V1 = decompose(psi1_0, N, M, D_max, tol)
U2, A2, V2 = decompose(psi2_0, N, M, D_max, tol)

mps_a = to_mps(U1, A1, V1)
mps_b = to_mps(U2, A2, V2)

mps = add_mps(mps_a, mps_b)

norm = expectation(mps, {})

print(norm)




    