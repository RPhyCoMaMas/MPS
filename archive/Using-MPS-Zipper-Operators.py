# -*- coding: utf-8 -*-
"""
Created on Thu Nov  5 22:02:34 2026
Original-Version
@author: lalat
"""
import numpy as np
from functools import reduce
import matplotlib.pyplot as plt

Id = np.eye(2)
Sz = 1/2*np.array([[1.0,0.0],[0.0,-1.0]])
Sp = np.array([[0.0,1.0],[0.0,0.0]])
Sm = np.array([[0.0,0.0],[1.0, 0.0]])
Sx = 1/2*(np.array([[0.0,1.0],[1.0,0.0]]))
Sy = 1/2*(np.array([[0.0,-1.0j],[1.0j,0]]))

def build_hamiltonian(N):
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

def expectation(mps, ops):
    C = np.array([[1.0]])
    for k,T in enumerate(mps):
        O = ops.get(k,Id)
        C_new = 0
        for s in range(2):
            for sp in range(2):
                if O[s,sp] != 0:
                    C_new = C_new + O[s,sp] * (T[:,s,:].conj().T @ C @ T[:,sp,:])
        C = C_new
    return C[0,0]
        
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
    # The shape depends on D_max, to calculate use L = np.zeros((2**(M-1),dim_l))
    # The shape depends on D_max, to calculate use R = np.zeros((dim_r, 2**(N-M)))
    dim_l = psi_l.shape[0]
    dim_r = psi_r.shape[1]
    A = psi_r.reshape(dim_l,2, dim_r)
    # print(np.sum(np.abs(A)**2))
    return U, A, V, dim_l, dim_r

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

def rebuild(U,A,V,dim_l,dim_r):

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

def energy(psi, H):
    return psi @ H @ psi / (psi @ psi)

if __name__ == "__main__":
    N = 12
    D_max = 8
    M = 5
    
    H = build_hamiltonian(N)
    E_n, Vecs = np.linalg.eigh(H)
    E0, psi_0 = E_n[0], Vecs[:,0]
    # No operator Zipper method
    D_values = [1,2,4,8,16,32,64]
    Ci = []
    psi_l = psi_0
    Ai = []
    for D_max in D_values:
        U, A, V, dim_l, dim_r = decompose(psi_l, N, M, D_max, tol=1e-14)
        mps = to_mps(U,A,V)
        C = np.array([[1.0]])
        for T in mps:
            C = T[:, 0, :].conj().T @ C @ T[:, 0, :] + T[:, 1, :].conj().T @ C @ T[:, 1, :]  
        Ci.append(C[0,0])
        Ai.append(np.sum(np.abs(A)**2))
        
    Sz = np.array([[1.0,0.0],[0.0,-1.0]])*0.5
    # Basic Zipper method selecting the sites manually instead of using an operator and a site with a function
    Cj = []
    psi_l = psi_0
    Aj = []
    for D_max in D_values:
        U, A, V, dim_l, dim_r = decompose(psi_l, N, M, D_max, tol=1e-12)
        mps = to_mps(U,A,V)
        s1, s2 = 4, 5
        C = np.array([[1.0]])
        for k,T in enumerate(mps):
            if k in (s1,s2):
                C = 1/2*(T[:, 0, :].conj().T @ C @ T[:, 0, :]) - 1/2*(T[:, 1, :].conj().T @ C @ T[:, 1, :])
            else:
                C = T[:, 0, :].conj().T @ C @ T[:, 0, :] + T[:, 1, :].conj().T @ C @ T[:, 1, :] 
        Cj.append(C[0,0])
        Aj.append(np.sum(np.abs(A)**2))
    # Comparing the energy of the states using Zipper method (efficient calcualation of Energy)
    Ei = []
    Enorm_i = []
    Eex = energy(psi_0, H)
    Differences = []
    for D_max in D_values:
        U, A, V, dim_l, dim_r = decompose(psi_l, N, M, D_max, tol=1e-14)
        mps = to_mps(U,A,V)
        E = 0 
        for i in range(N-1):
            ops1 = {i:Sz,i+1:Sz}
            ops2 = {i:Sp,i+1:Sm}
            ops3 = {i:Sm,i+1:Sp}
            
            C1 = expectation(mps, ops1)
            C2 = expectation(mps, ops2)
            C3 = expectation(mps, ops3)
            
            E += C1+0.5*(C2+C3)
        Ei.append(E)
        Z = expectation(mps, {})
        Enorm = E/Z
        Enorm_i.append(Enorm)
        Diff = Enorm - Eex
        Differences.append(Diff)
    # Comparing the Groundstate results from the MPS rebuild and the original State (exact)    
    errors = []
    for D_max in D_values:
        U,A,V,dim_l,dim_r = decompose(psi_0,N,M,D_max,tol=1e-14)
        Psi = rebuild(U,A,V,dim_l,dim_r)
        errors.append(energy(Psi,H) - E0)
        # E_D = Psi.conj() @ H @ Psi / (Psi.conj() @ Psi)
        # print(f"The groundstate energy of the state is {E_exact}, and the approximation with D max {D_max} is {E_D}")
    plt.semilogy(D_values, np.abs(errors), "o-", label="full vector")
    plt.semilogy(D_values, np.abs(Differences), "x--", label="MPS zipper")
    plt.xlabel("D_max")
    plt.ylabel("|E_D − E_0|")
    plt.legend()
    plt.show()