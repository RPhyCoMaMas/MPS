# -*- coding: utf-8 -*-
"""
Created on Fri Nov  6 03:10:52 2026

@author: lalat
"""

# -*- coding: utf-8 -*-
"""
Created on Thu Nov  5 22:02:34 2026
Original-Version
@author: lalat
"""
import numpy as np
import matplotlib.pyplot as plt

Id = np.eye(2)
Sz = 1/2*np.array([[1.0,0.0],[0.0,-1.0]])
Sp = np.array([[0.0,1.0],[0.0,0.0]])
Sm = np.array([[0.0,0.0],[1.0, 0.0]])
# Sx = 1/2*(np.array([[0.0,1.0],[1.0,0.0]]))
# Sy = 1/2*(np.array([[0.0,-1.0j],[1.0j,0]]))

def build_hamiltonian(N):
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
def energy(psi, H):
    return psi @ H @ psi / (psi @ psi)
def mps_energy(mps):
    N = len(mps)
    E = 0 
    for i in range(N-1):
        ops1 = {i:Sz,i+1:Sz}
        ops2 = {i:Sp,i+1:Sm}
        ops3 = {i:Sm,i+1:Sp}
        
        C1 = expectation(mps, ops1)
        C2 = expectation(mps, ops2)
        C3 = expectation(mps, ops3)
        
        E += C1+0.5*(C2+C3)
    return E

if __name__ == "__main__":
    N, M = 12, 6 # 1< M < N
    
    H = build_hamiltonian(N)
    E_n, Vecs = np.linalg.eigh(H)
    E0, psi_0 = E_n[0], Vecs[:,0]
    
    D_values = [1,2,4,8,16,32,64]
    
    norms = []
    corr  = []
    E_zip = []
    E_vec = []
    for D_max in D_values:
        U, A, V = decompose(psi_0, N, M, D_max, tol=1e-14)
        mps = to_mps(U, A, V)
        norm = expectation(mps, {})
        norms.append(norm)
        corr.append(expectation(mps, {4: Sz, 5: Sz}) / norm)
        E_zip.append(mps_energy(mps) / norm - E0)
        E_vec.append(energy(rebuild(U, A, V), H) - E0)   

    plt.semilogy(D_values, np.abs(E_zip), "o-", label="MPS Zipper")
    plt.semilogy(D_values, np.abs(E_vec), "x--", label="Full Vector")
    plt.xlabel("D_max")
    plt.ylabel("|E_D − E_0|")
    plt.legend()
    plt.show()
    


    
    