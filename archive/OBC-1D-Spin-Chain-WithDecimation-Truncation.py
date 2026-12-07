# -*- coding: utf-8 -*-
"""
Created on Fri Oct 30 16:51:10 2026

@author: lalat
"""
import numpy as np
import matplotlib.pyplot as plt
from math import factorial 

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

# Note: One can check that psi is correct by evaluating the number of elements
# that are non zero. In AKLT there is the same amount of up and downs, 
# therefore the number should be equal to 
# factorial(N)/(factorial(N/2)*factorial(N/2))             for even
# factorial(N)/(factorial(N/2+0.5)*factorial(N/2-0.5))     for odd

# if N % 2 == 1:    
#     nz = factorial(N)/(factorial(N // 2)*factorial(N // 2 + 1))
# else:
#     nz = factorial(N)/(factorial(N//2)*factorial(N//2))

# n_psi = np.sum(np.abs(psi_0)> 1e-12) 
# if nz == n_psi:
#     print(f"Values seem to be correct: {nz}" )
# else:
#     print(f"Something is fishy... Nz is {nz} but psi has {n_psi}")
def decompose(psi, N, M, D_max, tol):        
    b = 1
    U = np.empty(M-1, dtype = object)
    psi_l = psi_0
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
    
# pos = np.allclose(Psi, -psi_0)
# neg = np.allclose(Psi, psi_0)
# print(f"The result for positive is {pos} and the result for negative is {neg}")

def energy(psi, H):
    return psi @ H @ psi / (psi @ psi)

if __name__ == "__main__":
    N, M = 12, 6
    H = build_hamiltonian(N)
    # H.shape
    # np.allclose(H,H.T)
    # E_exact = min(np.linalg.eigvalsh(H))
    E_n, Vecs = np.linalg.eigh(H)
    E0, psi_0 = E_n[0], Vecs[:,0]
    
    D_values = [1,2,4,8,16,32,64]
    errors = []
    for D_max in D_values:
        U,A,V,dim_l,dim_r = decompose(psi_0,N,M,D_max,tol=1e-14)
        Psi = rebuild(U,A,V,dim_l,dim_r)
        errors.append(energy(Psi,H) - E0)
        # E_D = Psi.conj() @ H @ Psi / (Psi.conj() @ Psi)
        # print(f"The groundstate energy of the state is {E_exact}, and the approximation with D max {D_max} is {E_D}")
    plt.semilogy(D_values, errors, "o-")












































    