# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 22:05:38 2026

@author: lalat
"""

import numpy as np




J = 1.0
h = 0.5
Jz = 2.0
 
D = 5
d = 2

def rand_MPO(N):
    rng = np.random.default_rng(123)
    tensor = [rng.standard_normal((1,d,d,D))]
    for _ in range(N-2):
        tensor.append(rng.standard_normal((D,d,d,D)))
    tensor.append(rng.standard_normal((D,d,d,1)))
    
    return tensor

def heisenberg_mpo(N, J, Jz, h):
    Id = np.eye(2)
    sx = np.array([[0.0,1.0],[1.0,0.0]])
    sy = np.array([[0.0,-1.0j],[1.0j,0.0]])
    sz = 0.5*np.array([[1.0,0.0],[0.0,-1.0]])
    
    sp = np.array([[0.0,1.0],[0.0,0.0]])
    sm = sp.T
    # H = J/2 *(Sp_i*Sm_i+1) + J/2 *(Sm_i*Sp_i+1) - h Sz
    arr = np.array([-h*sz, (J/2)*sm, (J/2)*sp, Jz*sz, Id])   # (b, σ, σ′)
    W = [np.transpose(arr, (1, 2, 0)).reshape(1,2,2,5)]    # tranpose instead of T
    W_i =  np.zeros((5, 2, 2, 5))
    W_i[0,:,:,0] = Id
    W_i[1,:,:,0] = sp
    W_i[2,:,:,0] = sm
    W_i[3,:,:,0] = sz
    W_i[4,:,:,0] = -h*sz
    W_i[4,:,:,1] = (J/2)*sm
    W_i[4,:,:,2] = (J/2)*sp
    W_i[4,:,:,3] = Jz*sz
    W_i[4,:,:,4] = Id
    for _ in range(N-2):
        W.append(W_i)
    W.append(np.array([Id, sp, sm ,sz, -h*sz]).reshape(5,2,2,1))
    return W


def retro(mps):
    _,x,y = mps[0].shape
    L = mps[0].reshape(x,y)
    for k in range(1,len(mps)):
        l, d, r = mps[k].shape
        U = mps[k].reshape(l,d*r)
        L = (L @ U).reshape(-1,r)
    psi = L.reshape(-1)
    return psi

def mpo_to_mtx(mpo):
    if len(mpo) >2:
        L = np.transpose(mpo[0].reshape(2,2,5),(2,0,1))
        for n in range(1,len(mpo)-1):
            M = N = np.zeros((2**(n+1),2**(n+1)))        
            for i in range(5):
                M += np.kron(L[i],mpo[n][i,:,:,0])
            N = np.concatenate((M,(np.kron(L[4],mpo[n][4,:,:,1]))),axis=1)
            for j in range(2,5):
                N = np.concatenate((N,(np.kron(L[4],mpo[n][4,:,:,j]))),axis=1)
            L = np.transpose(N).reshape(5,2**(n+1),2**(n+1))
            for _ in range(1,3):
                L[_] = np.transpose(L[_])    
        O = mpo[len(mpo)-1].reshape(5,2,2)
        
        P = np.zeros((2**(len(mpo)),2**(len(mpo))))
        for i in range(5): 
            P += np.kron(L[i],O[i])
        return P
    if len(mpo) <= 2:
        L = np.transpose(mpo[0].reshape(2,2,5), (2,0,1))
        O = mpo[1].reshape(5,2,2)
        P = np.zeros((2**2,2**2))
        for i in range(5): 
            P += np.kron(L[i],O[i])
        return P



# mpo = heisenberg_mpo(7,1,1,0)
# mtx = mpo_to_mtx(mpo)
# A = np.allclose(mtx, build_hamiltonian(7))
# print(A)