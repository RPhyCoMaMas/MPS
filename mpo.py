# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 01:35:43 2026

@author: lalat
"""

import numpy as np
from mps import MPS
from operators import Id, Sz, Sp, Sm


def heisenberg_mpo(N, J, Jz, h):
    # H = J/2 *(Sp_i*Sm_i+1) + J/2 *(Sm_i*Sp_i+1) - h Sz
    arr = np.array([-h*Sz, (J/2)*Sm, (J/2)*Sp, Jz*Sz, Id])   # (b, σ, σ′)
    W = [np.transpose(arr, (1, 2, 0)).reshape(1,2,2,5)]    # tranpose instead of T
    W_i =  np.zeros((5, 2, 2, 5))
    W_i[0,:,:,0] = Id
    W_i[1,:,:,0] = Sp
    W_i[2,:,:,0] = Sm
    W_i[3,:,:,0] = Sz
    W_i[4,:,:,0] = -h*Sz
    W_i[4,:,:,1] = (J/2)*Sm
    W_i[4,:,:,2] = (J/2)*Sp
    W_i[4,:,:,3] = Jz*Sz
    W_i[4,:,:,4] = Id
    for _ in range(N-2):
        W.append(W_i)
    W.append(np.array([Id, Sp, Sm ,Sz, -h*Sz]).reshape(5,2,2,1))
    return W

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
    
def MPO_MPS(mpo,A):
    L = list()
    for i in range(len(mpo)):
        d = A[i].shape[1]
        slices = []
        for s in range(d):
            M = 0
            for sp in range(d):
                M = M + np.kron(mpo[i][:,s,sp,:], A[i][:,sp,:])
            slices.append(M)
        B = np.stack(slices,axis=1)
        L.append(B)
    return L

def MPO_env_left(mpo,bra,ket,cut):
    C = np.ones((1, 1, 1))
    for i in range(cut):
        C = np.einsum('asb,awc,wstv,ctd->bvd', bra[i].conj(), C, mpo[i], ket[i], optimize=True)
    return C
 
def MPO_env_right(mpo,bra,ket,cut):
    C = np.ones((1, 1, 1))
    for i in range(len(mpo)-1,cut,-1):
        C = np.einsum('asb,bvd,wstv,ctd->awc', bra[i].conj(), C, mpo[i], ket[i], optimize=True)
    return C
