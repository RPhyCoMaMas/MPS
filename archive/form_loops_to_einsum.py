# -*- coding: utf-8 -*-
"""
Created on Sat Dec 12 00:57:43 2026

@author: lalat
"""
import numpy as np
from mps import MPS

# Einsum version of zipper using loops
def zipper2(bra, ket, ops=None):
    if ops is None:
        ops = {}
    C = np.array([[1.0]]) 
    for k in range(len(bra)):        
        O = ops.get(k, np.eye(bra[k].shape[1]))
        C = np.einsum('asb,ac,st,ctd->bd', bra[k].conj(), C, O, ket[k], optimize=True)
    return C[0,0]

def zipper(bra, ket, ops):
    d = bra[0].shape[1]
    C = np.array([[1.0]]) 
    for k,T in enumerate(zip(bra,ket)):
        O = ops.get(k,np.eye(d))
        C_new = 0
        for s in range(d):
            for sp in range(d):
                if O[s,sp] != 0:
                    C_new = C_new + O[s,sp] * (T[0][:,s,:].conj().T @ C @ T[1][:,sp,:])
        C = C_new
    return C[0,0]

def left_env(bra, ket, cut, ops= None):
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
    
def right_env(bra, ket, cut, ops= None):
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

def left_env2(bra, ket, cut, ops= None):
    if ops is None:
        ops = {}
    C = np.array([[1.0]]) 
    for k in range(cut):        
        O = ops.get(k, np.eye(bra[k].shape[1]))
        C = np.einsum('asb,ac,st,ctd->bd', bra[k].conj(), C, O, ket[k], optimize=True)
    return C


def right_env2(bra, ket, cut, ops= None):
    if ops is None:
        ops = {}
    C = np.array([[1.0]]) 
    for k in range(len(bra)-1,cut,-1):
        O = ops.get(k, np.eye(bra[k].shape[1]))
        C = np.einsum('asb,bd,st,ctd->ac', bra[k].conj(), C, O, ket[k], optimize=True)
    return C

def local_update(psi,phi,k):   
    L = left_env(phi.tensor, psi.tensor, k)
    R = right_env(phi.tensor, psi.tensor, k)
    stck = []
    for _ in range(psi.tensor[k].shape[1]):
        stck.append(L @ psi.tensor[k][:,_,:] @ R.T)
       
    phi.tensor[k] = np.stack(stck, axis=1)


def local_update2(psi,phi,k):   
    L = left_env2(phi.tensor, psi.tensor, k)
    R = right_env2(phi.tensor, psi.tensor, k)
    phi.tensor[k] = np.einsum('ad,dsb,be->ase',L,psi.tensor[k],R.T)


def compare_updates(psi, phi):
    for k in range(len(phi.tensor)):
        pa, pb = phi.copy(), phi.copy()
        local_update(psi, pa, k)
        local_update2(psi, pb, k)
        print(k, np.allclose(pa.tensor[k], pb.tensor[k]))

if __name__ == "__main__":
    psi = MPS.random(10, 2, 10)
    phi = MPS.random(10, 2, 10)
    compare_updates(psi, phi)