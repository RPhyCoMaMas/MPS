# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 01:41:06 2026

@author: lalat
"""

import numpy as np
from mps import MPS
from mpo import MPO_env_left, MPO_env_right
from operators import Id, Sz, Sp, Sm

def optimize_site(psi, mpo, k):
    if psi.center !=k:
        raise ValueError("The center must be at site k.")
    L = MPO_env_left(mpo, psi.tensor, psi.tensor, k)
    R = MPO_env_right(mpo, psi.tensor, psi.tensor, k)
    H_eff = np.einsum('awc,wstv,bvd->asbctd', L,mpo[k],R) 
    n = psi.tensor[k].size
    vals, vecs = np.linalg.eigh(H_eff.reshape(n,n))
    psi.tensor[k] = vecs[:,0].reshape(psi.tensor[k].shape)    
    return vals[0]

def DMRG(mpo, d, D, n_sweeps, seed=None):
    N = len(mpo)
    psi = MPS.random(N, d, D, seed)
    psi.canonicalize(0)
    Energies = []
    
    for sweep in range(n_sweeps):
        for k in range(N):
            if k > 0:
                psi.move_right(10**6,0)
            E = optimize_site(psi, mpo, k)
            
        for k in range(N-2,-1,-1):
            psi.move_left(10**6, 0)   
            E = optimize_site(psi, mpo, k)
        
        Energies.append(E)
        
    return psi, Energies      
