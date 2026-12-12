# -*- coding: utf-8 -*-
"""
Created on Sat Dec 12 00:57:43 2026

@author: lalat
"""

# Einsum version of zipper using loops
def zipper2(bra, ket, ops=None):
    if ops is None:
        ops = {}
    C = np.array([[1.0]]) 
    for k in range(len(bra)):        
        O = ops.get(k, np.eye(bra[k].shape[1]))
        C = np.einsum('asb,ac,st,ctd->bd', bra[k].conj(), C, O, ket[k], optimize=True)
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

