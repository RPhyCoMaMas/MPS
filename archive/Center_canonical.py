# -*- coding: utf-8 -*-
"""
Created on Sat Nov 21 02:58:27 2026

@author: lalat
"""

import numpy as np


rng = np.random.default_rng(121)

D = 12
d = 3
N = 50
center = 10

mps = [rng.standard_normal((1,d,D))]
for n in range(1,N-1):
    mps.append(rng.standard_normal((D,d,D)))
mps.append(rng.standard_normal((D,d,1)))

def zipper(mps, ops):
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

def canonicalize(mps, center):
    A = [T.copy() for T in mps]
    N = len(A)
    for k in range(center):
        x, y, z = A[k].shape
        Mk = A[k].reshape(x*y, z)
        Uk, s, Vk = np.linalg.svd(Mk, full_matrices=False)
        
        A[k] = Uk.reshape(x,y,-1)
        R = np.diag(s) @ Vk
        
        x2, y2, z2 = A[k+1].shape
        A[k+1] = (R @ A[k+1].reshape(x2,y2*z2)).reshape(-1,y2,z2)
    for j in reversed(range(center+1,N)):
        x, y, z = A[j].shape
        Mj = A[j].reshape(x, y*z)
        Uj, s, Vj = np.linalg.svd(Mj, full_matrices=False)
        
        A[j] = Vj.reshape(-1,y,z)
        L =  Uj @ np.diag(s)
        
        x2, y2, z2 = A[j-1].shape
        A[j-1] = (A[j-1].reshape(x2*y2,z2) @ L).reshape(x2,y2,-1)
    return A

for center in [0,1,25,48,49]:
    A = canonicalize(mps, center)
    print("Has the state changed with the transformation from MPS to A?")
    test = np.isclose(zipper(A, {}), zipper(mps, {}))
    dif = 1 - zipper(A, {})/zipper(mps, {})


    if test == True:
        print("No, the state has not changed.")
        print(f"...the floating point difference is {dif}")
    else: 
        print("Yes, the change has changed... ")
        print(f"...the rel. difference is of {dif}")
        
    Check = []
    for k in range(center):
        x, y, z = A[k].shape
        Mk = A[k].reshape(x * y, z)
        Check.append(np.allclose(Mk.T @ Mk, np.eye(z)))
    for j in reversed(range(center+1,N)):
        x, y, z = A[j].shape
        Mj = A[j].reshape(x , y*z)
        Check.append(np.allclose(Mj @ Mj.T, np.eye(x))) 
        
    print(f"The check is: {all(Check)}")
    
    C = np.sum(np.abs(A[center])**2)
    print(f"Check using the center tensor: {np.isclose(C, zipper(mps,{}))}")
    
def move_right(A, center, D_max, tol):
    B = list(A) 
    
    if center >= len(A) - 1:
        raise ValueError("Cannot move right from the last site.")
    
    x,y,z = B[center].shape
    Mk = B[center].reshape(x*y, z)
    Uk, s, Vk = np.linalg.svd(Mk, full_matrices=False)
    D = 0
    for u in range(len(s)):
        if s[u] > tol and D < D_max:
            D += 1
        else:
            Uk = Uk[:, :D]
            Vk = Vk[:D, :]
            s = s[:D]
            break
    
    B[center] = Uk.reshape(x,y,-1)
    R = np.diag(s) @ Vk
    
    x2, y2, z2 = B[center+1].shape
    B[center+1] = (R @ B[center+1].reshape(x2,y2*z2)).reshape(-1,y2,z2)
    return B, center+1

def move_left(A, center,D_max,tol):
    B = list(A) 
    
    if center <= 0:
        raise ValueError("Cannot move left from the last site.")
    
    x,y,z = B[center].shape
    Mj = B[center].reshape(x,y*z)
    Uj, s, Vj = np.linalg.svd(Mj, full_matrices=False)
    D = 0
    for u in range(len(s)):
        if s[u] > tol and D < D_max:
            D += 1
        else:
            Uj = Uj[:, :D]
            Vj = Vj[:D, :]
            s = s[:D]
            break
    
    B[center] = Vj.reshape(-1,y,z)
    L = Uj @ np.diag(s)  
    
    x2, y2, z2 = B[center-1].shape
    B[center-1] = (B[center-1].reshape(x2*y2,z2) @ L).reshape(x2,y2,-1)
    return B, center-1

    



    