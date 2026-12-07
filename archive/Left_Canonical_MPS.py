# -*- coding: utf-8 -*-
"""
Created on Tue Nov 17 01:58:01 2026

@author: lalat
"""
import numpy as np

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

# Seed the the random variable used
rng = np.random.default_rng(42)

# Lenght and dimensions of the MPS
N = 50
d = 2
D = 10

# Create the MPS connections as a tensor
mps = [rng.standard_normal((1,d,D))]
for k in range(N-2):
    mps.append(rng.standard_normal((D,d,D)))
mps.append(rng.standard_normal((D,d,1)))

A = [T.copy() for T in mps]

for k in range(len(A)-1):
    x, y, z = A[k].shape
    Mk = A[k].reshape(x*y, z)
    Uk, s, Vh = np.linalg.svd(Mk, full_matrices=False)
    
    A[k] = Uk.reshape(x,y,-1)
    R = np.diag(s) @ Vh
    
    x2, y2, z2 = A[k+1].shape
    A[k+1] = (R @ A[k+1].reshape(x2,y2*z2)).reshape(-1,y2,z2)    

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
for k in range(len(A) - 1):
    x, y, z = A[k].shape
    Mk = A[k].reshape(x * y, z)
    Check.append(np.allclose(Mk.T @ Mk, np.eye(z)))
print(f"The check is: {all(Check)}")

C = np.sum(np.abs(A[-1])**2)
print(f"Check using the left side tensor: {np.isclose(C, zipper(mps,{}))}")