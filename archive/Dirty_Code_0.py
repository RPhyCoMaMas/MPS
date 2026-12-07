# -*- coding: utf-8 -*-
"""
Created on Mon Nov 16 13:22:59 2026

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
    
    D_values = [64]
    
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

# Check the result and approximation (low D_max ~ 4)    
T = mps
Es = []
for Tk in T:
    Es.append(np.kron(Tk[:,0,:].conj(),Tk[:,0,:])+np.kron(Tk[:,1,:].conj(),Tk[:,1,:]))

result = [1]
for E in Es:
    result = result @ E
    
# Check Correlations between 3 and the rest of the sites    
corr = []
for j in [0,1,2]:
    corr.append(expectation(mps, {3: Sz, j: Sz}))
corr.append(expectation(mps, {3: Sz @ Sz}))
for j in [4,5,6,7,8,9,10,11]:
    corr.append(expectation(mps, {3: Sz, j: Sz}))

corr = corr/result
# Plot: Correlations vs Distances log-log (use larger D_max ~ 64)
r = np.arange(1, 9)                  
plt.loglog(r, np.abs(corr[4:]), "o-", label="right side")
plt.loglog(r, 0.2 / r, "--", label="~ 1/r")   # reference line
plt.xlabel("distance r")
plt.ylabel("|⟨S^z_3 S^z_(3+r)⟩|")
plt.legend()
plt.show()

L = 100

# New expectations function with d, for AKTL states. More dim. 
def AKTL_exp(mps, ops):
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

# Declare the AKTL States
A0 = np.array([[-1/np.sqrt(3),0],[0,1/np.sqrt(3)]])
Ap = np.array([[0,np.sqrt(2/3)],[0,0]])
Am = np.array([[0,0],[-np.sqrt(2/3),0]])
T = np.stack([Ap,A0,Am], axis = 1)

# Declare lower dimensional values for the boundry
v_L = v_R = (1,0)

# Create the copies/ Contract boundries and copy the states
first = T[0:1,:,:]
last  = T[:,:,0:1]
mps   = [first]+[T]*(L-2)+[last]

print(f"Result: {AKTL_exp(mps, {})}" )
print(f"Difference: {AKTL_exp(mps, {})-0.5}")
print(f"Correlation: {0.5*(-1/3)**L}")


# Calculate the norm of the AKTL
Es = []
for Tk in mps:
    d = Tk.shape[1]
    E = 0
    for s in range(d):
        E = E + np.kron(Tk[:, s, :].conj(), Tk[:, s, :])
    Es.append(E)
    
norm = [1]
for E in Es:
    norm = norm @ E
    

# Check the correlation
# Declare a spin vector
Sz1 = np.diag([1.0,0.0,-1.0])

# See correlations 50-59
Res = [AKTL_exp(mps, {50: Sz1 @ Sz1})]
for r in range(1,25):
    Res.append(AKTL_exp(mps, {50: Sz1, 50+r: Sz1}))
results = Res/norm

p = []
for a in range(24):
    p.append(results[a+1]/results[a])

# Plot the AKTL, zipper vs function (4/3)*(1/3)**r
r = np.arange(1, 2)
plt.semilogy(r, np.abs(results[1:]), "o", label="AKLT, zipper")
plt.semilogy(r, (4/3) * (1/3)**r, "--", label="(4/3)·3^(−r)")
plt.xlabel("distance r")
plt.ylabel("|⟨S^z_50 S^z_(50+r)⟩|")
plt.legend()
plt.show()
































