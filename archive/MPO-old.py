# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 22:05:38 2026

@author: lalat
"""

import numpy as np
from mps import MPS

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

def left_MPO_env(mpo, bra, ket, cut):
    C = np.ones((1, 1, 1))
    for k in range(cut):
        B, K = bra[k], ket[k]
        O = mpo[k]
        C_new = np.zeros((B.shape[2], O.shape[3], K.shape[2]), dtype=complex)
        for w_l in range(O.shape[0]):
            for w_r in range(O.shape[3]):
                for s in range(O.shape[1]):
                    for sp in range(O.shape[2]):
                        if O[w_l,s,sp,w_r] != 0:
                            C_new[:,w_r,:] +=  O[w_l,s,sp,w_r] * (B[:,s,:].conj().T @ C[:,w_l,:] @ K[:,sp,:]) 
        C = C_new
    return C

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


for _ in range(12):
    print(np.allclose(A[_] == B[_]))



# Check on MPO_MPS multiplication with retro
# new = MPO_MPS(mpo, A)
# print([T.shape for T in new])                        # bonds multiplied: 5·D
# print(np.allclose(retro(new), mpo_to_mtx(mpo) @ retro(A)))

# Check on the mpo with build_hamiltonian
# mpo = heisenberg_mpo(7,1,1,0)
# mtx = mpo_to_mtx(mpo)
# A = np.allclose(mtx, build_hamiltonian(7))
# print(A)

# Check the left MPO env contraction
# N = 12
# H = build_hamiltonian(N)
# E, V = np.linalg.eigh(H)
# psi0 = V[:,0]
# gs = MPS.from_vector(psi0, N, 6, 64, 1e-14)

# mpo = heisenberg_mpo(N, 1.0, 1.0, 0.0)
# c = np.isclose(left_MPO_env(mpo,gs.tensor,gs.tensor,len(mpo)),E[0])
# if c == True:
#     print("Yes")
# else:
#     print("Error")

U = (B[:,s,:].conj().T @ C[0,:,:] @ K[:,sp,:])
V = (B[:,s,:].conj().T @ C[:,0,:] @ K[:,sp,:])
W = (B[:,s,:].conj().T @ C[:,:,0] @ K[:,sp,:])

print(U.shape, V.shape, W.shape)

# Using EINSUM for the right env
psi = MPS.random(12,2,4)
A = psi.copy()
A = A.tensor
C = np.ones((1, 1, 1))
for i in range(len(mpo)):
    BB = A[i]
    K = A[i]
    O = mpo[i]          # just site i's tensor
    C = np.einsum('asb,awc,wstv,ctd->bvd', BB.conj(), C, O, K, optimize=True)
value1 = C[0, 0, 0]

B = psi.copy()
B = B.tensor

for _ in range(12):
    print(np.allclose(A[_],B[_]))

C = np.ones((1, 1, 1))
for i in reversed(range(len(mpo))):
    BB = B[i]
    K = B[i]
    O = mpo[i]          # just site i's tensor
    C = np.einsum('asb,bvd,wstv,ctd->awc', BB.conj(), C, O, K, optimize=True)
value2 = C[0, 0, 0]

print(np.isclose(value1,value2))



N = 12
k = 2
H = build_hamiltonian(N)
E, V = np.linalg.eigh(H)
gs = MPS.from_vector(V[:,0],12,6,64,1e-14)

gs.canonicalize(k)
mpo = heisenberg_mpo(N, 1.0, 1.0, 0.0)
L = MPO_env_left(mpo, gs.tensor, gs.tensor, k)
R = MPO_env_right(mpo, gs.tensor, gs.tensor, k)

H_eff = np.einsum('awc,wstv,bvd->asbctd', L,mpo[k],R) 

n = gs.tensor[k].size
Hm = H_eff.reshape(n,n)
v = gs.tensor[k].reshape(-1)

print(v @ Hm @ v)
print(np.allclose(Hm @ v, E[0] *v))
print(np.linalg.eigvalsh(Hm)[0],E[0])



psi = MPS.random(12,2,16)
mpo = heisenberg_mpo(N, 1.0, 1.0, 0.0)
k = 0

psi, energies = DMRG(heisenberg_mpo(12, 1.0, 1.0, 0.0), 2, 16, 4, seed=1)
print(energies)        # should settle at -5.1420905740

for N in [12, 20, 30, 50]:
    psi, energies = DMRG(heisenberg_mpo(N, 1.0, 1.0, 0.0), 2, 16, 4, seed=1)
    print(N, energies[-1], energies[-1] / N)
         
n_sweeps = 10
for sweep in range(n_sweeps):  
    for k in range(len(psi.tensor)): 
        if k == 0:
            psi.canonicalize(0)
        else:
            psi.move_right(10**6, 0)       
        L = MPO_env_left(mpo, psi.tensor, psi.tensor, k)
        R = MPO_env_right(mpo, psi.tensor, psi.tensor, k)
        
        H_eff = np.einsum('awc,wstv,bvd->asbctd', L,mpo[k],R) 
        
        n = psi.tensor[k].size
        Hm = H_eff.reshape(n,n)
        v = psi.tensor[k].reshape(-1)
        vals, vecs = np.linalg.eigh(Hm)
        E0 = vals[0]
        a,b,c = psi.tensor[k].shape
        v0 = vecs[:,0].reshape(a,b,c)
        psi.tensor[k] = v0
        # print(k, E0)
    
    for k in range(len(psi.tensor)-1,0,-1): 
        if k < len(psi.tensor)-1:
            psi.move_left(10**6, 0)       
        L = MPO_env_left(mpo, psi.tensor, psi.tensor, k)
        R = MPO_env_right(mpo, psi.tensor, psi.tensor, k)
        
        H_eff = np.einsum('awc,wstv,bvd->asbctd', L,mpo[k],R) 
        
        n = psi.tensor[k].size
        Hm = H_eff.reshape(n,n)
        v = psi.tensor[k].reshape(-1)
        vals, vecs = np.linalg.eigh(Hm)
        E0 = vals[0]
        a,b,c = psi.tensor[k].shape
        v0 = vecs[:,0].reshape(a,b,c)
        psi.tensor[k] = v0
        # print(k, E0)
    print(sweep,E0)
    


    

