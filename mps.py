# -*- coding: utf-8 -*-
"""
Created on Sat Nov 21 17:26:16 2026

@author: lalat
"""
import numpy as np
import math 
from functools import reduce

# Method to compute the expectation values of a MPS (now with bra and ket)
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
# Transforms the MPS tensors to the left and right of the center to be normalized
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
# Truncates the dimension of the MPS tensors
def truncate(U,s,Vh, D_max, tol):
    D = 0
    for u in range(len(s)):
        if s[u] > tol* s[0] and D < D_max:
            D += 1
        else:
            break
    D = max(D,1)
    return U[:, :D], s[:D], Vh[:D, :]
# Moves the normalization of canonicalize center to the right
def move_right(A, center, D_max, tol):
    B = list(A) 
    
    if center >= len(A) - 1:
        raise ValueError("Cannot move right from the last site.")
    
    x,y,z = B[center].shape
    Mk = B[center].reshape(x*y, z)
    Uk, s, Vk = np.linalg.svd(Mk, full_matrices=False)
    
    Uk,s, Vk =  truncate(Uk,s,Vk, D_max, tol)
        
    B[center] = Uk.reshape(x,y,-1)
    R = np.diag(s) @ Vk
    
    x2, y2, z2 = B[center+1].shape
    B[center+1] = (R @ B[center+1].reshape(x2,y2*z2)).reshape(-1,y2,z2)
    return B, center+1
# # Moves the normalization of canonicalize center to the left 
def move_left(A, center,D_max,tol):
    B = list(A) 
    
    if center <= 0:
        raise ValueError("Cannot move left from the first site.")
    
    x,y,z = B[center].shape
    Mj = B[center].reshape(x,y*z)
    Uj, s, Vj = np.linalg.svd(Mj, full_matrices=False)
   
    Uj,s,Vj =  truncate(Uj,s,Vj, D_max, tol)
    
    B[center] = Vj.reshape(-1,y,z)
    L = Uj @ np.diag(s)  
    
    x2, y2, z2 = B[center-1].shape
    B[center-1] = (B[center-1].reshape(x2*y2,z2) @ L).reshape(x2,y2,-1)
    return B, center-1
# Recreates a psi state vector from a MPS
def retro(mps):
    _,x,y = mps[0].shape
    L = mps[0].reshape(x,y)
    for k in range(1,len(mps)):
        l, d, r = mps[k].shape
        U = mps[k].reshape(l,d*r)
        L = (L @ U).reshape(-1,r)
    psi = L.reshape(-1)
    return psi
# Call a chain of up ("u") and down ("d") sites as an Array
def vector(s):
    up, down = [1.0,0.0], [0.0,1.0]
    s = str(s).lower()
    
    map = {"u": up, "d": down}
    M = [] 
    if not all(c in map for c in s):
        raise ValueError("Input must contain only 'u' and 'd'.")
    for c in s:
        M.append(map[c])
    
    return np.array(M)
# Takes a state vector psi, creates U, A, V Matrices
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
# Takes U, A, V Matrices, creates a MPS 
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

def local_update(psi,phi,k):   
    L = left_env(phi.tensor, psi.tensor, k)
    R = right_env(phi.tensor, psi.tensor, k)
    stck = []
    for _ in range(psi.tensor[k].shape[1]):
        stck.append(L @ psi.tensor[k][:,_,:] @ R.T)
       
    phi.tensor[k] = np.stack(stck, axis=1)

def sq_dist(phi, psi):
    return psi.norm()-2*phi.overlap(psi)+phi.norm()



class MPS:
    def __init__(self, tensor, center=None):
        self.tensor = tensor
        self.center = center
        
    def __add__(self, other):
        N = len(self.tensor)
        if len(self.tensor) != len(other.tensor):
            raise ValueError("MPS must have the same number of sites.")
        mps = [np.concatenate((self.tensor[0],other.tensor[0]), axis = 2)]
        for k in range(1,N-1):
            Dl_a, d, Dr_a = self.tensor[k].shape
            Dl_b, _, Dr_b = other.tensor[k].shape
            bl = np.zeros((Dl_a+Dl_b, d, Dr_a+Dr_b))
            bl[:Dl_a,:,:Dr_a] = self.tensor[k]
            bl[Dl_a:,:,Dr_a:] = other.tensor[k]
            mps.append(bl)
        mps.append(np.concatenate((self.tensor[N-1],other.tensor[N-1]), axis = 0))
        return MPS(mps)
    
    @classmethod
    def random(cls, N, d, D, seed = None):
        rng = np.random.default_rng(seed)
        tensor = [rng.standard_normal((1,d,D))]
        for _ in range(N-2):
            tensor.append(rng.standard_normal((D,d,D)))
        tensor.append(rng.standard_normal((D,d,1)))
        return cls(tensor)
    
    def canonicalize(self, center=None):
        if center is None:
            center = len(self.tensor) // 2
        self.tensor = canonicalize(self.tensor, center)
        self.center = center

    def norm(self):
        return self.expect()
    
    def move_right(self, D_max, tol):
        if self.center is None:
            raise ValueError("MPS is not canonical yet: call canonicalize() first.")
        self.tensor, self.center = move_right(self.tensor, self.center, D_max, tol)
    
    def expect(self, ops=None):
        if ops is None:
            ops = {}
        return zipper(self.tensor, self.tensor, ops)

    def move_left(self, D_max, tol):
        if self.center is None:
            raise ValueError("MPS is not canonical yet: call canonicalize() first.")
        self.tensor, self.center = move_left(self.tensor, self.center, D_max, tol)

    def vecize(self, max_entries = 2**22):
        size = math.prod([T.shape[1] for T in self.tensor])
        if size > max_entries:
            raise ValueError(f"Vector would have {size} entries.")
        return retro(self.tensor)
    
    def compress(self, D_max, tol):
        self.canonicalize(0)
        while self.center < len(self.tensor)-1:
            self.move_right(D_max, tol)
        
    def bond_dims(self):
        return [(T.shape[0],T.shape[1],T.shape[2]) for T in self.tensor]
    
    def copy(self):
        return MPS([T.copy() for T in self.tensor], self.center)

    def sv(self,bond):
        if not 0 <= bond < len(self.tensor) - 1:
            raise ValueError(f"Bond must be between 0 and {len(self.tensor) - 2}.")
        d = self.copy()
        d.canonicalize(bond)
        x, y, z = d.tensor[bond].shape
        s = np.linalg.svdvals(d.tensor[bond].reshape(x*y,z))
        return s**2
    
    def ent(self, bond):
        w = self.sv(bond)
        p = w/np.sum(w)
        p = p[p > 0]
        return -np.sum(p*np.log(p))
    
    @classmethod
    def product(cls, s):
        vect = vector(s)
        tensor = []
        for v in vect:
            tensor.append((v.reshape(1,2,1)))
        return cls(tensor)
    
    @classmethod    
    def aklt(cls, L):
        # normalized A matrices. Come from M*Sigma, then look that the sum over them is I 
        Ap = np.array([[0,np.sqrt(2/3)],[0,0]])
        Ao = np.array([[-1/np.sqrt(3),0],[0,1/np.sqrt(3)]])
        Am = np.array([[0,0],[-np.sqrt(2/3),0]])
        
        
        T = np.stack([Ap,Ao,Am], axis=1)
        AKLT = [T[0:1,:,:]]
        for _ in range(L-2):
            AKLT.append(T)
        AKLT.append(T[:,:,0:1])
        return cls(AKLT)

    @classmethod
    def from_vector(cls, psi, N, M, D_max, tol):
        U, A, V = decompose(psi, N, M, D_max, tol)
        return cls(to_mps(U, A, V), center = M-1)
        
    def overlap(self, other, ops = None):
        if ops is None:
            ops = {}
        return zipper(self.tensor, other.tensor, ops)
    
    def normalize(self):
        n = self.norm()
        i = self.center if self.center is not None else 0 
        self.tensor[i] = self.tensor[i] / np.sqrt(n)
        
    def compress_variational(self, D_max, n_sweeps):    
        other = self.copy()
        
        other.compress(D_max,1e-12)
        print(1-other.norm())
        other.canonicalize(0)
        print("start", sq_dist(other, self))
        a = sq_dist(other, self)
        
        for sweep in range(n_sweeps):
            for k in range((len(self.tensor))-1):
                local_update(self,other,k)
                other.move_right(10**6, 0)
            for k in range(N-1, 0, -1):
                local_update(self, other, k)
                other.move_left(10**6, 0)
            print(sweep, sq_dist(other, self))
        print("end", sq_dist(other, self))
        b = sq_dist(other, self)
        print(a-b)
        return other

N = 50
d = 2
D = 100
D_max = 8
tol = 1e-12


psi = MPS.random(N,d,D, 121)
psi.normalize()
print(psi.norm())

psi.compress_variational(12, 15)








