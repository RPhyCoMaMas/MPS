# -*- coding: utf-8 -*-
"""
Created on Thu Oct 15 16:21:28 2026

@author: lalat
"""
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(seed=1)
up, down = np.array([1.0,0.0]),np.array([0.0,1.0])

def schmidt(psi,dA,dB):
    M = psi.reshape(dA,dB)
    U,s,Vh = np.linalg.svd(M, full_matrices=False)
    return M,U,s,Vh

def entropy(s):
    p = s**2
    p = p[p>1e-14]
    return abs(-np.sum(p * np.log(p)))
    
def truncate(U,s,Vh,D):
    return U[:,:D] @ np.diag(s[:D]) @ Vh[:D,:]

states = {
        's_1': (np.kron((np.kron(up,down)+np.kron(down,up))/np.sqrt(2),(np.kron(up,down)-np.kron(down,up))/np.sqrt(2))+np.kron((np.kron(up,down)-np.kron(down,up))/np.sqrt(2),(np.kron(up,down)+np.kron(down,up))/np.sqrt(2)))/np.sqrt(2),
        's_2': np.kron((np.kron(up,down)-np.kron(down,up))/np.sqrt(2),(np.kron(up,down)+np.kron(down,up))/np.sqrt(2)),
        's_3': np.kron(np.kron(down,up),np.kron(up,down)),
        's_4': np.kron(np.kron(up,down),np.kron(down,up))}

for name, psi in states.items():
    M, U,s, Vh = schmidt(psi,4,4)
    print(f'\n{name}')
    print('coefficient matrix psi[a,b]:\n',M)
    print("singular values:",s," entropy:", round(entropy(s), 4))

b = np.zeros(15)
x = np.linspace(1,15,15)
for a in range(15):    
    L, l = 10, 5
    dA, dB = 2**l, 2**(L-l)
    
    psi = rng.normal(size=2**L)+1j*rng.normal(size=2**L)
    psi /= np.linalg.norm(psi)
    
    M, U, s, Vh = schmidt(psi, dA,dB)    
    print("reconstruction error:", np.linalg.norm(M - U @ np.diag(s) @ Vh))
    
    b[a] = np.linalg.norm(M - U @ np.diag(s) @ Vh)

plt.plot(x,b)
    
    