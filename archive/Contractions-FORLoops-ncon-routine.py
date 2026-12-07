# -*- coding: utf-8 -*-
"""
Created on Sat Sep 26 13:59:47 2026

@author: lalat
"""

import numpy as np
from ncon import ncon
from timeit import default_timer as timer

d = 20

A = np.random.rand(d, d, d)
B = np.random.rand(d, d, d)
C = np.random.rand(d, d, d)

# Method 1: FOR loops
def method1(A, B, C, d):
    D1 = np.zeros((d, d, d))
    for x in range(d):
        for y in range(d):
            for z in range(d):
                for a in range(d):
                    for b in range(d):
                        for c in range(d):
                            D1[x, y, z] += A[a, y, b] * B[x, a, c] * C[c, b, z]
    return D1

# Method 2: permute, reshape, matrix multiply
def method2(A, B, C, d):
    AB = (B.transpose(0, 2, 1).reshape(d**2, d) @ A.reshape(d, d**2)).reshape(d, d, d, d)
    return (AB.transpose(0, 2, 1, 3).reshape(d**2, d**2) @ C.reshape(d**2, d)).reshape(d, d, d)

# Method 3: ncon
def method3(A, B, C, d):
    return ncon([A, B, C], [[1, -2, 2], [-1, 1, 3], [3, 2, -3]])

def time_method(f, repeats):
    runs = []
    for _ in range(repeats):
        t0 = timer()
        result = f(A, B, C, d)
        runs.append(timer() - t0)
    return result, min(runs)

D1, t1 = time_method(method1, repeats=1)     # slow, so only once
D2, t2 = time_method(method2, repeats=100)
D3, t3 = time_method(method3, repeats=100)

print(f"Method 1 (loops):   {t1:.4e} s")
print(f"Method 2 (reshape): {t2:.4e} s")
print(f"Method 3 (ncon):    {t3:.4e} s")

print("D1 == D2:", np.allclose(D1, D2))
print("D1 == D3:", np.allclose(D1, D3))



