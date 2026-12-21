# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 01:33:31 2026

@author: lalat
"""

import numpy as np

Id = np.eye(2)
Sx = np.array([[0.0,1.0],[1.0,0.0]])
Sy = np.array([[0.0,-1.0j],[1.0j,0.0]])
Sz = 0.5*np.array([[1.0,0.0],[0.0,-1.0]])

Sp = np.array([[0.0,1.0],[0.0,0.0]])
Sm = Sp.T