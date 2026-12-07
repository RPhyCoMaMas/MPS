# -*- coding: utf-8 -*-
"""
Created on Sat Sep 26 14:49:18 2026

@author: lalat
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

fig, ax = plt.subplots(figsize=(8,4.5))
ax.set_aspect('equal')
ax.axis('off')

R = 0.35

def draw_tensor(name, pos):
    ax.add_patch(Circle(pos,R, facecolor='#D1244C', edgecolor = 'black', lw = 1.5, zorder=3))
    ax.text(*pos,name,ha='center', va='center', fontsize=16, style ='italic', zorder=4)

def draw_bond(p1,p2, label, color = 'black'):
    ax.plot([p1[0],p2[0]], [p1[1],p2[1]], color ='blue', lw=2, zorder=1)
    mid = (np.array(p1) + np.array(p2)) / 2
    ax.text(mid[0],mid[1]+0.12,label,ha='center',va= 'baseline', fontsize=13,color = color)


def draw_open_leg(pos, direction, label, length=0.9):
    direction = np.array(direction) / np.linalg.norm(direction)
    end = np.array(pos) + length * direction
    ax.plot([pos[0], end[0]], [pos[1], end[1]], color='black', lw=2, zorder=1)
    ax.text(*(end + 0.18 * direction), label, ha='center', va='center', fontsize=13)
 


A,B,C = (0,2),(-1.1,-0.3),(1.1,-0.3)

draw_bond(A,B, '1', color = '#000000')
draw_bond(A,C, '2', color = '#000000')
draw_bond(B,C, '3', color = '#000000')
draw_open_leg(A, (0,1), '-2')
draw_open_leg(B, (-1,-1), '-1')
draw_open_leg(C, (1,-1), '-3')

for name, pos in zip('ABC', (A,B,C)):
    draw_tensor(name,pos)
    
ax.add_patch(FancyArrowPatch((2.4, 0.4), (3.4, 0.4), arrowstyle='-|>',
                             mutation_scale=55, facecolor='darkred',
                             edgecolor='black', lw=5))

D = (4.6,0.4)
draw_open_leg(D,(0,1),'y')
draw_open_leg(D,(-1,-1),'y')
draw_open_leg(D,(1,-1),'y')
draw_tensor('D',D)

ax.set_title(r'$D_{xyz} = \sum_{abc} A_{ayb}\, B_{xac}\,C_{cbz}$', fontsize=15)
ax.set_xlim(-2.4,8.0)
ax.set_ylim(-1.6,2.6)

plt.savefig('ABC_to_D_Network', bbox_inches='tight')
plt.savefig('ABC_to_D_Network', dpi=200, bbox_inches='tight')
plt.show()