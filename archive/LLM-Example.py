# -*- coding: utf-8 -*-
"""
Created on Sat Sep 26 15:01:57 2026

@author: lalat
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.set_aspect('equal')
ax.axis('off')

R = 0.35  # circle radius

def draw_tensor(name, pos):
    ax.add_patch(Circle(pos, R, facecolor='#9bb7e0', edgecolor='black', lw=1.5, zorder=3))
    ax.text(*pos, name, ha='center', va='center', fontsize=16, style='italic', zorder=4)

def draw_bond(p1, p2, label, color='black'):
    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, lw=2, zorder=1)
    mid = (np.array(p1) + np.array(p2)) / 2
    ax.text(mid[0], mid[1] + 0.12, label, ha='center', va='bottom', fontsize=13, color=color)

def draw_open_leg(pos, direction, label, length=0.9):
    direction = np.array(direction) / np.linalg.norm(direction)
    end = np.array(pos) + length * direction
    ax.plot([pos[0], end[0]], [pos[1], end[1]], color='black', lw=2, zorder=1)
    ax.text(*(end + 0.18 * direction), label, ha='center', va='center', fontsize=13)

def leg_number(pos, towards, n):
    """Small index-order number next to a leg, just outside the circle."""
    v = np.array(towards) - np.array(pos)
    v = v / np.linalg.norm(v)
    perp = np.array([-v[1], v[0]])
    p = np.array(pos) + (R + 0.2) * v + 0.13 * perp
    ax.text(*p, str(n), ha='center', va='center', fontsize=9, color='gray')

# ---- network: A[a,y,b] B[x,a,c] C[c,b,z] ----
A, B, C = (0, 1.3), (-1.1, -0.3), (1.1, -0.3)

draw_bond(A, B, 'a', color='tab:red')
draw_bond(A, C, 'b', color='tab:purple')
draw_bond(B, C, 'c', color='tab:green')
draw_open_leg(A, (0, 1), 'y')
draw_open_leg(B, (-1, -1), 'x')
draw_open_leg(C, (1, -1), 'z')
for name, pos in zip('ABC', (A, B, C)):
    draw_tensor(name, pos)

# index order of each tensor (1, 2, 3)
leg_number(A, B, 1); leg_number(A, (0, 5), 2); leg_number(A, C, 3)
leg_number(B, (-5, -5), 1); leg_number(B, A, 2); leg_number(B, C, 3)
leg_number(C, B, 1); leg_number(C, A, 2); leg_number(C, (5, -5), 3)

# ---- arrow and result D[x,y,z] ----
ax.add_patch(FancyArrowPatch((2.4, 0.4), (3.4, 0.4), arrowstyle='-|>',
                             mutation_scale=25, color='darkred', lw=2))
D = (4.6, 0.4)
draw_open_leg(D, (0, 1), 'y')
draw_open_leg(D, (-1, -1), 'x')
draw_open_leg(D, (1, -1), 'z')
draw_tensor('D', D)

ax.set_title(r'$D_{xyz} = \sum_{abc} A_{ayb}\, B_{xac}\, C_{cbz}$', fontsize=15)
ax.set_xlim(-2.4, 6.0)
ax.set_ylim(-1.6, 2.6)

plt.savefig('tensor_network.pdf', bbox_inches='tight')
plt.savefig('tensor_network.png', dpi=150, bbox_inches='tight')
plt.show()