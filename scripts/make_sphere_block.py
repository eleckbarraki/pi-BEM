#!/usr/bin/env python3
"""Grid of a rigid sphere above an elastic block, for the contact in which
the obstacle deforms (grids/sphere_block.inp).

The sphere (material 1, unit radius, centre at the origin, projected on
Color_1.iges) is copied unchanged from grids/sphere_box_flipped_gap002.inp.
The block (material 2) is a closed box of uniform square cells whose top
face lies `gap` below the south pole of the sphere. The two bodies share no
vertex. Like the sphere, the block cells are ordered so that the normal
(p1 - p0) x (p3 - p0) points into the body, out of the region between them;
KelvinCollocation orients its normals itself in any case.

Usage: make_sphere_block.py [half_width depth cell gap out.inp]
       defaults: 2 2 0.5 0.02 grids/sphere_block.inp
"""

import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
args = sys.argv[1:]
half_width = float(args[0]) if len(args) > 0 else 2.0
depth = float(args[1]) if len(args) > 1 else 2.0
cell = float(args[2]) if len(args) > 2 else 0.5
gap = float(args[3]) if len(args) > 3 else 0.02
out = Path(args[4]) if len(args) > 4 else root / "grids" / "sphere_block.inp"

top = -1.0 - gap
bottom = top - depth
nx = round(2 * half_width / cell)
nz = round(depth / cell)
assert abs(nx * cell - 2 * half_width) < 1e-12 and abs(nz * cell - depth) < 1e-12, \
    "the half width and the depth must be multiples of half the cell, and of the cell"

# The sphere of the existing grid.
lines = (root / "grids" / "sphere_box_flipped_gap002.inp").read_text().split("\n")
n_points, n_cells = map(int, lines[0].split()[:2])
source_points = {}
for line in lines[1:1 + n_points]:
    t = line.split()
    source_points[int(t[0])] = tuple(float(x) for x in t[1:4])
sphere_cells = [line.split() for line in lines[1 + n_points:1 + n_points + n_cells]
                if line.split()[1] == "1"]

points = []
index = {}


def vertex(p, key=None):
    key = key if key is not None else tuple(round(x, 12) for x in p)
    if key not in index:
        points.append(p)
        index[key] = len(points)
    return index[key]


cells = []
for t in sphere_cells:
    cells.append((1, [vertex(source_points[int(v)], ("sphere", int(v))) for v in t[3:7]]))


def sub(a, b):
    return [a[i] - b[i] for i in range(3)]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


centre = (0.0, 0.0, (top + bottom) / 2)


def face(origin, u, v, nu, nv):
    """Cells of the rectangle origin + s u + t v, s, t in [0, 1], ordered
    with the normal into the block."""
    for i in range(nu):
        for j in range(nv):
            q = [[origin[k] + (i + a) / nu * u[k] + (j + b) / nv * v[k] for k in range(3)]
                 for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
            n = cross(sub(q[1], q[0]), sub(q[3], q[0]))
            mid = [sum(p[k] for p in q) / 4 for k in range(3)]
            if sum(n[k] * (centre[k] - mid[k]) for k in range(3)) < 0:
                q = [q[0], q[3], q[2], q[1]]
            cells.append((2, [vertex(tuple(p)) for p in q]))


w = 2 * half_width
x0, y0 = -half_width, -half_width
face((x0, y0, top), (w, 0, 0), (0, w, 0), nx, nx)
face((x0, y0, bottom), (w, 0, 0), (0, w, 0), nx, nx)
face((x0, y0, bottom), (w, 0, 0), (0, 0, depth), nx, nz)
face((x0, -y0, bottom), (w, 0, 0), (0, 0, depth), nx, nz)
face((x0, y0, bottom), (0, w, 0), (0, 0, depth), nx, nz)
face((-x0, y0, bottom), (0, w, 0), (0, 0, depth), nx, nz)

with open(out, "w") as f:
    f.write(f"{len(points)} {len(cells)} 0 0 0\n")
    for i, p in enumerate(points, 1):
        f.write(f"{i}\t{p[0]:.12g} {p[1]:.12g} {p[2]:.12g}\n")
    for i, (material, vs) in enumerate(cells, 1):
        f.write(f"{i} {material} quad " + " ".join(map(str, vs)) + "\n")

n_block = sum(1 for m, _ in cells if m == 2)
print(f"{out}: {len(points)} vertices; {len(cells) - n_block} sphere cells, "
      f"{n_block} block cells; block [{-half_width}, {half_width}]^2 x "
      f"[{bottom:g}, {top:g}], cells {cell}, gap {gap}")
