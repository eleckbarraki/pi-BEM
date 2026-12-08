#!/usr/bin/env python3
"""The deformed body of the Kelvin contact as VTU files, for ParaView.

Reads <name>_kelvin_mesh.csv and every <name>_kelvin_state_<k>.csv that the
Kelvin contact writes with Driver<3>/Contact/Write fields = true, and writes
<name>_kelvin_state_<k>.vtu: the cells of the body with
  cell data   displacement (the constant of the cell), the pressures of the
              five gap variants, cap and candidate flags;
              elastic_displacement, the displacement less the rigid
              approach of the cap: the deformation alone;
  point data  both, averaged over the cells that share the vertex, for Warp
              By Vector.
The positions are those of the reference state (the last position of the
Rigid motion); the displacement includes the rigid approach of the cap.

Usage: kelvin_fields_to_vtu.py [name]     (default: kelvin, in the current
                                           folder)
"""

import csv
import glob
import sys

name = sys.argv[1] if len(sys.argv) > 1 else "kelvin"

with open(f"{name}_kelvin_mesh.csv") as f:
    mesh = list(csv.DictReader(f))

points, index, cells = [], {}, []
for row in mesh:
    ids = []
    # deal.II lists the vertices of a quad lexicographically, (0,0) (1,0)
    # (0,1) (1,1); VTK goes round it. 0 2 3 1 goes round with the normal of
    # VTK along the outward normal of the csv.
    for v in (0, 2, 3, 1):
        p = tuple(float(row[f"{c}{v}"]) for c in "xyz")
        key = tuple(round(x, 10) for x in p)
        if key not in index:
            index[key] = len(points)
            points.append(p)
        ids.append(index[key])
    cells.append(ids)

states = sorted(glob.glob(f"{name}_kelvin_state_*.csv"))
if not states:
    sys.exit(f"No {name}_kelvin_state_*.csv: run with Write fields = true.")


def array(f, name, values, components=1):
    f.write(f'<DataArray type="Float64" Name="{name}" '
            f'NumberOfComponents="{components}" format="ascii">\n')
    f.write(" ".join(repr(float(x)) for x in values) + "\n</DataArray>\n")


for state in states:
    with open(state) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(cells), f"{state}: not one row per cell"
    fields = [k for k in rows[0] if k.startswith("p_")]
    u = [[float(r[c]) for c in ("ux", "uy", "uz")] for r in rows]
    cap = next(c for c, m in enumerate(mesh) if m["cap"] == "1")
    elastic = [[uc[d] - u[cap][d] for d in range(3)] for uc in u]

    def at_points(values):
        total = [[0.0, 0.0, 0.0] for _ in points]
        count = [0] * len(points)
        for c, ids in enumerate(cells):
            for i in ids:
                for d in range(3):
                    total[i][d] += values[c][d]
                count[i] += 1
        return [[x / max(n, 1) for x in t] for t, n in zip(total, count)]

    out = state[:-4] + ".vtu"
    with open(out, "w") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" '
                'version="0.1" byte_order="LittleEndian">\n<UnstructuredGrid>\n'
                f'<Piece NumberOfPoints="{len(points)}" '
                f'NumberOfCells="{len(cells)}">\n<Points>\n')
        array(f, "points", [x for p in points for x in p], 3)
        f.write("</Points>\n<Cells>\n")
        f.write('<DataArray type="Int64" Name="connectivity" format="ascii">\n'
                + " ".join(str(i) for ids in cells for i in ids) + "\n</DataArray>\n")
        f.write('<DataArray type="Int64" Name="offsets" format="ascii">\n'
                + " ".join(str(4 * (c + 1)) for c in range(len(cells)))
                + "\n</DataArray>\n")
        f.write('<DataArray type="UInt8" Name="types" format="ascii">\n'
                + " ".join("9" for _ in cells) + "\n</DataArray>\n</Cells>\n")
        f.write('<PointData Vectors="displacement">\n')
        array(f, "displacement", [x for pu in at_points(u) for x in pu], 3)
        array(f, "elastic_displacement",
              [x for pu in at_points(elastic) for x in pu], 3)
        f.write("</PointData>\n<CellData>\n")
        array(f, "displacement", [x for uc in u for x in uc], 3)
        array(f, "elastic_displacement", [x for uc in elastic for x in uc], 3)
        for k in fields:
            array(f, k, [r[k] for r in rows])
        array(f, "cap", [m["cap"] for m in mesh])
        array(f, "candidate", [int(m["candidate"]) >= 0 for m in mesh])
        f.write("</CellData>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n")
    print(f"{out}: {len(cells)} cells, largest |u| "
          f"{max(sum(x * x for x in uc) ** 0.5 for uc in u):.4g}, rigid approach "
          f"{sum(x * x for x in u[cap]) ** 0.5:.4g}, largest elastic |u| "
          f"{max(sum(x * x for x in uc) ** 0.5 for uc in elastic):.4g}")
