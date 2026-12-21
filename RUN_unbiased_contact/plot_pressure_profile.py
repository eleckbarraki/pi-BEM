"""Unbiased contact: the pressure against the distance from the centre of
the contact area, for three indentations, with Hertz's profile.

Reads result_contact_detection.txt (the indentation of every case),
result_contact_detection_<k>.csv (the centre and the pressure of the cells
near the contact; the pressure of a cell is the mean of the pressures of its
vertices) and meshResult.inp (the mesh, only for the size of every cell: the
mesh is the same for all the indentations). The centre of the contact area
is the centre of the pressures of the top face of the block; the profile is
made of the cells of the top face crossed by the line through the centre
along the x axis, each drawn at the x of its centre, and Hertz's pressure is
drawn along the same line. Writes the figure pressure_profile.png.
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

E_star = 1 / (1 - 0.3**2)  # Young modulus 1, Poisson ratio 0.3
R = 1.0                    # radius of the sphere
cases = [0, 4, 9]          # indentations 0.0025, 0.0125, 0.025

# The indentation of every case (column 2 of result_contact_detection.txt).
indentation = {}
with open("result_contact_detection.txt") as f:
    for line in f:
        if line.startswith("#") or not line.strip():
            continue
        values = line.split()
        indentation[int(values[0])] = float(values[2])

# The mesh (UCD format): the number of nodes and of cells, the nodes
# "id x y z", the cells "id material quad v1 v2 v3 v4".
with open("meshResult.inp") as f:
    n_nodes, n_cells = map(int, f.readline().split()[:2])
    nodes = {}
    for _ in range(n_nodes):
        values = f.readline().split()
        nodes[int(values[0])] = [float(v) for v in values[1:4]]
    quads = []
    for _ in range(n_cells):
        values = f.readline().split()
        if values[1] == "2":  # the block
            quads.append([nodes[int(v)] for v in values[3:7]])
quads = np.array(quads)  # cell, corner, xyz
# The top face of the block: the flat cells at its largest z.
top_z = quads[:, :, 2].max()
top = (np.ptp(quads[:, :, 2], axis=1) < 1e-9) & \
    (np.abs(quads[:, 0, 2] - top_z) < 1e-9)
size_of = {}
for corners in quads[top]:
    centre = corners.mean(axis=0)
    size_of[(round(centre[0], 8), round(centre[1], 8))] = (
        np.ptp(corners[:, 0]), np.ptp(corners[:, 1]))

fig, axes = plt.subplots(1, len(cases), figsize=(14, 4.2))
for ax, k in zip(axes, cases):
    # Columns: x,y,z,deformable,dphi_dn,dphi_dn_moved_back,
    # estimated_distance,exact_distance,pressure,displacement
    data = np.loadtxt(f"result_contact_detection_{k:02d}.csv",
                      delimiter=",", skiprows=1)
    # The cells of the top face of the block.
    data = data[(data[:, 3] == 1) & (np.abs(data[:, 2] - top_z) < 1e-9)]
    x_cell, y_cell, p = data[:, 0], data[:, 1], data[:, 8]
    # The size of every cell, from the mesh, by its centre.
    sizes = np.array([size_of[(round(x, 8), round(y, 8))]
                      for x, y in zip(x_cell, y_cell)])
    area = sizes[:, 0] * sizes[:, 1]
    # The centre of the contact area: the centre of the pressures.
    xc = np.sum(p * area * x_cell) / np.sum(p * area)
    yc = np.sum(p * area * y_cell) / np.sum(p * area)
    # The cut along the x axis: the cells crossed by the line y = yc.
    y_min = y_cell - sizes[:, 1] / 2
    y_max = y_cell + sizes[:, 1] / 2
    crossed = (y_min < yc) & (yc <= y_max)
    order = np.argsort(x_cell[crossed])
    s_row = (x_cell[crossed] - xc)[order]
    p_row = p[crossed][order]
    y_row = yc

    delta = indentation[k]
    a = np.sqrt(R * delta)
    p0 = 2 * E_star * a / (np.pi * R)
    # Hertz along the same line, at the distance from the centre.
    s_hertz = np.linspace(-1.5 * a, 1.5 * a, 801)
    rr = (s_hertz**2 + (y_row - yc) ** 2) / a**2
    p_hertz = p0 * np.sqrt(np.clip(1 - rr, 0, None))

    ax.plot(s_hertz, p_hertz, "-", color="#191919", lw=2, label="Hertz")
    ax.plot(s_row, p_row, "o-", ms=5, lw=1, color="#00b894",
            label="cells of the block")
    ax.set_xlim(-1.5 * a, 1.5 * a)
    ax.set_xlabel("x - x_c")
    ax.set_title(f"indentation {delta:g}")
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("pressure")
axes[0].legend()
fig.suptitle("Unbiased contact: pressure along the x axis through the centre "
             "of the contact area")
fig.tight_layout()
fig.savefig("pressure_profile.png", dpi=150)
print("Figure written to pressure_profile.png")
