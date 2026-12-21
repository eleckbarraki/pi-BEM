"""Unbiased contact: the pressure against the distance from the centre of
the contact area, for three indentations, with Hertz's profile.

Reads result_contact_detection.txt (the indentation of every case) and
result_contact_detection_<k>.vtu (the mesh, with the pressure of every cell:
the mean of the pressures of its vertices). The centre of the contact area is
the centre of the pressures of the top face of the block; the profile is
made of the cells of the top face crossed by the line through the centre
along the x axis, each drawn at the x of its centre, and Hertz's pressure is
drawn along the same line. Writes the figure pressure_profile.png.
"""
import meshio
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

fig, axes = plt.subplots(1, len(cases), figsize=(14, 4.2))
for ax, k in zip(axes, cases):
    mesh = meshio.read(f"result_contact_detection_{k:02d}.vtu")
    # Every cell has its own four points, which carry the cell values.
    quads = mesh.cells_dict["quad"]
    corners = mesh.points[quads]                      # cell, corner, xyz
    pressure = mesh.point_data["pressure"][quads[:, 0]]
    material = mesh.point_data["material_id"][quads[:, 0]]
    # The cells of the top face of the block (material 2): flat, at the
    # largest z of the block.
    z = corners[:, :, 2]
    block = material == 2
    top = block & (np.ptp(z, axis=1) < 1e-9) & \
        (np.abs(z[:, 0] - z[block].max()) < 1e-9)
    corners, p = corners[top], pressure[top]
    x_cell = corners[:, :, 0].mean(axis=1)
    y_cell = corners[:, :, 1].mean(axis=1)
    area = np.ptp(corners[:, :, 0], axis=1) * np.ptp(corners[:, :, 1], axis=1)
    # The centre of the contact area: the centre of the pressures.
    xc = np.sum(p * area * x_cell) / np.sum(p * area)
    yc = np.sum(p * area * y_cell) / np.sum(p * area)
    # The cut along the x axis: the cells crossed by the line y = yc.
    y_min = corners[:, :, 1].min(axis=1)
    y_max = corners[:, :, 1].max(axis=1)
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
