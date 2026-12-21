"""Master slave contact: the pressure along the x axis through the centre of
the contact area, for three indentations, with Hertz's profile.

Reads result_contact_pressure_<k>.csv (the pressure of every cell of the
contact grid at the indentation k, with the exact gap and with the screened
gap d_kappa). The centre of the contact area is the centre of the pressures
with the screened gap; the profile is the row of cells of the grid nearest
to the line through it along the x axis, and Hertz's pressure is drawn along
the same line. Writes the figure pressure_profile.png.
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

E_star = 1 / (1 - 0.3**2)  # Young modulus 1, Poisson ratio 0.3
R = 1.0                    # radius of the sphere
cases = [0, 4, 9]          # indentations 0.0025, 0.0125, 0.025

fig, axes = plt.subplots(1, len(cases), figsize=(14, 4.2))
for ax, k in zip(axes, cases):
    name = f"result_contact_pressure_{k:02d}.csv"
    with open(name) as f:
        delta = float(f.readline().split()[-1])  # "# indentation <delta>"
    data = np.loadtxt(name, delimiter=",", skiprows=2)
    u, v = data[:, 0], data[:, 1]
    p_exact, p_screened = data[:, 3], data[:, 4]

    a = np.sqrt(R * delta)
    p0 = 2 * E_star * a / (np.pi * R)
    # The centre of the contact area: the centre of the pressures with the
    # screened gap. The cut along the x axis: the row of cells nearest to it.
    uc = np.sum(p_screened * u) / np.sum(p_screened)
    vc = np.sum(p_screened * v) / np.sum(p_screened)
    rows = np.unique(np.round(v, 10))
    v_row = rows[np.argmin(np.abs(rows - vc))]
    on_row = np.abs(v - v_row) < 1e-9
    order = np.argsort(u[on_row])
    s_row = (u[on_row] - uc)[order]

    # Hertz along the same line, at the distance from the centre.
    s_hertz = np.linspace(-1.5 * a, 1.5 * a, 801)
    rr = (s_hertz**2 + (v_row - vc) ** 2) / a**2
    p_hertz = p0 * np.sqrt(np.clip(1 - rr, 0, None))
    ax.plot(s_hertz, p_hertz, "-", color="#191919", lw=2, label="Hertz")

    for p, color, marker, label in [
        (p_exact, "#f47230", "x", "exact gap"),
        (p_screened, "#257de0", "o", "screened gap"),
    ]:
        ax.plot(s_row, p[on_row][order], marker + "-", ms=5, lw=1,
                color=color, label=label)

    ax.set_xlim(-1.5 * a, 1.5 * a)
    ax.set_xlabel("x - x_c")
    ax.set_title(f"indentation {delta:g}")
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("pressure")
axes[0].legend()
fig.suptitle("Master slave contact: pressure along the x axis through the "
             "centre of the contact area")
fig.tight_layout()
fig.savefig("pressure_profile.png", dpi=150)
print("Figure written to pressure_profile.png")
