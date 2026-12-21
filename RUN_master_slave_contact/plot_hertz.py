"""Master slave contact against Hertz.

Reads result_contact.txt, written by the half-space contact study after the
obstacle distance study, and compares the force, the contact radius and the
peak pressure with Hertz's solution, for the gap of the sphere computed
exactly and through the screened equation (d_kappa). Writes the figure
hertz_comparison.png and prints the relative errors.
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = {"exact": [], "screened": []}
with open("result_contact.txt") as f:
    for line in f:
        if line.startswith("#") or not line.strip():
            continue
        c = line.split()
        rows[c[1]].append([float(v) for v in [c[0]] + c[2:]])
# Columns after the conversion: indentation force hertz_force contact_radius
# hertz_radius peak_pressure hertz_peak radius_from_force peak_from_force
# active_cells iterations.
data = {k: np.array(v) for k, v in rows.items()}

quantities = [("force", 1, 2), ("contact radius", 3, 4), ("peak pressure", 5, 6)]
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
reference = data["exact"]
for ax, (label, col, hertz_col) in zip(axes, quantities):
    ax.plot(reference[:, 0], reference[:, hertz_col], "k-", label="Hertz")
    for gap, marker in (("exact", "x"), ("screened", "o")):
        ax.plot(data[gap][:, 0], data[gap][:, col], marker, label=gap + " gap")
    ax.set_xlabel("indentation")
    ax.set_title(label)
    ax.grid(True, alpha=0.3)
axes[0].legend()
fig.suptitle("Master slave contact: phi = 1 on the block only, half-space contact")
fig.tight_layout()
fig.savefig("hertz_comparison.png", dpi=150)

print("Relative errors against Hertz (computed / Hertz - 1)")
print(f"{'indentation':>12} {'gap':>9} {'force':>10} {'radius':>10} {'peak':>10}")
for gap in ("exact", "screened"):
    for r in data[gap]:
        print(
            f"{r[0]:12.5g} {gap:>9} {r[1] / r[2] - 1:10.3e} "
            f"{r[3] / r[4] - 1:10.3e} {r[5] / r[6] - 1:10.3e}"
        )
print("Figure written to hertz_comparison.png")
