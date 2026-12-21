"""Unbiased contact against Hertz.

Reads result_contact_detection.txt, written by the contact detection study,
and compares the force, the contact radius and the peak pressure with
Hertz's solution, as functions of the indentation (the approach past the
first touch). Writes the figure hertz_comparison.png and prints the relative
errors.
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = []
with open("result_contact_detection.txt") as f:
    for line in f:
        if line.startswith("#") or not line.strip():
            continue
        rows.append([float(v) for v in line.split()])
# Columns: case approach indentation target_force force hertz_force
# contact_radius hertz_contact_radius peak_pressure hertz_peak_pressure ...
data = np.array(rows)
data = data[data[:, 2] > 0]  # only the cases in contact
data = data[np.argsort(data[:, 2])]
imposed_force = ~np.isnan(data[:, 3])

quantities = [("force", 4, 5), ("contact radius", 6, 7), ("peak pressure", 8, 9)]
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, (label, col, hertz_col) in zip(axes, quantities):
    ax.plot(data[:, 2], data[:, hertz_col], "k-", label="Hertz")
    ax.plot(data[~imposed_force, 2], data[~imposed_force, col], "o",
            label="imposed approach")
    if imposed_force.any():
        ax.plot(data[imposed_force, 2], data[imposed_force, col], "s",
                label="imposed force")
    ax.set_xlabel("indentation")
    ax.set_title(label)
    ax.grid(True, alpha=0.3)
axes[0].legend()
fig.suptitle("Unbiased contact: phi = 1 on both bodies")
fig.tight_layout()
fig.savefig("hertz_comparison.png", dpi=150)

print("Relative errors against Hertz (computed / Hertz - 1)")
print(f"{'case':>5} {'indentation':>12} {'force':>10} {'radius':>10} {'peak':>10}")
for r in data:
    print(
        f"{int(r[0]):5d} {r[2]:12.5g} {r[4] / r[5] - 1:10.3e} "
        f"{r[6] / r[7] - 1:10.3e} {r[8] / r[9] - 1:10.3e}"
    )
print("Figure written to hertz_comparison.png")
