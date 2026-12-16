"""Plot dphi_dn along the diagonal of the top face of the block for every
position of a rigid motion sweep (result_posXX_scalar_results.vtu)."""
import sys, glob
import numpy as np
import meshio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run = sys.argv[1]
out = sys.argv[2]
z_top, half = -1.02, 2.0

table = np.loadtxt(f"{run}/result_rigid_motion.txt", ndmin=2)
gaps = {int(r[0]): r[2] for r in table}

s = np.linspace(-half, half, 4001)  # x = y = s


def sample(path):
    m = meshio.read(path)
    p, f = m.points, m.point_data["dphi_dn"]
    quads = m.cells_dict["quad"]
    vals = np.full(s.size, np.nan)
    for q in quads:
        v = p[q]
        if np.any(np.abs(v[:, 2] - z_top) > 1e-6):
            continue  # only cells of the top face
        x0, x1 = v[:, 0].min(), v[:, 0].max()
        y0, y1 = v[:, 1].min(), v[:, 1].max()
        if x1 < -half - 1e-9 or x0 > half + 1e-9:
            continue
        inside = (s >= x0 - 1e-12) & (s <= x1 + 1e-12) & (s >= y0 - 1e-12) & (s <= y1 + 1e-12)
        if not inside.any():
            continue
        # Bilinear interpolation from the four corner values.
        c = {}
        for k in range(4):
            c[(v[k, 0] > (x0 + x1) / 2, v[k, 1] > (y0 + y1) / 2)] = f[q[k]]
        a = (s[inside] - x0) / (x1 - x0)
        b = (s[inside] - y0) / (y1 - y0)
        vals[inside] = (c[(0, 0)] * (1 - a) * (1 - b) + c[(1, 0)] * a * (1 - b)
                        + c[(0, 1)] * (1 - a) * b + c[(1, 1)] * a * b)
    return vals


fig, axes = plt.subplots(2, 1, figsize=(9, 8))
r = np.sqrt(2) * s
for path in sorted(glob.glob(f"{run}/result_pos*_scalar_results.vtu")):
    k = int(path.split("_pos")[1][:2])
    v = sample(path)
    lab = f"gap {gaps[k]:.3g}"
    axes[0].plot(r, v, label=lab)
    axes[1].plot(r, v, label=lab)
    centre = v[np.argmin(np.abs(s))]
    edge = np.nanmax(np.abs(v))
    print(f"pos {k}: gap {gaps[k]:.4g}  dphi_dn(centre) {centre:.4g}  "
          f"max|dphi_dn| {edge:.4g}  at r={r[np.nanargmax(np.abs(v))]:.3f}")
axes[0].set_title("dphi_dn on the diagonal x = y of the block top face (z = -1.02)")
axes[0].set_ylabel("dphi_dn")
axes[0].legend()
axes[1].set_xlim(-0.6, 0.6)
axes[1].set_ylim(-0.5, 13)
axes[1].set_xlabel("signed distance from the axis along the diagonal")
axes[1].set_ylabel("dphi_dn (zoom on the contact zone)")
for ax in axes:
    ax.axhline(0, color="k", lw=0.5)
    ax.axhline(12, color="gray", ls=":", lw=0.8)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(out, dpi=130)
print("saved", out)
