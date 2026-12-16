"""Errors of dphi/dn against the exact solution for test A, and the plots.

Test A: a sphere of radius R alone, screened kernel exp(-kappa r)/(4 pi r),
phi = 1 on the sphere, unbounded exterior domain. The exact solution is
phi(r) = R exp(-kappa (r - R)) / r, so on the sphere

    dphi/dn = kappa + 1/R        (= 13 for kappa = 12, R = 1)

with n pointing into the sphere (out of the domain), constant everywhere.

For each case folder (collocation_r*, galerkin_r*) the script reads
result_scalar_results.vtu and integrates over the cells of the mesh, with a
3x3 Gauss rule on the bilinear interpolation of the nodal values:

    L1 = int |u_h - u| dS / int |u| dS
    L2 = sqrt(int (u_h - u)^2 dS) / sqrt(int u^2 dS)

The exact value u is taken at the point of the sphere that each point
represents, so it is the constant above: the errors measure the solution,
not the approximation of the sphere by the cells (unlike the "dPhidN true
relative L_2 error" of log.txt, which evaluates the exact gradient at the
points of the flat cells, inside the sphere).

Output: errors.txt (table, with the observed orders) and collocation.png,
galerkin.png (relative L1 and L2 against the mesh size h).
"""
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import meshio
import numpy as np

KAPPA = 12.0
RADIUS = 1.0
EXACT = KAPPA + 1.0 / RADIUS

HERE = os.path.dirname(os.path.abspath(__file__))

# 3x3 Gauss rule on [0, 1]^2
_g = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)]) * 0.5 + 0.5
_w = np.array([5.0, 8.0, 5.0]) / 18.0
GX, GY = np.meshgrid(_g, _g, indexing="ij")
GW = np.outer(_w, _w)


def case_errors(folder):
    mesh = meshio.read(os.path.join(folder, "result_scalar_results.vtu"))
    points = mesh.points
    values = mesh.point_data["dphi_dn"].astype(float)
    quads = mesh.cells_dict["quad"]
    # VTK quad order 0 1 3 2 -> lexicographic (0,0) (1,0) (0,1) (1,1)
    lex = quads[:, [0, 1, 3, 2]]
    p = points[lex]  # (cells, 4, 3)
    u = values[lex]  # (cells, 4)

    s, t = GX.ravel(), GY.ravel()
    shape = np.stack([(1 - s) * (1 - t), s * (1 - t), (1 - s) * t, s * t], 1)
    ds = np.stack([-(1 - t), (1 - t), -t, t], 1)
    dt = np.stack([-(1 - s), -s, (1 - s), s], 1)
    xs = np.einsum("qk,ckd->cqd", ds, p)
    xt = np.einsum("qk,ckd->cqd", dt, p)
    jxw = np.linalg.norm(np.cross(xs, xt), axis=2) * GW.ravel()
    uh = np.einsum("qk,ck->cq", shape, u)
    err = uh - EXACT

    l1 = np.sum(np.abs(err) * jxw) / np.sum(abs(EXACT) * jxw)
    l2 = np.sqrt(np.sum(err**2 * jxw)) / np.sqrt(np.sum(EXACT**2 * jxw))
    edges = np.concatenate(
        [np.linalg.norm(p[:, a] - p[:, b], axis=1)
         for a, b in ((0, 1), (2, 3), (0, 2), (1, 3))])
    return dict(cells=len(quads), h=edges.mean(), l1=l1, l2=l2,
                linf=np.abs(values - EXACT).max() / abs(EXACT))


def wall_time(folder):
    try:
        return float(open(os.path.join(folder, "time.txt")).read().split()[-1])
    except (OSError, ValueError, IndexError):
        return float("nan")


def collect(formulation):
    rows = []
    for folder in glob.glob(os.path.join(HERE, formulation + "_r*")):
        if not os.path.exists(os.path.join(folder, "result_scalar_results.vtu")):
            continue
        row = case_errors(folder)
        row["level"] = int(re.search(r"_r(\d+)$", folder).group(1))
        row["time"] = wall_time(folder)
        rows.append(row)
    return sorted(rows, key=lambda r: r["level"])


def orders(rows, key):
    out = [float("nan")]
    for a, b in zip(rows, rows[1:]):
        out.append(np.log(a[key] / b[key]) / np.log(a["h"] / b["h"]))
    return out


def table(formulation, rows):
    lines = [f"{formulation}  (exact dphi/dn = {EXACT:g})",
             f"{'ref':>3} {'cells':>6} {'h':>8} {'L1 rel':>9} {'order':>5} "
             f"{'L2 rel':>9} {'order':>5} {'Linf rel':>9} {'time s':>7}"]
    for r, o1, o2 in zip(rows, orders(rows, "l1"), orders(rows, "l2")):
        lines.append(
            f"{r['level']:>3} {r['cells']:>6} {r['h']:>8.4f} {r['l1']:>9.2e} "
            f"{o1:>5.2f} {r['l2']:>9.2e} {o2:>5.2f} {r['linf']:>9.2e} "
            f"{r['time']:>7.1f}")
    return "\n".join(lines)


# Chart chrome: one light theme, two categorical slots + a gray reference.
INK, INK2, GRID, AXIS = "#191919", "#191919", "#e7e7e7", "#191919"
SERIES = {"l1": ("#257de0", "o", "L1"), "l2": ("#f47230", "s", "L2")}


def plot(formulation, rows, path):
    fig, ax = plt.subplots(figsize=(6.0, 4.5), dpi=150)
    h = np.array([r["h"] for r in rows])
    for key, (color, marker, name) in SERIES.items():
        e = np.array([r[key] for r in rows])
        ax.loglog(h, e, color=color, marker=marker, markersize=7,
                  linewidth=2, markeredgecolor="white", markeredgewidth=1.5,
                  label=f"{name} relative error")
    # O(h^2) reference through the first L2 point
    ref = rows[0]["l2"] * (h / h[0]) ** 2
    ax.loglog(h, ref * 0.5, color=AXIS, linestyle="--", linewidth=1.5,
              label=r"$O(h^2)$")
    ax.set_xlabel("mesh size h", color=INK2)
    ax.set_ylabel("relative error of dphi/dn", color=INK2)
    ax.set_title(f"Test A, unit sphere, kappa = {KAPPA:g}: {formulation}",
                 color=INK, fontsize=15, loc="left")
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.grid(False, which="minor")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, which="both")
    # One tick per mesh: h and its number of cells.
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(h))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(
        [f"{r['h']:.3f}\n{r['cells']} cells" for r in rows]))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlim(h[0] * 1.25, h[-1] / 1.25)
    ax.legend(frameon=False, labelcolor=INK2, fontsize=13)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    report = []
    for formulation in ("collocation", "galerkin"):
        rows = collect(formulation)
        if not rows:
            continue
        report.append(table(formulation, rows))
        plot(formulation, rows, os.path.join(HERE, formulation + ".png"))
    text = "\n\n".join(report)
    print(text)
    open(os.path.join(HERE, "errors.txt"), "w").write(text + "\n")
