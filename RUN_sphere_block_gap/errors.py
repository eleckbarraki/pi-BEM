"""Errors of the gap sweep on sphere_block (see run_all.sh).

The problem, screened kernel with phi = 1 on the sphere and on the block, has
no exact solution, so the errors are of two kinds:

1. The gap recovered from dphi_dn at the closest points, with the formula of
   the gap refinement (exact between two parallel walls):

       g_est = (2 / kappa) artanh(dphi_dn / kappa)

   against the exact gap g (sphere of radius 1 against the plane z = -1.02).
   Its error is the discretization error plus the error of the parallel-wall
   model, which does not vanish with h. g_cor is the gap that the curvature
   corrected model (flux_model()) gives, with the curvatures of the sphere and
   of the block: what is left of its error is the discretization error and
   the second order of the model.

2. Self-convergence of the discretization, against the reference case
   g<g>_ref of the same gap:
     - dphi_dn at the closest point of the block, (0, 0, -1.02), a node;
     - dphi_dn at the closest point of the sphere, (0, 0, -1 - d);
     - the total flux through the sphere, int dphi_dn dS (bilinear cells).

Output: errors.txt (one table per gap) and gap_errors.png.
"""
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import meshio
import numpy as np

KAPPA = 12.0
GRID_GAP = 0.02
BLOCK_TOP = -1.02
HERE = os.path.dirname(os.path.abspath(__file__))

_g = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)]) * 0.5 + 0.5
_w = np.array([5.0, 8.0, 5.0]) / 18.0
GX, GY = np.meshgrid(_g, _g, indexing="ij")
GW = np.outer(_w, _w).ravel()


RADIUS = 1.0
K_SPHERE = 2.0 / RADIUS  # sum of the principal curvatures, convex: > 0
K_BLOCK = 0.0


def g_est(flux):
    x = np.clip(flux / KAPPA, -1 + 1e-15, 1 - 1e-15)
    return 2.0 / KAPPA * np.arctanh(x)


def flux_model(g, k_own, k_other):
    """dphi_dn at the closest point of a surface, at distance g from another,
    phi = 1 on both, to first order in the curvatures.

    k_own, k_other: sum of the principal curvatures of this surface and of
    the other one, at the closest points (> 0 when convex towards the gap).
    With h(r) the local gap, phi0 = cosh(kappa (z - h/2)) / cosh(kappa h/2)
    (parallel walls), and the correction phi1 of the lateral Laplacian of
    phi0 solves phi1'' - kappa^2 phi1 = -Delta_r phi0, phi1 = 0 on the walls:

      dphi_dn = kappa tanh(kappa g/2)
              + [k_own (cosh(kappa g) - kappa g / sinh(kappa g))
                 + k_other (kappa g coth(kappa g) - 1)] / (4 cosh^2(kappa g/2))

    Limits: g -> infinity gives kappa + k_own/2 (an isolated surface: the
    sphere kappa + 1/R exactly); for kappa g small the relative correction of
    a flat surface facing a sphere is g / (3 R)."""
    x = KAPPA * g
    base = KAPPA * np.tanh(x / 2)
    own = np.cosh(x) - x / np.sinh(x)
    other = x / np.tanh(x) - 1.0
    return base + (k_own * own + k_other * other) / (4 * np.cosh(x / 2) ** 2)


def g_cor(flux, k_own, k_other):
    """The gap that flux_model gives this flux: bisection (it increases with
    g, from 0 at g = 0). nan if the flux is not positive."""
    if not flux > 0:
        return float("nan")
    lo, hi = 1e-12, 10.0
    if flux >= flux_model(hi, k_own, k_other):
        return float("inf")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if flux_model(mid, k_own, k_other) < flux:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def value_at(points, values, quads, target):
    """dphi_dn at the point of the surface closest to target: bilinear
    interpolation in the cell whose centroid is nearest, by projection."""
    lex = quads[:, [0, 1, 3, 2]]
    c = points[lex].mean(1)
    k = np.argmin(np.linalg.norm(c - target, axis=1))
    p, u = points[lex[k]], values[lex[k]]
    # Newton on the bilinear map, least squares
    st = np.array([0.5, 0.5])
    for _ in range(20):
        s, t = st
        x = (p[0] * (1 - s) * (1 - t) + p[1] * s * (1 - t) +
             p[2] * (1 - s) * t + p[3] * s * t)
        J = np.stack([(p[1] - p[0]) * (1 - t) + (p[3] - p[2]) * t,
                      (p[2] - p[0]) * (1 - s) + (p[3] - p[1]) * s], 1)
        st = st + np.linalg.lstsq(J, target - x, rcond=None)[0]
    s, t = np.clip(st, 0, 1)
    return (u[0] * (1 - s) * (1 - t) + u[1] * s * (1 - t) +
            u[2] * (1 - s) * t + u[3] * s * t)


def case(folder, gap):
    files = glob.glob(os.path.join(folder, "result_pos*_scalar_results.vtu"))
    if not files:
        return None
    mesh = meshio.read(files[0])
    points = mesh.points
    values = mesh.point_data["dphi_dn"].astype(float)
    quads = mesh.cells_dict["quad"]
    d = GRID_GAP - gap
    centre = np.array([0.0, 0.0, -d])
    # sphere cells: all their vertices on the sphere of radius 1 around centre
    on_sphere = np.all(
        np.abs(np.linalg.norm(points[quads] - centre, axis=2) - 1) < 5e-4, 1)
    sq, bq = quads[on_sphere], quads[~on_sphere]

    lex = sq[:, [0, 1, 3, 2]]
    p, u = points[lex], values[lex]
    s, t = GX.ravel(), GY.ravel()
    shape = np.stack([(1 - s) * (1 - t), s * (1 - t), (1 - s) * t, s * t], 1)
    ds = np.stack([-(1 - t), (1 - t), -t, t], 1)
    dt = np.stack([-(1 - s), -s, (1 - s), s], 1)
    xs = np.einsum("qk,ckd->cqd", ds, p)
    xt = np.einsum("qk,ckd->cqd", dt, p)
    jxw = np.linalg.norm(np.cross(xs, xt), axis=2) * GW
    total = np.sum(np.einsum("qk,ck->cq", shape, u) * jxw)

    sp = value_at(points, values, sq, centre + np.array([0, 0, -1.0]))
    bp = value_at(points, values, bq, np.array([0, 0, BLOCK_TOP]))
    # smallest cell near the contact
    cc = points[quads].mean(1)
    near = np.linalg.norm(cc - np.array([0, 0, BLOCK_TOP + gap / 2]), axis=1)
    hmin = np.linalg.norm(points[quads[:, 0]] - points[quads[:, 1]], axis=1)
    return dict(cells=len(quads), h_contact=hmin[np.argmin(near)],
                sphere=sp, block=bp, flux=total)


def wall_time(folder):
    try:
        return float(open(os.path.join(folder, "time.txt")).read().split()[-1])
    except (OSError, ValueError, IndexError):
        return float("nan")


def collect(gap):
    rows = []
    for folder in glob.glob(os.path.join(HERE, f"g{gap}_*")):
        name = os.path.basename(folder)[len(f"g{gap}_"):]
        r = case(folder, float(gap))
        if r is None:
            continue
        r["name"], r["time"] = name, wall_time(folder)
        r["order"] = (int(name[1:]) if re.fullmatch(r"c\d+", name) else
                      1000 if name == "full" else 2000)
        rows.append(r)
    return sorted(rows, key=lambda r: r["order"])


def gaps_present():
    found = {re.match(r"g([0-9.]+)_", os.path.basename(f)).group(1)
             for f in glob.glob(os.path.join(HERE, "g[0-9]*_*")) if os.path.isdir(f)}
    return sorted(found, key=float, reverse=True)


def table(gap, rows):
    g = float(gap)
    ref = next((r for r in rows if r["name"] == "ref"), None)
    lines = [f"gap {g:g}   (g_est = 2/kappa artanh(dphi_dn/kappa); g_cor: "
             "corrected for the curvature, flux_model(); self-convergence "
             "against ref)",
             f"{'case':>5} {'cells':>6} {'h_cont':>7} {'dpdn blk':>9} "
             f"{'g_est blk':>9} {'err':>8} {'g_cor err':>9} "
             f"{'dpdn sph':>9} {'g_est sph':>9} {'err':>8} {'g_cor err':>9} "
             f"{'flux':>9} {'sc blk':>8} {'sc sph':>8} "
             f"{'sc flux':>8} {'time s':>7}"]
    for r in rows:
        eb = (g_est(r["block"]) - g) / g
        es = (g_est(r["sphere"]) - g) / g
        cb = (g_cor(r["block"], K_BLOCK, K_SPHERE) - g) / g
        cs = (g_cor(r["sphere"], K_SPHERE, K_BLOCK) - g) / g
        if ref is not None and r is not ref:
            sc = [abs(r[k] - ref[k]) / abs(ref[k])
                  for k in ("block", "sphere", "flux")]
        else:
            sc = [float("nan")] * 3
        lines.append(
            f"{r['name']:>5} {r['cells']:>6} {r['h_contact']:>7.4f} "
            f"{r['block']:>9.5f} {g_est(r['block']):>9.6f} {eb:>+8.2e} "
            f"{cb:>+9.2e} "
            f"{r['sphere']:>9.5f} {g_est(r['sphere']):>9.6f} {es:>+8.2e} "
            f"{cs:>+9.2e} "
            f"{r['flux']:>9.4f} {sc[0]:>8.2e} {sc[1]:>8.2e} {sc[2]:>8.2e} "
            f"{r['time']:>7.1f}")
    return "\n".join(lines)


def plot(all_rows, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)
    colors = ["#257de0", "#f47230", "#2ca02c", "#9467bd", "#8c564b"]
    for (gap, rows), color in zip(all_rows.items(), colors):
        g = float(gap)
        ref = next((r for r in rows if r["name"] == "ref"), None)
        runs = [r for r in rows if r["name"] != "ref"]
        cells = [r["cells"] for r in runs]
        if ref is not None:
            sc = [abs(r["block"] - ref["block"]) / abs(ref["block"])
                  for r in runs]
            axes[0].loglog(cells, sc, marker="o", color=color,
                           label=f"g = {g:g}")
        eg = [abs(g_est(r["block"]) - g) / g for r in rows]
        ec = [abs(g_cor(r["block"], K_BLOCK, K_SPHERE) - g) / g for r in rows]
        axes[1].loglog([r["cells"] for r in rows], eg, marker="s",
                       color=color, label=f"g = {g:g}, parallel walls")
        axes[1].loglog([r["cells"] for r in rows], ec, marker="o",
                       color=color, linestyle="--", markerfacecolor="white",
                       label=f"g = {g:g}, curvature corrected")
    axes[0].set_title("dphi_dn at the closest point, vs reference",
                      loc="left")
    axes[1].set_title("gap recovered from dphi_dn, vs exact gap", loc="left")
    axes[1].legend(frameon=False, fontsize=7, ncol=2)
    for ax in axes:
        ax.set_xlabel("cells (adaptive cycles)")
        ax.set_ylabel("relative error")
        ax.grid(True, which="major", color="#e7e7e7")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    all_rows, report = {}, []
    for gap in gaps_present():
        rows = collect(gap)
        if rows:
            all_rows[gap] = rows
            report.append(table(gap, rows))
    text = "\n\n".join(report)
    print(text)
    open(os.path.join(HERE, "errors.txt"), "w").write(text + "\n")
    plot(all_rows, os.path.join(HERE, "gap_errors.png"))
