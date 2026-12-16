"""Compares the two ways of computing the collocation jump coefficient alpha
for the screened kernel on the unit sphere (kappa = 12, phi = 1).

For each case folder (laplace_r*, screened_r*) this script reports:
  - the relative L1, L2 and Linf errors of dphi/dn against the exact value
    kappa + 1/R = 13, computed by case_errors() of ../convergence/errors.py;
  - the observed order of the L2 error between successive refinements;
  - the minimum, mean and maximum of alpha at the nodes. On a smooth
    surface the exact alpha is 0.5, so alpha - 0.5 shows how far each
    method is from the exact jump.
The table is printed and written to errors.txt.
"""
import glob
import importlib.util
import os
import re

import meshio
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "convergence_errors", os.path.join(HERE, "..", "convergence", "errors.py"))
convergence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convergence)


def alpha_stats(folder):
    mesh = meshio.read(os.path.join(folder, "result_scalar_results.vtu"))
    alpha = mesh.point_data["alpha"].astype(float)
    return alpha.min(), alpha.mean(), alpha.max()


def wall_time(folder):
    try:
        return float(open(os.path.join(folder, "time.txt")).read().split()[-1])
    except (OSError, ValueError, IndexError):
        return float("nan")


def collect(method):
    rows = []
    for folder in glob.glob(os.path.join(HERE, method + "_r*")):
        if not os.path.exists(os.path.join(folder, "result_scalar_results.vtu")):
            continue
        row = convergence.case_errors(folder)
        row["level"] = int(re.search(r"_r(\d+)$", folder).group(1))
        row["alpha"] = alpha_stats(folder)
        row["time"] = wall_time(folder)
        rows.append(row)
    return sorted(rows, key=lambda r: r["level"])


def table(method, rows):
    lines = [f"{method}",
             f"{'ref':>3} {'cells':>6} {'h':>7} {'L1 rel':>9} {'L2 rel':>9} "
             f"{'order':>5} {'Linf rel':>9} {'alpha min':>9} "
             f"{'alpha mean':>10} {'alpha max':>9} {'time s':>7}"]
    previous = None
    for r in rows:
        order = (np.log(previous["l2"] / r["l2"]) /
                 np.log(previous["h"] / r["h"]) if previous else float("nan"))
        a_min, a_mean, a_max = r["alpha"]
        lines.append(
            f"{r['level']:>3} {r['cells']:>6} {r['h']:>7.4f} {r['l1']:>9.2e} "
            f"{r['l2']:>9.2e} {order:>5.2f} {r['linf']:>9.2e} {a_min:>9.5f} "
            f"{a_mean:>10.5f} {a_max:>9.5f} {r['time']:>7.1f}")
        previous = r
    return "\n".join(lines)


if __name__ == "__main__":
    report = []
    for method, label in (
            ("laplace", "laplace_row_sums (r3 from ../convergence/collocation_r3)"),
            ("screened", "screened_function")):
        rows = collect(method)
        if method == "laplace":
            reference = os.path.join(HERE, "..", "convergence", "collocation_r3")
            if os.path.exists(os.path.join(reference,
                                           "result_scalar_results.vtu")):
                row = convergence.case_errors(reference)
                row["level"], row["alpha"] = 3, alpha_stats(reference)
                row["time"] = wall_time(reference)
                rows.append(row)
        if rows:
            report.append(table(label, rows))
    text = "\n\n".join(report)
    print(text)
    open(os.path.join(HERE, "errors.txt"), "w").write(text + "\n")
