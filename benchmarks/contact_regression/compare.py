#!/usr/bin/env python3
"""Compare the contact results of two runs of the regression case.

    compare.py <reference run directory> <new run directory> [tolerance]

Reads the tables of the Kelvin contact (*_kelvin_contact.txt, the rows of
*_kelvin_iterations.txt and their "# rates" lines) and reports the largest
difference of the numeric fields, relative to the largest magnitude of
their column; timing lines are skipped. The lengths of the iteration table
(displacement change, penetration, normal and tangential change), which
converge to round-off, are measured against the indentation as well. Exits
with 1 when a difference exceeds the tolerance, or when the tables do not
have the same rows.

The default tolerance, 0, asks for bit-identical results: for changes that
only reorganise the computation. Changes that reorder floating-point
operations agree to round-off only; 1e-8 is a suitable tolerance there
(the force relative to the exact gap is itself a difference of forces, and
loses a few digits). The "# rates" lines then get a tolerance of at least
1e-3 of their own: ratios of corrections and finite differences of the
normal field at a converged state, which are themselves at round-off,
amplify a perturbation of 1e-14 in the state to 1e-4.
"""
import glob
import os
import sys


def numbers(token):
    try:
        return float(token)
    except ValueError:
        return None


def rows(path):
    """The lines of a table as lists of tokens, without comments other than
    the rates, nor timing lines."""
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("# timing"):
                continue
            if line.startswith("#") and not line.startswith("# rates"):
                continue
            out.append(line.split())
    return out


# Columns of the data rows of _kelvin_iterations.txt that are lengths: the
# largest displacement change, penetration, normal and tangential change.
ITERATION_LENGTHS = (7, 8, 9, 10)


def compare(a_path, b_path):
    """The largest difference of a numeric field, relative to the largest
    magnitude of its column (rows of the same kind, data or rates), and
    where it is. Differences at round-off of fields that are themselves
    round-off (displacement changes of 1e-15) then count for nothing."""
    a, b = rows(a_path), rows(b_path)
    if len(a) != len(b):
        return None, f"{len(a)} rows against {len(b)}"
    lengths = ITERATION_LENGTHS if a_path.endswith("_kelvin_iterations.txt") \
        else ()
    scale = {}
    for ra, rb in zip(a, b):
        if len(ra) != len(rb):
            return None, f"{len(ra)} fields against {len(rb)}"
        kind = ra[0] == "#"
        for c, (ta, tb) in enumerate(zip(ra, rb)):
            xa, xb = numbers(ta), numbers(tb)
            if xa is not None and xb is not None:
                key = (kind, c)
                scale[key] = max(scale.get(key, 0.0), abs(xa), abs(xb))
                # The indentation, first field of a data row.
                if not kind and c in lengths:
                    scale[key] = max(scale[key], abs(float(ra[0])))
    worst, where = [0.0, 0.0], ["", ""]
    for k, (ra, rb) in enumerate(zip(a, b)):
        kind = ra[0] == "#"
        for c, (ta, tb) in enumerate(zip(ra, rb)):
            xa, xb = numbers(ta), numbers(tb)
            if xa is None or xb is None:
                if ta != tb:
                    return None, f"row {k}, field {c}: {ta} against {tb}"
                continue
            d = abs(xa - xb) / max(scale[(kind, c)], 1e-300)
            if d > worst[kind]:
                worst[kind] = d
                where[kind] = f"row {k}, field {c}: {ta} against {tb}"
    return worst, where


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    ref, new = sys.argv[1], sys.argv[2]
    tolerance = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    failed = False
    for pattern in ("*_kelvin_contact.txt", "*_kelvin_iterations.txt"):
        for a_path in sorted(glob.glob(os.path.join(ref, pattern))):
            b_path = os.path.join(new, os.path.basename(a_path))
            if not os.path.exists(b_path):
                print(f"{os.path.basename(a_path)}: missing in {new}")
                failed = True
                continue
            worst, where = compare(a_path, b_path)
            name = os.path.basename(a_path)
            if worst is None:
                print(f"{name}: different tables, {where}")
                failed = True
                continue
            rates_tolerance = tolerance if tolerance == 0 else \
                max(tolerance, 1e-3)
            for kind, label, limit in ((0, "", tolerance),
                                       (1, " (rates)", rates_tolerance)):
                if kind == 1 and not any(where):
                    continue
                flag = "ok" if worst[kind] <= limit else "DIFFERENT"
                detail = ", " + where[kind] if worst[kind] > 0 else ""
                print(f"{name}{label}: largest relative difference "
                      f"{worst[kind]:.3e} ({flag}{detail})")
                failed |= worst[kind] > limit
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
