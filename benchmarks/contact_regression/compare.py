#!/usr/bin/env python3
"""Compare the contact results of two runs of the regression case.

    compare.py <reference run directory> <new run directory> [tolerance]

Reads the tables of the Kelvin contact (*_kelvin_contact.txt, the rows of
*_kelvin_iterations.txt and their "# rates" lines) and reports the largest
difference of the numeric fields, relative to the largest magnitude of
their column; timing lines are skipped. Exits with 1 when a
difference exceeds the tolerance (default 1e-10), or when the tables do not
have the same rows.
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


def compare(a_path, b_path):
    """The largest difference of a numeric field, relative to the largest
    magnitude of its column (rows of the same kind, data or rates), and
    where it is. Differences at round-off of fields that are themselves
    round-off (displacement changes of 1e-15) then count for nothing."""
    a, b = rows(a_path), rows(b_path)
    if len(a) != len(b):
        return None, f"{len(a)} rows against {len(b)}"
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
    worst, where = 0.0, ""
    for k, (ra, rb) in enumerate(zip(a, b)):
        kind = ra[0] == "#"
        for c, (ta, tb) in enumerate(zip(ra, rb)):
            xa, xb = numbers(ta), numbers(tb)
            if xa is None or xb is None:
                if ta != tb:
                    return None, f"row {k}, field {c}: {ta} against {tb}"
                continue
            d = abs(xa - xb) / max(scale[(kind, c)], 1e-300)
            if d > worst:
                worst, where = d, f"row {k}, field {c}: {ta} against {tb}"
    return worst, where


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    ref, new = sys.argv[1], sys.argv[2]
    tolerance = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-10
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
            else:
                flag = "ok" if worst <= tolerance else "DIFFERENT"
                print(f"{name}: largest relative difference {worst:.3e} "
                      f"({flag}{', ' + where if worst > 0 else ''})")
                failed |= worst > tolerance
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
