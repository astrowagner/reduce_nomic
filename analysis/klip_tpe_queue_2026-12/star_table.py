"""Tabulate, per night, what sets up a KLIP-TPE run: bins, field rotation and coverage of the field.

usage: python analysis/klip_tpe_queue_2026-12/star_table.py ARCHIVE STATUS_CSV OUT_DIR
       [--targets T [T ...]] [--skip-targets T [T ...]] [--max-seconds S] [--python PY]

For Kevin's per-star discussion of KLIP-TPE set-ups (2026-12-17): for each night of the chosen targets
in the archive status table (``archive_status.py``), this gives the bins made and kept per chop of each
side, the field rotation over all bins with the angles unwrapped (northern targets that pass north of
the zenith cross +-180 deg, which the status table's span counts as nearly 360 deg), the share of the
circles at 2, 3, 4 and 5 arcsec that reach coverage 0.4 over all the night's partitions
(``analysis/procyon3-4_2026-11/position_coverage.py``, every 2nd frame), and the Procyon set-up's rules
applied to them: six annuli when at least half of the 4.0 arcsec circle reaches coverage 0.4, else
four; annulus 1 at 5e-4 for at least 60 deg of rotation, else 1.5e-3.

Coverage is measured once per night and kept in ``OUT_DIR/coverage_<night>.txt``, so a run stopped by
``--max-seconds`` picks up where it stopped when started again.

Parameters
----------
ARCHIVE : str
    The NOMIC archive, whose ``<night>/reduced_py/`` holds the port's binned cubes and angles.
STATUS_CSV : str
    The table ``archive_status.py`` wrote (columns ``night``, ``side``, ``binned_A``, ``final_A``,
    ``binned_B``, ``final_B``, ``state``).
OUT_DIR : str
    Folder for the coverage files and the tables, made if missing.
--targets : str list, optional
    Targets to include, as the night names begin (``BetaLeo``); default all.
--skip-targets : str list, default Procyon Vega
    Targets to leave out.
--max-seconds : float, default 150
    Stop starting coverage measurements after this many seconds; the tables then cover the nights
    measured so far, and the missing ones are listed.
--python : str, default the running interpreter
    Python that runs ``position_coverage.py``.

Returns
-------
OUT_DIR/coverage_<night>.txt : files
    ``position_coverage.py``'s summary for each night measured.
OUT_DIR/star_table.csv, OUT_DIR/star_table.md : files
    One row per night-side in usable or thin state: target, night, side, state, bins made and kept
    per chop, rotation (deg), coverage shares at 2-5 arcsec (%), and the suggested annuli and annulus-1
    contrast. Rewritten on every call.
stdout : text
    The markdown table, and the nights not yet measured.
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import time

import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
COVERAGE = os.path.join(HERE, "..", "procyon3-4_2026-11", "position_coverage.py")
RADII = (2.0, 3.0, 4.0, 5.0)


def unwrapped_span(angles_deg) -> float:
    """Return the span of a sequence of angles after unwrapping it across +-180 deg.

    Parameters
    ----------
    angles_deg : array_like, shape (n,)
        Angles in the order they were taken, degrees; NaN values are dropped.

    Returns
    -------
    span : float
        Largest less smallest unwrapped angle, degrees; NaN for no finite angle.
    """
    a = np.asarray(angles_deg, float).ravel()
    a = a[np.isfinite(a)]
    if not a.size:
        return float("nan")
    u = np.degrees(np.unwrap(np.radians(a)))
    return float(u.max() - u.min())


def side_rotation(red: str, night: str, side: str) -> float:
    """Return a side's field rotation over both chops' binned angles, unwrapped.

    Parameters
    ----------
    red : str
        The night's ``reduced_py`` folder.
    night, side : str
        The night's folder name and ``left`` or ``right``.

    Returns
    -------
    span : float
        The larger of the two chops' unwrapped spans, degrees; NaN when neither file is there.
    """
    spans = []
    for c in (1, 2):
        p = os.path.join(red, f"{night}_{side}_angles{c}_bin.fits")
        if os.path.exists(p):
            spans.append(unwrapped_span(fits.getdata(p)))
    spans = [s for s in spans if np.isfinite(s)]
    return max(spans) if spans else float("nan")


def parse_coverage(path: str) -> dict:
    """Read the share of each circle reaching the coverage threshold from a ``position_coverage.py`` summary.

    Parameters
    ----------
    path : str
        The summary file.

    Returns
    -------
    shares : dict of float to float
        Radius (arcsec) to the percentage of its circle that reaches the threshold.
    """
    out = {}
    for ln in open(path):
        m = re.match(r'\s*([0-9.]+)" \(\s*[0-9.]+ px\):\s*([0-9.]+)% of the circle reaches', ln)
        if m:
            out[float(m.group(1))] = float(m.group(2))
    return out


def measure(archive: str, night: str, out_dir: str, py: str) -> bool:
    """Measure one night's coverage over all its partitions, unless already measured.

    Parameters
    ----------
    archive : str
        The archive.
    night : str
        The night's folder name.
    out_dir : str
        Folder of the coverage files.
    py : str
        Python that runs ``position_coverage.py``.

    Returns
    -------
    ok : bool
        True when ``coverage_<night>.txt`` is there afterwards.
    """
    dst = os.path.join(out_dir, f"coverage_{night}.txt")
    if os.path.exists(dst):
        return True
    red = os.path.join(archive, night, "reduced_py")
    parts = []
    for side in ("left", "right"):
        for c, lab in ((1, "A"), (2, "B")):
            cube = os.path.join(red, f"{night}_{side}_cube{c}_align_cen_bin.fits")
            ang = os.path.join(red, f"{night}_{side}_angles{c}_bin.fits")
            if os.path.exists(cube) and os.path.exists(ang):
                parts += ["--part", f"{side}_{lab}", cube, ang]
    if not parts:
        return False
    cmd = [py, "-B", COVERAGE, *parts, "--rho", "4.9", "--pa", "333", "--half", "330", "--step", "2",
           "--radii", *[str(r) for r in RADII], "--min-coverage", "0.4", "--out", dst]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    return os.path.exists(dst)


def main(argv=None) -> int:
    """Measure what is missing within the time budget, then write the tables.

    Parameters
    ----------
    argv : list of str or None, default None
        The command line; None reads ``sys.argv[1:]``.

    Returns
    -------
    status : int
        0 when every night is measured, 3 when some are left for another call.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("archive")
    ap.add_argument("status_csv")
    ap.add_argument("out_dir")
    ap.add_argument("--targets", nargs="+", default=None)
    ap.add_argument("--skip-targets", nargs="+", default=["Procyon", "Vega"])
    ap.add_argument("--max-seconds", type=float, default=150.0)
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    rows = []
    for r in csv.DictReader(open(a.status_csv)):
        tgt = re.sub(r"_\d{8}$", "", r["night"])
        if r.get("state") not in ("usable", "thin"):
            continue
        if (a.targets and tgt not in a.targets) or tgt in a.skip_targets:
            continue
        rows.append((tgt, r))
    t0, missing = time.time(), []
    for night in dict.fromkeys(r["night"] for _, r in rows):
        if time.time() - t0 > a.max_seconds or not measure(a.archive, night, a.out_dir, a.python):
            missing.append(night)
    out = []
    for tgt, r in rows:
        night, side = r["night"], r["side"]
        rot = side_rotation(os.path.join(a.archive, night, "reduced_py"), night, side)
        cov_path = os.path.join(a.out_dir, f"coverage_{night}.txt")
        cov = parse_coverage(cov_path) if os.path.exists(cov_path) else {}
        c4 = cov.get(4.0)
        out.append({"target": tgt, "night": night, "side": side, "state": r["state"],
                    "bins_A": f"{r['binned_A']}/{r['final_A']}", "bins_B": f"{r['binned_B']}/{r['final_B']}",
                    "rotation_deg": f"{rot:.1f}",
                    **{f"cov_{int(x)}as": ("" if x not in cov else f"{cov[x]:.0f}") for x in RADII},
                    "annuli": "" if c4 is None else ("6" if c4 >= 50 else "4"),
                    "annulus1_contrast": "" if not np.isfinite(rot) else ("5e-4" if rot >= 60 else "1.5e-3")})
    keys = list(out[0]) if out else []
    with open(os.path.join(a.out_dir, "star_table.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(out)
    head = ["Target", "Night", "Side", "State", "Bins A (made/kept)", "Bins B (made/kept)", "Rotation (deg)",
            "2\" %", "3\" %", "4\" %", "5\" %", "Annuli", "Annulus 1"]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(str(v) for v in o.values()) + " |" for o in out]
    with open(os.path.join(a.out_dir, "star_table.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md))
    if missing:
        print(f"not measured yet ({len(missing)}): " + " ".join(missing))
    return 3 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
