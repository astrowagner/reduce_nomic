"""Draw the Procyon_4 swap test: four re-reductions with one grid of injected sources, images on top, S/N maps below.

Each panel is a ``klip-tpe rereduce`` output folder: one frame set (the IDL port's or pyNOMIC's
preprocessing) reduced with one run's winners (the IDL port run's or the pyNOMIC run's), every folder
with the same ``--verify-sources`` list.  The top row shows each injected stitch
(``klip_stitched_inj.fits``) on one asinh color scale; the bottom row each injected S/N map
(``klip_stitched_snr_inj.fits``) with every source's S/N from the folder's own stitched verify
(``stitched_verify_report.txt``, path A) printed beside it.

Usage
-----
python3 swap_grid_figure.py --panel TITLE DIR [--panel ...] --out OUT_DIR [--pxscale 0.0179] [--rmax 5.6]

Parameters
----------
--panel TITLE DIR : str
    A panel's title (a comma splits it over two lines) and its ``rereduce`` output folder.  Give it
    once per column, left to right; all folders must list the same injected sources.
--out OUT_DIR : str
    New folder for the outputs; it must not exist.
--pxscale : float, default 0.0179
    Pixel scale, arcsec/px.
--rmax : float, default 5.6
    Half-width of the panels, arcsec.

Returns
-------
None
    Writes to OUT_DIR ``swap_grid.png`` (the figure), ``swap_grid_snr.txt`` (per source: rho, PA,
    contrast and each panel's S/N) and ``command.txt``, and prints the table.

Notes
-----
A source at separation rho and position angle PA (degrees east of north) sits at
x = cx - rho sin(PA) / pxscale, y = cy + rho cos(PA) / pxscale in the north-up, east-left images,
with (cx, cy) = ((nx-1)/2, (ny-1)/2), where klip-tpe keeps the star.  The color scale of the top row is
an asinh stretch whose linear width is the robust sigma of the first panel's injected image between
0.7 and 5.5 arcsec, from -5 to +40 times that width.
"""
import argparse
import os
import re
import sys

import numpy as np
from astropy.io import fits

#: One source line of a stitched verify report: rho, PA, contrast and the path-A S/N.
SOURCE = re.compile(r'rho=\s*([0-9.]+)"\s+PA=\s*(-?[0-9.]+)\s+c=\s*([0-9.]+E[-+][0-9]+)\s*\|\s*S/N=\s*(-?[0-9.]+|nan)')


def read_verify(path):
    """Return the injected sources and their path-A S/N from a stitched verify report.

    Parameters
    ----------
    path : str
        ``stitched_verify_report.txt``.

    Returns
    -------
    rows : list of tuple
        ``(rho, pa, contrast, snr)`` as floats, in the report's order.

    Raises
    ------
    ValueError
        If the report lists no source.
    """
    lines = open(path).read().splitlines()
    start = next((i for i, ln in enumerate(lines) if "injection calibration" in ln), None)
    if start is None:
        raise ValueError(f"{path}: no injection-calibration block")
    rows = []
    for ln in lines[start + 1:]:
        if ln.startswith("#") and rows:
            break
        m = SOURCE.search(ln)
        if m:
            rows.append(tuple(float(v) for v in m.groups()))
    if not rows:
        raise ValueError(f"{path}: no source in the injection-calibration block")
    return rows


def robust_sigma(v):
    """Return 1.4826 times the median absolute deviation of the finite values.

    Parameters
    ----------
    v : ndarray
        The values.

    Returns
    -------
    sigma : float
        The robust standard deviation.
    """
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def main(argv=None):
    """Draw and tabulate; see the module docstring.

    Parameters
    ----------
    argv : list of str, optional
        The command line; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Writes the outputs listed in the module docstring.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--panel", nargs=2, action="append", required=True, metavar=("TITLE", "DIR"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--pxscale", type=float, default=0.0179)
    ap.add_argument("--rmax", type=float, default=5.6)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        ap.error(f"{a.out} exists")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from matplotlib.colors import AsinhNorm
    panels = []
    for title, d in a.panel:
        inj = np.asarray(fits.getdata(os.path.join(d, "klip_stitched_inj.fits")), float)
        snr = np.asarray(fits.getdata(os.path.join(d, "klip_stitched_snr_inj.fits")), float)
        if inj.ndim > 2:
            inj = inj[0]
        if snr.ndim > 2:
            snr = snr[0]
        panels.append((title, d, inj, snr, read_verify(os.path.join(d, "stitched_verify_report.txt"))))
    src0 = [r[:3] for r in panels[0][4]]
    for title, d, _, _, rows in panels[1:]:
        if [r[:3] for r in rows] != src0:
            ap.error(f"{d}: its injected sources are not the first panel's")
    os.makedirs(a.out)
    with open(os.path.join(a.out, "command.txt"), "w") as f:
        f.write(" ".join([os.path.basename(sys.argv[0])] + [f"'{v}'" if " " in v else v for v in sys.argv[1:]]) + "\n")
    # the S/N table
    lines = ["# S/N (stitched verify, path A) of each injected source in each panel",
             "# panels: " + "; ".join(f"{i + 1} = {t} ({d})" for i, (t, d, _, _, _) in enumerate(panels)),
             "  rho\"     PA   contrast  " + "  ".join(f"panel{i + 1:>2d}" for i in range(len(panels)))]
    for k, (rho, pa, c) in enumerate(src0):
        lines.append(f"{rho:5.3f} {pa:6.1f}  {c:.3e}  " + "  ".join(f"{p[4][k][3]:7.2f}" for p in panels))
    open(os.path.join(a.out, "swap_grid_snr.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    # the figure
    ny, nx = panels[0][2].shape
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    rr = np.hypot(xx - cx, yy - cy) * a.pxscale
    w = robust_sigma(panels[0][2][(rr > 0.7) & (rr < 5.5)])
    norm = AsinhNorm(linear_width=w, vmin=-5 * w, vmax=40 * w)
    # east offsets: column x lies (cx - x) px east of the star, so column 0 is drawn at the left
    ext = [(cx + 0.5) * a.pxscale, -(nx - 0.5 - cx) * a.pxscale, (-cy - 0.5) * a.pxscale, (ny - 0.5 - cy) * a.pxscale]
    ncol = len(panels)
    fig, axes = plt.subplots(2, ncol, figsize=(4.1 * ncol + 1.2, 8.6), squeeze=False)
    stroke = [patheffects.withStroke(linewidth=2.2, foreground="black")]
    for j, (title, d, inj, snr, rows) in enumerate(panels):
        for i, (img, kw) in enumerate(((inj, {"norm": norm}), (snr, {"vmin": -3, "vmax": 10}))):
            ax = axes[i, j]
            im = ax.imshow(img, origin="lower", cmap="inferno", extent=ext, interpolation="nearest", **kw)
            ax.set_xlim(a.rmax, -a.rmax)   # east left
            ax.set_ylim(-a.rmax, a.rmax)
            ax.set_xlabel("East Offset (arcsec)")
            if j == 0:
                ax.set_ylabel("North Offset (arcsec)")
            ax.set_title(("" if i == 0 else "S/N Map\n") + title.replace(", ", "\n"), fontsize=10)
            for side in ax.spines.values():
                side.set_visible(True)
            for rho, pa, c, s in rows:
                ex, ny_ = rho * np.sin(np.radians(pa)), rho * np.cos(np.radians(pa))
                ax.add_patch(plt.Circle((ex, ny_), 0.25, fill=False, color="white", lw=0.8))
                if i == 1:
                    ax.text(ex - 0.3, ny_ + 0.3, f"{s:.1f}", color="white", fontsize=7.5, ha="left", va="bottom",
                            path_effects=stroke)
            if j == ncol - 1:
                cb = fig.colorbar(im, ax=axes[i, :], shrink=0.9, pad=0.015)
                cb.set_label("Intensity (Stellar Peak = 1)" if i == 0 else "S/N")
                if i == 0:
                    ticks = [m * w for m in (-5, 0, 5, 10, 20, 40)]
                    cb.set_ticks(ticks)
                    cb.set_ticklabels(["0" if t == 0 else f"{t:.1e}" for t in ticks])
    fig.savefig(os.path.join(a.out, "swap_grid.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
