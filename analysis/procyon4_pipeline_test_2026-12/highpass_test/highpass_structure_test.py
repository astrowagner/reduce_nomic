"""Reduce frames with each run's winning KLIP parameters from 0.70 to 2.50 arcsec, side by side.

The Procyon_4 pipeline test's final image on pyNOMIC's frames shows rings and blobs between 0.70
and 2.50 arcsec (annuli 2 and 3) that the IDL port's image lacks.  The winning KLIP-TPE
configurations there differ between the runs: on pyNOMIC's frames they bin 16 and 33 frames and use
no high-pass filter; on the IDL port's frames they bin 1 and 23 frames and use a 25 px high-pass.
This script reduces each frame set it is given with a plain annular KLIP under several parameter
sets (variants), such as each run's winners and pyNOMIC's winners with the high-pass added, and shows
the results side by side on one color scale, so that what the parameters do and what the frames do
can be told apart.

The reduction follows KLIP-TPE's steps with its winners' parameters for annuli 2 and 3: high-pass
each frame (an unsharp mask, the frame minus its boxcar average), bin consecutive frames, run KLIP
per target frame in each azimuthal sector, high-pass the residual frames again, rotate them to north
up and average them.  It is simpler than KLIP-TPE in four ways: no frame cut, the plain mean in
place of the noise-weighted combination, the annuli without padding at their edges, and the two
chops averaged with equal weight.

Usage
-----
python3 highpass_structure_test.py --set NAME CUBE_A CUBE_B ANGLES_A ANGLES_B [--set ...] --out OUT_DIR
    [--variant PRESET[:hpW] ...] [--half PX] [--reuse DIR ...]

Parameters
----------
--set NAME CUBE_A CUBE_B ANGLES_A ANGLES_B : str
    One frame set: a short name, the chop A and chop B cubes (FITS, shape (n, ny, nx), the star at
    ((nx-1)/2, (ny-1)/2)) and their parallactic angles (FITS, degrees, one per frame, in time order).
    Give it once per frame set; each set is one row of the figure.
--out OUT_DIR : str
    New folder for the outputs; it must not exist.
--variant : str, repeatable, default pynomic_winners, pynomic_winners:hp25, idl_port_winners
    One parameter set per column of the figure: a preset, ``pynomic_winners`` or
    ``idl_port_winners`` (each run's winners of annuli 2 and 3, Table 3 of the short report v5),
    optionally with ``:hpW`` to use a W px high-pass in place of the preset's own (0 for none).
--half : int, default 160
    Half-size of the square cut around the star, in px.  It must reach the outer annulus edge
    (139.66 px) plus half the widest filter; the Procyon_4 frames are finite within 160 px.
--lam-over-d-px : float, default 15.2271
    lambda/D in px (11.1 um, 8.4 m, 0.0179 arcsec/px), for the angle rules.
--pxscale : float, default 0.0179
    Pixel scale in arcsec, for the figure's axes.
--reuse : str list, optional
    Earlier output folders of this script: a set and variant already reduced there is read back
    (its FITS and JSON) instead of reduced again.

Returns
-------
None
    Writes to OUT_DIR: ``<NAME>__<VARIANT>.fits`` and ``.json`` (each final image, the cut's size,
    NaN outside the annuli, and the binned frames per chop and annulus), ``highpass_test.png``
    (rows: frame sets; columns: variants; every image divided by the radial robust sigma of the
    last set's last variant), ``highpass_test_stats.txt`` (per set, variant and annulus: the robust
    sigma, the large-scale sigma left after a 25 px boxcar, their ratio and the binned frames per
    chop) and ``command.txt``.  Prints the statistics.

Notes
-----
Needs numpy, astropy and matplotlib; scipy is not used.  Each frame turns counter-clockwise by its
angle (x right, y up) about the star, which puts north up and east left for the Procyon_4 cubes, as
KLIP-TPE does with its true-north offset at 0.  The temporal bins follow KLIP-TPE's rule: a bin closes
when it holds ``bin`` frames or when its parallactic angle would span more than the rotation that
moves a source half a FWHM (0.514 lambda/D) at the annulus' outer edge.  A target frame's references
are the frames whose angle differs from its own by at least ``angsep`` (lambda/D at the annulus'
middle radius) and at most ``anglemax`` degrees, itself excluded; with fewer than 4 the other frames
all serve.  KL modes are taken from the references without subtracting any mean, as KLIP-TPE's
winners did (``spat_mean`` and ``temp_mean`` off).
"""
import argparse
import os
import sys
import warnings

import numpy as np

#: Winning parameters of annuli 2 and 3 in the Procyon_4 pipeline test (short report v5, Table 3):
#: (inner px, outer px, bin, filter px, angsep lambda/D, anglemax deg, (k chop A, k chop B),
#: (n_ang chop A, n_ang chop B)).
PRESETS = {
    "pynomic_winners": [
        (39.11, 83.80, 16, 0, 0.039936476287383206, 51, (19, 9), (1, 3)),
        (83.80, 139.66, 33, 0, 0.03232236578529604, 42, (20, 15), (6, 7)),
    ],
    "idl_port_winners": [
        (39.11, 83.80, 1, 25, 0.0, 39, (13, 35), (6, 5)),
        (83.80, 139.66, 23, 25, 0.0, 34, (8, 14), (6, 7)),
    ],
}
#: Width of the boxcar whose average counts as large-scale structure in the statistics, px.
LARGE_SCALE_PX = 25


def read_crop(path, half):
    """Read a cube's square cut around the star.

    Parameters
    ----------
    path : str
        FITS cube, shape (n, ny, nx), the star at ((nx-1)/2, (ny-1)/2), with nx and ny even.
    half : int
        Half-size of the cut, in px.

    Returns
    -------
    cube : ndarray, shape (n, 2 half, 2 half)
        The cut, float32, the star at (half - 0.5, half - 0.5).

    Raises
    ------
    ValueError
        If the cube is not 3-D with even sides of at least 2 half.
    """
    from astropy.io import fits
    with fits.open(path, memmap=True) as h:
        d = h[0].data
        if d.ndim != 3 or d.shape[1] % 2 or d.shape[2] % 2 or min(d.shape[1:]) < 2 * half:
            raise ValueError(f"{path}: shape {d.shape} is not (n, ny, nx) with even sides of at least {2 * half}")
        cy, cx = d.shape[1] // 2, d.shape[2] // 2
        return np.array(d[:, cy - half:cy + half, cx - half:cx + half], dtype=np.float32)


def read_angles(path):
    """Read one parallactic angle per frame.

    Parameters
    ----------
    path : str
        FITS file holding n angles, in degrees.

    Returns
    -------
    angles : ndarray, shape (n,)
        The angles, float64.
    """
    from astropy.io import fits
    return np.asarray(fits.getdata(path), dtype=float).ravel()


def box_sum(img, w):
    """Sum each pixel's w by w neighborhood, counting pixels beyond the edges as 0.

    Parameters
    ----------
    img : ndarray, shape (..., ny, nx)
        Images, finite.
    w : int
        Odd width of the box, in px.

    Returns
    -------
    sums : ndarray, shape (..., ny, nx)
        The box sums, float64.
    """
    h = w // 2
    pad = [(0, 0)] * (img.ndim - 2) + [(h + 1, h), (h + 1, h)]
    c = np.pad(np.asarray(img, np.float64), pad).cumsum(-2).cumsum(-1)
    return c[..., w:, w:] - c[..., :-w, w:] - c[..., w:, :-w] + c[..., :-w, :-w]


def highpass(img, width, nan_aware=False):
    """Subtract each image's boxcar average from it, as KLIP-TPE's high-pass does.

    Parameters
    ----------
    img : ndarray, shape (..., ny, nx)
        Images.
    width : int
        Width of the boxcar in px, raised by one when even; 1 or less returns the input.
    nan_aware : bool, default False
        Whether NaN pixels are left out of the average.  False makes the average NaN wherever the
        box holds a NaN (KLIP-TPE's first high-pass spreads a NaN further, along rows and columns,
        so the frames should be finite where it matters); the second high-pass, on the residuals,
        is NaN-aware in both.

    Returns
    -------
    filtered : ndarray, shape (..., ny, nx)
        The filtered images, float32, 0 within ``width // 2`` of the edges and NaN where the
        input is NaN.
    """
    w = int(width)
    if w <= 1:
        return np.asarray(img, np.float32)
    if w % 2 == 0:
        w += 1
    img = np.asarray(img, np.float64)
    fin = np.isfinite(img)
    if nan_aware:
        num, den = box_sum(np.where(fin, img, 0.0), w), box_sum(fin.astype(float), w)
        with np.errstate(invalid="ignore", divide="ignore"):
            sm = np.where(den > 0, num / den, np.nan)
    else:
        sm = box_sum(np.where(fin, img, 0.0), w) / (w * w)
        sm[box_sum((~fin).astype(float), w) > 0] = np.nan
    out = img - sm
    h = w // 2
    out[..., :h, :] = 0.0
    out[..., -h:, :] = 0.0
    out[..., :, :h] = 0.0
    out[..., :, -h:] = 0.0
    out[~fin] = np.nan
    return out.astype(np.float32)


def bin_groups(angles, bin_, dth_max):
    """Number consecutive frames into temporal bins, as KLIP-TPE does.

    Parameters
    ----------
    angles : ndarray, shape (n,)
        Parallactic angles in time order, degrees.
    bin_ : int
        Most frames in a bin.
    dth_max : float
        Widest span of angle in a bin, degrees.

    Returns
    -------
    groups : ndarray of int, shape (n,)
        Each frame's bin, counting from 0.
    """
    grp = np.zeros(angles.size, int)
    g, cnt, amn, amx = 0, 0, 0.0, 0.0
    for i, a in enumerate(angles):
        if cnt == 0:
            amn = amx = a
        else:
            lo, hi = min(amn, a), max(amx, a)
            if cnt >= bin_ or hi - lo > dth_max:
                g, cnt, amn, amx = g + 1, 0, a, a
            else:
                amn, amx = lo, hi
        grp[i] = g
        cnt += 1
    return grp


def rotate_ccw(img, angle):
    """Rotate an image counter-clockwise about its center with bilinear interpolation.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        The image; NaN pixels count as 0 for their neighbors, as in KLIP-TPE.
    angle : float
        Angle, degrees, counter-clockwise with x to the right and y up.

    Returns
    -------
    rotated : ndarray, shape (ny, nx)
        The rotated image, float64, NaN where no finite pixel contributes or the sample falls
        outside the image.
    """
    ny, nx = img.shape
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
    dy, dx = np.mgrid[0:ny, 0:nx].astype(float)
    dy -= cy
    dx -= cx
    a = np.deg2rad(angle)
    xs = cx + np.cos(a) * dx + np.sin(a) * dy
    ys = cy - np.sin(a) * dx + np.cos(a) * dy
    inside = (xs >= 0) & (xs <= nx - 1) & (ys >= 0) & (ys <= ny - 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, nx - 2)
    y0 = np.clip(np.floor(ys).astype(int), 0, ny - 2)
    fx, fy = xs - x0, ys - y0
    fin = np.isfinite(img)
    z = np.where(fin, img, 0.0)
    f = fin.astype(float)

    def interp(v):
        return ((1 - fx) * (1 - fy) * v[y0, x0] + fx * (1 - fy) * v[y0, x0 + 1]
                + (1 - fx) * fy * v[y0 + 1, x0] + fx * fy * v[y0 + 1, x0 + 1])
    out, wt = interp(z), interp(f)
    out[(wt <= 1e-6) | ~inside] = np.nan
    return out


def klip_sector(frames, angles, k, anglemax, angsep_deg):
    """Subtract each frame's KLIP model built from its references, in one sector.

    Parameters
    ----------
    frames : ndarray, shape (n, m)
        The n binned frames' m pixels of the sector.
    angles : ndarray, shape (n,)
        The bins' parallactic angles, degrees.
    k : int
        KL modes, capped at each target's number of references.
    anglemax : float
        Largest angle between a target and a reference, degrees.
    angsep_deg : float
        Smallest angle between a target and a reference, degrees.

    Returns
    -------
    residuals : ndarray, shape (n, m)
        Each frame minus its projection on its references' first KL modes; NaN for a frame with
        fewer than 10 references, unless dropping those would leave fewer than max(10, n/4).
    """
    n = frames.shape[0]
    x = np.nan_to_num(np.asarray(frames, np.float64))
    cov = x @ x.T
    dpa = np.abs(angles[:, None] - angles[None, :])
    allowed = (dpa >= angsep_deg) & (dpa <= anglemax)
    np.fill_diagonal(allowed, False)
    nref = allowed.sum(1)
    few = nref < 10
    if few.any() and (n - few.sum()) < max(10, int(np.ceil(n / 4))):
        few[:] = False
    res = np.full_like(x, np.nan)
    for t in range(n):
        if few[t]:
            continue
        ref = np.flatnonzero(allowed[t]) if nref[t] >= 4 else np.flatnonzero(np.arange(n) != t)
        w, v = np.linalg.eigh(cov[np.ix_(ref, ref)])
        order = np.argsort(w)[::-1][:min(int(k), ref.size)]
        w, v = w[order], v[:, order]
        keep = w > w[0] * 1e-12
        basis = (v[:, keep].T @ x[ref]) / np.sqrt(w[keep])[:, None]
        res[t] = x[t] - (basis @ x[t]) @ basis
    return res


def reduce_set(cubes, angles, zones, lam_over_d_px):
    """Reduce one frame set with one parameter set.

    Parameters
    ----------
    cubes : list of ndarray
        The chops' cuts, each shape (n, s, s), the star at the center.
    angles : list of ndarray
        The chops' parallactic angles, degrees.
    zones : list of tuple
        Per annulus: (inner px, outer px, bin, high-pass width px, angsep lambda/D, anglemax deg, k
        per chop, n_ang per chop), as :data:`PRESETS`.
    lam_over_d_px : float
        lambda/D in px.

    Returns
    -------
    image : ndarray, shape (s, s)
        The final image: in each annulus, the chops' derotated mean residuals averaged; NaN
        outside the annuli.
    nbins : list of list of int
        The binned frames per chop, per annulus.
    """
    s = cubes[0].shape[-1]
    c = (s - 1) / 2.0
    yy, xx = np.mgrid[0:s, 0:s]
    r = np.hypot(xx - c, yy - c)
    az = np.degrees(np.arctan2(yy - c, xx - c)) % 360.0
    image = np.full((s, s), np.nan)
    nbins = []
    filtered = {}
    for (rin, rout, bin_, width, angsep, anglemax, ks, nangs) in zones:
        if width not in filtered:
            filtered[width] = [highpass(cb, width) for cb in cubes]
        zone = (r >= rin) & (r < rout)
        dth = np.degrees(0.5 * 1.028 * lam_over_d_px / max(rout, 1.0))
        rmid = max(rin + (rout - rin) / 2.0, 1.0)
        angsep_deg = angsep * 360.0 * lam_over_d_px / (2 * np.pi * rmid)
        chop_imgs, nb = [], []
        for cube, ang, k, nang in zip(filtered[width], angles, ks, nangs):
            grp = bin_groups(ang, int(bin_), dth)
            ng = grp.max() + 1
            cnt = np.bincount(grp, minlength=ng)
            binned = np.stack([cube[grp == g].mean(0) for g in range(ng)])
            bang = np.bincount(grp, weights=ang, minlength=ng) / cnt
            resid = np.full(binned.shape, np.nan, np.float32)
            for j in range(int(nang)):
                a0, a1 = j * 360.0 / nang, min((j + 1) * 360.0 / nang, 360.0)
                sect = zone & (az >= a0) & (az <= a1)
                resid[:, sect] = klip_sector(binned[:, sect], bang, k, anglemax, angsep_deg)
            resid = highpass(resid, width, nan_aware=True)
            resid[:, ~zone] = np.nan
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)       # pixels no frame covers stay NaN
                chop_imgs.append(np.nanmean(np.stack([rotate_ccw(f, a) for f, a in zip(resid, bang)]), 0))
            nb.append(int(ng))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            img = np.nanmean(np.stack(chop_imgs), 0)
        image[zone] = img[zone]
        nbins.append(nb)
    return image, nbins


def robust_sigma(v):
    """Return 1.4826 times the median absolute deviation of the finite values.

    Parameters
    ----------
    v : array_like
        Values.

    Returns
    -------
    sigma : float
        The robust standard deviation, NaN without finite values.
    """
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) if v.size else float("nan")


def large_scale(image, width=LARGE_SCALE_PX):
    """Return an image's NaN-aware boxcar average, its structure wider than about ``width`` px.

    Parameters
    ----------
    image : ndarray, shape (ny, nx)
        The image, NaN outside its data.
    width : int, default LARGE_SCALE_PX
        Width of the boxcar in px, odd.

    Returns
    -------
    smooth : ndarray, shape (ny, nx)
        The boxcar average over finite pixels, NaN where the image is NaN.
    """
    fin = np.isfinite(image)
    num, den = box_sum(np.where(fin, image, 0.0), width), box_sum(fin.astype(float), width)
    with np.errstate(invalid="ignore", divide="ignore"):
        sm = np.where(den > 0, num / den, np.nan)
    sm[~fin] = np.nan
    return sm


def radial_sigma(image, step=2.0):
    """Return the robust sigma of an image in rings around its center, per pixel.

    Parameters
    ----------
    image : ndarray, shape (s, s)
        The image, the star at the center.
    step : float, default 2.0
        Width of the rings, px.

    Returns
    -------
    sigma : ndarray, shape (s, s)
        Each pixel's ring's robust sigma, NaN where a ring has no finite pixel.
    """
    s = image.shape[0]
    c = (s - 1) / 2.0
    yy, xx = np.mgrid[0:s, 0:s]
    ring = (np.hypot(xx - c, yy - c) / step).astype(int)
    sig = np.full(ring.max() + 1, np.nan)
    for i in range(sig.size):
        sig[i] = robust_sigma(image[ring == i])
    return sig[ring]


def plot(images, names, labels, path, pxscale, edges):
    """Draw the images side by side on one color scale.

    Parameters
    ----------
    images : dict
        (set name, variant label) to final image.
    names : list of str
        The sets, one row each.
    labels : list of str
        The variants' labels, one column each.
    path : str
        PNG to write.
    pxscale : float
        Arcsec per px.
    edges : list of float
        Annulus edges to mark, px.

    Returns
    -------
    None
        Writes ``path``.  Every image is divided by the radial robust sigma of the last set's last
        variant, so that equal colors mean equal residuals in every panel.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ref = radial_sigma(images[(names[-1], labels[-1])])
    s = ref.shape[0]
    ext = np.array([-1, 1, -1, 1]) * (s / 2.0) * pxscale
    fig, axes = plt.subplots(len(names), len(labels), figsize=(3.0 * len(labels) + 0.9, 3.05 * len(names) + 0.3),
                             squeeze=False, constrained_layout=True)
    im = None
    for i, nm in enumerate(names):
        for j, lab in enumerate(labels):
            ax = axes[i][j]
            with np.errstate(invalid="ignore", divide="ignore"):
                im = ax.imshow(images[(nm, lab)] / ref, origin="lower", extent=ext, cmap="inferno", vmin=-3, vmax=6)
            for e in edges:
                ax.add_patch(plt.Circle((0, 0), e * pxscale, fill=False, ls=":", lw=0.8, color="w"))
            ax.set_title(f"{nm} Frames\n{lab}", fontsize=8.5)
            ax.set_xlabel("Offset (arcsec)", fontsize=8)
            ax.set_ylabel("Offset (arcsec)", fontsize=8)
            ax.tick_params(labelsize=7, direction="out")
            for sp in ax.spines.values():
                sp.set_visible(True)
    cb = fig.colorbar(im, ax=axes, shrink=0.8)
    cb.set_label(f"Image / Radial Sigma ({names[-1]} Frames, {labels[-1]})", fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parse_variant(spec):
    """Read a variant: a preset, optionally with a high-pass width.

    Parameters
    ----------
    spec : str
        ``PRESET`` or ``PRESET:hpW``, such as ``pynomic_winners:hp25``.

    Returns
    -------
    zones : list of tuple
        The preset's annuli, as :data:`PRESETS`, with the filter replaced when ``:hpW`` is given.
    label : str
        The variant's title in the figure.

    Raises
    ------
    ValueError
        If the preset is unknown or the width is not an integer.
    """
    name, _, hp = spec.partition(":")
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; known: {', '.join(sorted(PRESETS))}")
    zones = PRESETS[name]
    who = "pyNOMIC's Winners" if name == "pynomic_winners" else "IDL Port's Winners"
    if not hp:
        return zones, who
    if not hp.startswith("hp") or not hp[2:].isdigit():
        raise ValueError(f"{spec!r}: write the high-pass as :hpW, such as :hp25")
    w = int(hp[2:])
    zones = [z[:3] + (w,) + z[4:] for z in zones]
    return zones, who + (", No High-Pass" if w <= 1 else f", {w} px High-Pass")


def main(argv=None):
    """Run the test; see the module docstring.

    Parameters
    ----------
    argv : list of str, optional
        The command line; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Writes the outputs listed in the module docstring.
    """
    import json
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", nargs=5, action="append", required=True,
                    metavar=("NAME", "CUBE_A", "CUBE_B", "ANGLES_A", "ANGLES_B"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", action="append", default=None)
    ap.add_argument("--half", type=int, default=160)
    ap.add_argument("--lam-over-d-px", type=float, default=15.2271)
    ap.add_argument("--pxscale", type=float, default=0.0179)
    ap.add_argument("--reuse", nargs="+", default=[])
    a = ap.parse_args(argv)
    specs = a.variant or ["pynomic_winners", "pynomic_winners:hp25", "idl_port_winners"]
    try:
        variants = [(spec,) + parse_variant(spec) for spec in specs]
    except ValueError as exc:
        ap.error(str(exc))
    outer = max(z[1] for _, zones, _ in variants for z in zones)
    widest = max(z[3] for _, zones, _ in variants for z in zones)
    if a.half < outer + widest // 2 + 1:
        ap.error("--half must reach the outer annulus edge plus half the widest filter")
    if os.path.exists(a.out):
        ap.error(f"{a.out} exists")
    os.makedirs(a.out)
    with open(os.path.join(a.out, "command.txt"), "w") as f:
        f.write(" ".join([os.path.basename(sys.argv[0])] + list(argv if argv is not None else sys.argv[1:])) + "\n")
    from astropy.io import fits
    images, lines = {}, [f"# rows: set, variant, annulus, robust sigma, large-scale sigma (after a "
                         f"{LARGE_SCALE_PX} px boxcar), their ratio, binned frames per chop (A, B)"]
    names = []
    for name, ca, cb, aa, ab in a.set:
        names.append(name)
        cubes = angs = None
        for spec, zones, label in variants:
            stem = f"{name}__{spec.replace(':', '_')}"
            found = [d for d in a.reuse if os.path.exists(os.path.join(d, stem + ".fits"))]
            if found:
                img = fits.getdata(os.path.join(found[0], stem + ".fits")).astype(float)
                with open(os.path.join(found[0], stem + ".json")) as f:
                    nbins = json.load(f)["bins"]
            else:
                if cubes is None:
                    cubes = [read_crop(ca, a.half), read_crop(cb, a.half)]
                    angs = [read_angles(aa), read_angles(ab)]
                    for cube, ang, path in zip(cubes, angs, (ca, cb)):
                        if cube.shape[0] != ang.size:
                            ap.error(f"{path}: {cube.shape[0]} frames but {ang.size} angles")
                        bad = int((~np.isfinite(cube)).sum())
                        if bad:
                            print(f"warning: {path}: {bad} NaN pixels within the {2 * a.half} px cut; the "
                                  f"first high-pass spreads them", flush=True)
                img, nbins = reduce_set(cubes, angs, zones, a.lam_over_d_px)
            images[(name, label)] = img
            fits.writeto(os.path.join(a.out, stem + ".fits"), img.astype(np.float32))
            with open(os.path.join(a.out, stem + ".json"), "w") as f:
                json.dump({"set": name, "variant": spec, "label": label, "zones": [list(z[:6]) + [list(z[6]), list(z[7])]
                                                                                   for z in zones], "bins": nbins}, f)
            s = img.shape[0]
            c = (s - 1) / 2.0
            yy, xx = np.mgrid[0:s, 0:s]
            r = np.hypot(xx - c, yy - c)
            sm = large_scale(img)
            for (rin, rout, *_), nb in zip(zones, nbins):
                z = (r >= rin) & (r < rout)
                sig, big = robust_sigma(img[z]), robust_sigma(sm[z])
                lines.append(f"{name:10s} {spec:22s} {rin:6.2f}-{rout:6.2f} px  sigma {sig:.4e}  large-scale "
                             f"{big:.4e}  ratio {big / sig:.3f}  bins {nb[0]}, {nb[1]}")
                print(lines[-1], flush=True)
    with open(os.path.join(a.out, "highpass_test_stats.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    plot(images, names, [label for _, _, label in variants], os.path.join(a.out, "highpass_test.png"), a.pxscale,
         sorted({e for _, zones, _ in variants for z in zones for e in z[:2]}))


if __name__ == "__main__":
    main()
