"""Draw a figure that shows why the same KLIP leaves rings on pyNOMIC's frames and not on the IDL port's.

Annulus 3 (1.5-2.5"), the IDL port run's winners on both frame sets, as in the swap test, rebuilt with
klip-tpe's reducer (``ring_tools``).  One row per frame set:

1. the static pattern KLIP is given: the mean over bins of chop A's prepared frames (cut, high-passed and
   binned), in the detector frame;
2. the bin-to-bin change: the middle bin minus that mean, on the same scale (each row's scale is
   3 times its bin-to-bin noise);
3. the combined image as run (no mean subtracted before the KL modes are formed);
4. the combined image with the references' mean frame subtracted first (``temp_mean``), on the same
   scale as 3 (both smoothed with a Gaussian of 1 FWHM for display);
5. the azimuthal mean of 3 and 4 (unsmoothed) against separation: the rings.

Usage
-----
python3 explain_rings_figure.py INPUT_DIR RUN_IDL OUT_DIR [--check-dir DIR]

Parameters
----------
INPUT_DIR : str
    Folder of ``cut_inputs.py``'s 430 px cuts.
RUN_IDL : str
    Folder holding the IDL port run's ``run_setup.json`` and ``final_results.json``.
OUT_DIR : str
    New folder for the outputs; it must not exist.
--check-dir : str, default None
    ``mean_settings_test.py``'s ``images`` folder; each combined image is compared with its
    ``<frames>_frames__idl_winners__a3__{none,temp}__clean.fits`` there.

Returns
-------
None
    Writes to OUT_DIR ``explain_rings.png`` (13 x 5.4 in, 400 dpi), ``numbers.txt`` (per frame set: the
    static pattern's rms and its azimuthal part's rms, the bin-to-bin noise rms and the bins, in the KLIP
    zone of chop A, units of the stellar peak; the ring rms of images 3 and 4; and, with
    ``--check-dir``, the largest difference from the saved images) and ``command.txt``.  Prints
    ``numbers.txt``.

Notes
-----
The static and noise measures are ``ring_source_test.chop_measures``'s.  The ring rms is the rms of the
azimuthal mean in 1 px rings over the annulus less 1 px at each edge, as in ``mean_settings_test.py``.
"""
import os
import sys

import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ring_tools as rt  # noqa: E402
from ring_source_test import chop_measures  # noqa: E402

#: Annulus shown, counted from 0.
IA = 2
#: Chop whose prepared frames are shown.
CHOP = "left_A"
#: FWHM of the display smoothing, px (1 lambda/D at 11 um).
FWHM_PX = 15.65
#: Plate scale, arcsec per px.
PXSCALE = 0.0179
#: Row labels.
ROWS = {"idl": "IDL Port Frames", "pyn": "pyNOMIC Frames"}


def ring_rms(img, r_in, r_out):
    """Return the rms of an image's azimuthal mean over an annulus less 1 px at each edge.

    Parameters
    ----------
    img : ndarray, shape (n, n)
        The image, the star at its center.
    r_in, r_out : float
        The annulus, px.

    Returns
    -------
    rms : float
        Root mean square of the azimuthal mean in 1 px rings over ``r_in + 1`` to ``r_out - 1`` px.
    """
    c = ((img.shape[1] - 1) / 2.0, (img.shape[0] - 1) / 2.0)
    rr, p = rt.radial_profile(img, c, r_out + 1.0)
    core = (rr > r_in + 1.0) & (rr < r_out - 1.0)
    return float(np.sqrt(np.nanmean(p[core] ** 2)))


def smooth_in_mask(img, fwhm=FWHM_PX):
    """Smooth an image with a Gaussian where it is finite, renormalizing at the edges.

    Parameters
    ----------
    img : ndarray, shape (ny, nx)
        The image, NaN outside its data.
    fwhm : float, default FWHM_PX
        Gaussian FWHM, px.

    Returns
    -------
    out : ndarray, shape (ny, nx)
        The smoothed image, NaN where ``img`` is.
    """
    from scipy import ndimage
    ok = np.isfinite(img)
    s = fwhm / 2.3548
    num = ndimage.gaussian_filter(np.where(ok, img, 0.0), s)
    den = ndimage.gaussian_filter(ok.astype(float), s)
    out = num / np.where(den > 0, den, np.nan)
    return np.where(ok, out, np.nan)


def compute(in_dir, run_idl, check_dir=None):
    """Reduce annulus 3 of both frame sets with the IDL port's winners and collect what the figure shows.

    Parameters
    ----------
    in_dir : str
        Folder of the 430 px cuts.
    run_idl : str
        The IDL port run's folder.
    check_dir : str or None, default None
        Folder of the saved images to compare with.

    Returns
    -------
    data : dict of str to dict
        Keyed by frame set ("idl", "pyn"): ``static`` and ``change`` (ndarray, shape (my, mx), the static
        pattern and the middle bin minus it, NaN outside the KLIP zone), ``zone`` (inner radius, outer
        radius and center in the crop's pixels), ``measures`` (``chop_measures``'s dict), ``none`` and
        ``temp`` (ndarray, shape (430, 430), the combined images), ``ring_none`` and ``ring_temp`` (their
        ring rms) and ``check`` (the largest absolute difference from the saved images, or NaN).
        Also ``"edges"``: the annulus' inner and outer radius, px.
    """
    setup, final = rt.load_run(run_idl)
    edges = setup["config"]["ann_edges"]
    r_in, r_out = float(edges[IA]), float(edges[IA + 1])
    data = {"edges": (r_in, r_out)}
    for f in ("idl", "pyn"):
        red = rt.make_run_reducer(rt.load_frame_set(in_dir, f), setup)
        rt.install_capture(red)
        out = {}
        for vname, mods in (("none", None), ("temp", {"temp_mean": True})):
            tag = f"explain__{f}__a{IA + 1}__{vname}"
            cfg = rt.request_config(rt.final_config(final, IA), setup, IA, mods)
            ev = red.reduce_config(cfg, None, False, tag)
            out[vname] = np.asarray(ev.image, float)
            if vname == "none":
                cap = rt.CAPTURE[(f"{tag}_{CHOP}", CHOP)]
                b = np.asarray(cap["bcube"], float)
                zi, zo, zc = cap["zone"]
                yy, xx = np.mgrid[0:b.shape[1], 0:b.shape[2]]
                rz = np.hypot(xx - zc[0], yy - zc[1])
                inzone = (rz >= zi) & (rz < zo)
                S = np.nanmean(b, axis=0)
                out["static"] = np.where(inzone, S, np.nan)
                out["change"] = np.where(inzone, b[b.shape[0] // 2] - S, np.nan)
                out["zone"] = (zi, zo, zc)
                out["measures"] = chop_measures(cap)
        out["ring_none"] = ring_rms(out["none"], r_in, r_out)
        out["ring_temp"] = ring_rms(out["temp"], r_in, r_out)
        chk = float("nan")
        if check_dir:
            d = []
            for vname in ("none", "temp"):
                ref = fits.getdata(os.path.join(check_dir, f"{f}_frames__idl_winners__a{IA + 1}__{vname}__clean.fits"))
                diff = np.abs(out[vname] - np.asarray(ref, float))
                d.append(float(np.nanmax(diff)))
            chk = max(d)
        out["check"] = chk
        data[f] = out
    return data


def set_style():
    """Set the figure's text sizes, ticks, legend frame and saving.

    Returns
    -------
    None
        Updates ``matplotlib.pyplot.rcParams``.
    """
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "xtick.direction": "out",
                         "ytick.direction": "out", "axes.titlelocation": "left", "legend.frameon": False,
                         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})


def draw(data):
    """Draw the figure.

    Parameters
    ----------
    data : dict
        ``compute``'s output.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure, 13 x 5.4 in.
    """
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    r_in, r_out = data["edges"]
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("0.82")
    fig = plt.figure(figsize=(13.0, 5.4))
    gs = gridspec.GridSpec(2, 9, figure=fig, width_ratios=[1, 1, 0.05, 0.30, 1, 1, 0.05, 0.42, 1.3],
                           wspace=0.08, hspace=0.18, left=0.07, right=0.95, top=0.86, bottom=0.11)
    half = int(np.ceil(r_out + 4))
    sm = {f: {v: smooth_in_mask(data[f][v]) for v in ("none", "temp")} for f in ("idl", "pyn")}
    robust = [1.4826 * np.nanmedian(np.abs(sm[f][v] - np.nanmedian(sm[f][v]))) for f in ("idl", "pyn")
              for v in ("none", "temp")]
    vfin = 3.0 * float(np.median(robust)) * 1e6
    titles = ["1. Static Pattern", "2. Bin-to-Bin Change", "3. KLIP, As Run",
              "4. KLIP, Mean Removed", "5. Rings (Azimuthal Mean)"]
    for i, f in enumerate(("idl", "pyn")):
        d = data[f]
        zi, zo, zc = d["zone"]
        cx, cy = int(round(zc[0])), int(round(zc[1]))
        vr = 3.0 * d["measures"]["noise"] * 1e6
        for j, key in enumerate(("static", "change")):
            ax = fig.add_subplot(gs[i, j])
            img = d[key][cy - half:cy + half + 1, cx - half:cx + half + 1] * 1e6
            im = ax.imshow(img, origin="lower", cmap=cmap, vmin=-vr, vmax=vr, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(titles[j])
            rms = d["measures"]["static"] if key == "static" else d["measures"]["noise"]
            lab = "Static RMS" if key == "static" else "Bin-to-Bin RMS"
            ax.text(0.03, 0.03, f"{lab} {rms * 1e6:.0f}", transform=ax.transAxes, fontsize=9, color="white",
                    va="bottom", bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.6))
            if j == 0:
                ax.set_ylabel(ROWS[f], fontsize=10)
        cax = fig.add_subplot(gs[i, 2])
        cb = fig.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=8)
        cb.set_label("1e-6 of Peak", fontsize=9)
        c = ((data[f]["none"].shape[1] - 1) / 2.0, (data[f]["none"].shape[0] - 1) / 2.0)
        ci = int(round(c[0] + 0.5))
        for j, v in enumerate(("none", "temp")):
            ax = fig.add_subplot(gs[i, 4 + j])
            img = sm[f][v][ci - half:ci + half, ci - half:ci + half] * 1e6
            im2 = ax.imshow(img, origin="lower", cmap=cmap, vmin=-vfin, vmax=vfin, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(titles[2 + j])
            rr = d["ring_none"] if v == "none" else d["ring_temp"]
            ax.text(0.03, 0.03, f"Ring RMS {rr * 1e6:.2f}", transform=ax.transAxes, fontsize=9, color="white",
                    va="bottom", bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.6))
        ax = fig.add_subplot(gs[i, 8])
        for v, lab, ls in (("none", "As Run", "-"), ("temp", "Mean Removed First", "--")):
            rr, p = rt.radial_profile(data[f][v], c, r_out + 1.0)
            sel = (rr > r_in + 1.0) & (rr < r_out - 1.0)
            ax.plot(rr[sel] * PXSCALE, p[sel] * 1e6, ls, color="0.15" if v == "none" else "#bc3754", lw=1.4,
                    label=lab)
        ax.axhline(0.0, color="0.6", lw=0.6)
        ax.set_ylim(-14, 14)
        ax.set_xlim(r_in * PXSCALE, r_out * PXSCALE)
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.set_ylabel("Azimuthal Mean (1e-6 of Peak)")
        if i == 0:
            ax.set_title(titles[4])
            ax.legend(loc="upper right")
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Separation (arcsec)")
    cax = fig.add_subplot(gs[:, 6])
    cb = fig.colorbar(im2, cax=cax)
    cb.ax.tick_params(labelsize=8)
    cb.set_label("1e-6 of Peak (Smoothed)", fontsize=9)
    fig.suptitle("Same KLIP, Same Parameters (IDL Port Winners, 1.5–2.5″): Rings Only on pyNOMIC's Frames",
                 x=0.07, ha="left", fontsize=10, fontweight="bold")
    return fig


def numbers_text(data):
    """Format the measured numbers.

    Parameters
    ----------
    data : dict
        ``compute``'s output.

    Returns
    -------
    text : str
        The numbers, one frame set per block.
    """
    r_in, r_out = data["edges"]
    lines = [f"# annulus {IA + 1} ({r_in:.2f}-{r_out:.2f} px), IDL port winners, chop {CHOP[-1]}; units of the "
             f"stellar peak"]
    for f in ("idl", "pyn"):
        m, d = data[f]["measures"], data[f]
        lines.append(f"{ROWS[f]}: bins {m['bins']}, static rms {m['static']:.3e} (azimuthal part "
                     f"{m['static_ring']:.3e}), bin-to-bin rms {m['noise']:.3e}, static/noise "
                     f"{m['static'] / m['noise']:.2f}, ratio noise^2/(bins static^2) {m['ratio']:.4f}, "
                     f"share of the static ring part left {m['left']:.3f}")
        lines.append(f"  ring rms as run {d['ring_none']:.3e}, mean removed first {d['ring_temp']:.3e}; "
                     f"largest difference from the saved images {d['check']:.2e}")
    return "\n".join(lines) + "\n"


def main(argv):
    """Compute, draw and write the outputs; see the module docstring.

    Parameters
    ----------
    argv : list of str
        The command line without the program name.

    Returns
    -------
    None
        Writes the files listed in the module docstring.
    """
    check = None
    if "--check-dir" in argv:
        k = argv.index("--check-dir")
        check = argv[k + 1]
        argv = argv[:k] + argv[k + 2:]
    if len(argv) != 3:
        sys.exit(__doc__.split("Parameters")[0])
    in_dir, run_idl, out = argv
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = compute(in_dir, run_idl, check)
    os.makedirs(out)
    with open(os.path.join(out, "command.txt"), "w") as fo:
        fo.write("python3 explain_rings_figure.py " + " ".join(sys.argv[1:]) + "\n")
    text = numbers_text(data)
    with open(os.path.join(out, "numbers.txt"), "w") as fo:
        fo.write(text)
    print(text, end="")
    set_style()
    fig = draw(data)
    fig.savefig(os.path.join(out, "explain_rings.png"))
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1:])
