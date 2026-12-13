"""Tests for the Procyon_4 pipeline test's report scripts.

The scripts are ``analysis/procyon4_pipeline_test_2026-12/report/plot_final_curves.py``
(the final-curve reader and Figure 1) and ``make_report.py`` (the PDF).
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(HERE, "..", "analysis", "procyon4_pipeline_test_2026-12", "report")
sys.path.insert(0, REPORT)

import plot_final_curves as pfc  # noqa: E402

#: The 25 separations of the Procyon_4 final curves, arcsec.
SEPS = [0.35, 0.583, 0.833, 1.1, 1.367] + [round(1.6 + 0.2 * i, 3) for i in range(20)]

CURVE_HEAD = ("# Final-image injection-recovery SNR=5 contrast curve (median over position angle)\n"
              "# klip_tpe 0.1.0 -- 2026-12-12T23:03:53\n"
              "# separation_arcsec   contrast_snr5\n")


def write_curve(path, seps, contrasts, settled):
    """Write a small ``contrast_curve.txt`` in klip-tpe's layout.

    Parameters
    ----------
    path : pathlib.Path
        File to write.
    seps : list of float
        Separations, arcsec.
    contrasts : list of float
        5-sigma contrast at each separation.
    settled : list of int
        Settled position angles at each separation; tested equals settled and
        12 are laid out.

    Returns
    -------
    None
        Writes ``path``, with a per-sample section after the counts that the
        reader must not take for the curve.
    """
    lines = [CURVE_HEAD]
    lines += ["  %8.3f     %.4E\n" % (s, c) for s, c in zip(seps, contrasts)]
    lines.append("# position angles per separation: settled, tested and laid out (the rest excluded)\n")
    lines.append("# sep_arcsec   n_settled   n_tested   n_laid_out\n")
    lines += ["#  %7.3f       %3d        %3d          12\n" % (s, n, n) for s, n in zip(seps, settled)]
    lines.append("# seam, annulus 1: inner - (edge of the stitch), outer 0.38 (seam)\n")
    lines.append("# per-sample 5*contrast/SNR points (validation injections):\n")
    lines.append("#   sep(\")    5sig_contrast_sample   annulus\n")
    lines.append("     0.420     2.0094E-04     1\n")
    path.write_text("".join(lines))


def test_read_final_curve_takes_the_first_section_and_the_counts(tmp_path):
    """The reader keeps the curve and the settled counts, and skips later sections."""
    p = tmp_path / "contrast_curve.txt"
    write_curve(p, [0.35, 0.583, 4.0], [2.6502e-4, 1.0105e-4, 3.995e-5], [12, 12, 9])
    curve, settled = pfc.read_final_curve(str(p))
    assert curve.shape == (3, 2)
    assert np.allclose(curve[:, 0], [0.35, 0.583, 4.0])
    assert np.allclose(curve[:, 1], [2.6502e-4, 1.0105e-4, 3.995e-5])
    assert settled == {0.35: (12, 12, 12), 0.583: (12, 12, 12), 4.0: (9, 9, 12)}


def test_figure_and_report_build_and_refuse_to_overwrite(tmp_path):
    """Figure 1 and the PDF build from two synthetic curves; neither overwrites a file."""
    pytest.importorskip("matplotlib")
    pytest.importorskip("reportlab")
    pypdf = pytest.importorskip("pypdf")
    import make_report

    seps = np.array(SEPS)
    ours = 1e-4 * seps ** -1.0 + 3e-5
    pyn = ours * np.where(seps < 1.5, 1.4, 0.9)
    settled = [12] * 15 + [11, 10, 10, 9, 8, 8, 7, 7, 7, 7]
    po, pp = tmp_path / "ours.txt", tmp_path / "pynomic.txt"
    write_curve(po, seps, ours, settled)
    write_curve(pp, seps, pyn, settled)
    png, pdf = tmp_path / "fig.png", tmp_path / "report.pdf"
    pfc.main([str(po), str(pp), str(png)])
    assert png.stat().st_size > 10000
    with pytest.raises(FileExistsError):
        pfc.draw(seps, ours, pyn, str(png))
    n = make_report.build(str(po), str(pp), str(png), str(pdf))
    assert n >= 4
    assert len(pypdf.PdfReader(str(pdf)).pages) == n
    text = "".join(page.extract_text() for page in pypdf.PdfReader(str(pdf)).pages)
    assert "Appendix A" in text and "1.40" in text and "0.90" in text
    with pytest.raises(FileExistsError):
        make_report.build(str(po), str(pp), str(png), str(pdf))


def write_fits(path, data, cards):
    """Write a 2-D float32 FITS image with extra header cards, for the reader's tests.

    Parameters
    ----------
    path : pathlib.Path
        File to write.
    data : ndarray, shape (ny, nx)
        Image.
    cards : list of tuple
        Extra (keyword, value) cards; strings are quoted.

    Returns
    -------
    None
        Writes ``path``.
    """
    def card(k, v):
        v = "'%s'" % v if isinstance(v, str) else str(v)
        return ("%-8s= %20s" % (k, v)).ljust(80)
    head = [card("SIMPLE", "T"), card("BITPIX", -32), card("NAXIS", 2), card("NAXIS1", data.shape[1]),
            card("NAXIS2", data.shape[0])] + [card(k, v) for k, v in cards] + ["END".ljust(80)]
    h = "".join(head).encode("ascii")
    h += b" " * (-len(h) % 2880)
    d = data.astype(">f4").tobytes()
    d += b"\0" * (-len(d) % 2880)
    path.write_bytes(h + d)


def test_read_fits_and_injected_sources(tmp_path):
    """The FITS reader returns the image and the header; the sources come back in order."""
    import plot_report_v2_figures as prf
    data = np.arange(20, dtype=float).reshape(4, 5)
    p = tmp_path / "inj.fits"
    write_fits(p, data, [("INJNSRC", 2), ("INJRHO1", 0.42), ("INJPA1", 64.7), ("INJCON1", 5e-4),
                         ("INJRHO2", 1.1), ("INJPA2", 128.5), ("INJCON2", 1.68e-4), ("IMGTYPE", "test")])
    kv, img = prf.read_fits(str(p))
    assert img.shape == (4, 5) and np.array_equal(img, data)
    assert kv["IMGTYPE"] == "test"
    rho, pa, con = prf.injected_sources(kv)
    assert np.allclose(rho, [0.42, 1.1]) and np.allclose(pa, [64.7, 128.5]) and np.allclose(con, [5e-4, 1.68e-4])


def test_radial_sigma_is_flat_for_white_noise():
    """The radial robust σ of unit white noise is about 1 at every radius with data."""
    import plot_report_v2_figures as prf
    rng = np.random.default_rng(3)
    img = rng.normal(size=(201, 201))
    sig = prf.radial_sigma(img, 100.0, 100.0)
    yy, xx = np.indices(img.shape)
    r = np.hypot(xx - 100, yy - 100)
    assert abs(np.median(sig[(r > 20) & (r < 90)]) - 1.0) < 0.05


def test_extract_trials_names_the_chops():
    """Partition names map to A, B or AB."""
    import extract_trials
    assert extract_trials.chops(("left_A", "left_B")) == "AB"
    assert extract_trials.chops(("left_B",)) == "B"
    assert extract_trials.chops(()) == ""


def test_report_v2_builds_and_refuses_to_overwrite(tmp_path):
    """Version 2 of the report builds from two synthetic curves and four small figures."""
    pytest.importorskip("reportlab")
    pypdf = pytest.importorskip("pypdf")
    from PIL import Image
    import make_report_v2

    seps = np.array(SEPS)
    ours = 1e-4 * seps ** -1.0 + 3e-5
    pyn = ours * np.where(seps < 1.5, 1.4, 0.9)
    settled = [12] * 15 + [11, 10, 10, 9, 8, 8, 7, 7, 7, 7]
    po, pp = tmp_path / "ours.txt", tmp_path / "pynomic.txt"
    write_curve(po, seps, ours, settled)
    write_curve(pp, seps, pyn, settled)
    figs = []
    for k, (w, h) in enumerate(((1950, 1060), (2350, 1830), (2490, 1080), (2290, 1270))):
        f = tmp_path / ("fig%d.png" % k)
        Image.new("RGB", (w, h), (200, 200 - 20 * k, 255)).save(f, dpi=(300, 300) if k == 0 else (400, 400))
        figs.append(str(f))
    pdf = tmp_path / "report_v2.pdf"
    n = make_report_v2.build(str(po), str(pp), *figs, str(pdf))
    assert n >= 3 and len(pypdf.PdfReader(str(pdf)).pages) == n
    text = "".join(page.extract_text() for page in pypdf.PdfReader(str(pdf)).pages)
    assert "Key Results" in text and "Figure 4." in text and "Table A2." in text
    with pytest.raises(FileExistsError):
        make_report_v2.build(str(po), str(pp), *figs, str(pdf))


def add_chunk(png_bytes, ctype, payload, after_ihdr=False):
    """Insert an ancillary chunk into a PNG file's bytes, for the image-hash tests.

    Parameters
    ----------
    png_bytes : bytes
        A whole PNG file.
    ctype : bytes
        The 4-byte chunk type, such as b"caBX".
    payload : bytes
        The chunk's data.
    after_ihdr : bool, default False
        Insert right after IHDR; otherwise just before IEND.

    Returns
    -------
    bytes
        The PNG with the chunk added, its CRC set.
    """
    import struct
    import zlib
    chunk = struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", zlib.crc32(ctype + payload) & 0xFFFFFFFF)
    if after_ihdr:
        cut = 8 + 12 + struct.unpack(">I", png_bytes[8:12])[0]
    else:
        cut = png_bytes.rindex(b"IEND") - 4
    return png_bytes[:cut] + chunk + png_bytes[cut:]


def test_png_image_sha_ignores_added_chunks(tmp_path):
    """An added chunk changes the file hash but not the image hash; other pixels change both."""
    from PIL import Image
    import png_image_sha
    rng = np.random.default_rng(5)
    a = rng.integers(0, 255, size=(40, 60, 4), dtype=np.uint8)
    pa = tmp_path / "a.png"
    Image.fromarray(a).save(pa)
    raw = pa.read_bytes()
    pb, pc = tmp_path / "b.png", tmp_path / "c.png"
    pb.write_bytes(add_chunk(raw, b"caBX", b"provenance record"))
    pc.write_bytes(add_chunk(raw, b"tEXt", b"Comment\x00copied", after_ihdr=True))
    a2 = a.copy()
    a2[3, 7, 0] ^= 1
    pd_ = tmp_path / "d.png"
    Image.fromarray(a2).save(pd_)
    fa, ia, ta = png_image_sha.image_sha(str(pa))
    fb, ib, tb = png_image_sha.image_sha(str(pb))
    fc, ic, _ = png_image_sha.image_sha(str(pc))
    fd, idd, _ = png_image_sha.image_sha(str(pd_))
    assert fb != fa and fc != fa and ib == ia and ic == ia
    assert idd != ia
    assert "caBX" in tb and "caBX" not in ta
    assert np.array_equal(np.asarray(Image.open(pb)), a)
    assert png_image_sha.runs(["IHDR", "IDAT", "IDAT", "IDAT", "IEND"]) == "IHDR IDATx3 IEND"


def test_manuscript_values_follow_the_curves(tmp_path):
    """The manuscript's curve numbers and Table 3 come from the two curves, and its parser reads Table 3 back."""
    import check_manuscript_numbers as cmn
    import make_manuscript as mm
    seps = np.array(SEPS)
    idl = 1e-4 * seps ** -1.0 + 3e-5
    pyn = idl * np.where(seps < 1.5, np.where(seps < 0.5, 1.02, 1.6), 0.9)
    settled = [12] * 14 + [11, 10, 10, 9, 8, 8, 7, 7, 7, 7, 6]  # as in the real curves
    pi, pp = tmp_path / "idl.txt", tmp_path / "pyn.txt"
    write_curve(pi, seps, idl, settled)
    write_curve(pp, seps, pyn, settled)
    c_idl, st = pfc.read_final_curve(str(pi))
    c_pyn, _ = pfc.read_final_curve(str(pp))
    v = mm.values(c_idl, c_pyn, st)
    assert v["MED_IN"] == "1.60" and v["MED_OUT"] == "0.90" and v["PCT_OUT"] == "10"
    assert v["N_IN"] == "five" and v["N_OUT"] == "20" and v["N_BELOW"] == "20"
    assert v["R0"] == "1.02" and v["SEP0"] == "0\\farcs35"
    assert v["NPA_IN"] == "12" and v["NPA_SEP"] == "3\\farcs2" and (v["NPA_LO"], v["NPA_HI"]) == ("6", "11")
    rows = cmn.table3_rows(v["ROWS"])
    assert sorted(rows) == sorted(round(s, 3) for s in SEPS)
    ann, a, b, r, n = rows[0.35]
    assert ann == 1 and n == 12 and abs(a - idl[0]) < 0.006 * idl[0] and abs(r - 1.02) < 0.006


def test_manuscript_formatting_helpers():
    """Angles, scientific notation, counts and placeholders are written as the text needs."""
    import make_manuscript as mm
    assert mm.arcsec(0.583) == "0\\farcs58" and mm.arcsec(3.2, "%.1f") == "3\\farcs2"
    assert mm.sci_tex(2.6502e-4) == "2.65\\times10^{-4}" and mm.sci_tex(3.9e-5) == "3.90\\times10^{-5}"
    assert mm.count_word(5) == "five" and mm.count_word(20) == "20"
    assert mm.fill("a @@X@@ b", {"X": "1"}) == "a 1 b"
    with pytest.raises(ValueError):
        mm.fill("a @@X@@ @@Y@@", {"X": "1"})


def test_manuscript_figure_keeps_the_column_width(tmp_path):
    """A column figure is saved at exactly the AASTeX column width, 3.35 in."""
    pypdf = pytest.importorskip("pypdf")
    import plot_manuscript_figures as pmf
    plt = pmf.setup_style()
    seps = np.array(SEPS)
    idl = 1e-4 * seps ** -1.0 + 3e-5
    fig = pmf.draw_curves(seps, idl, idl * 0.95)
    out = tmp_path / "fig2.pdf"
    fig.savefig(out)
    plt.close(fig)
    box = pypdf.PdfReader(str(out)).pages[0].mediabox
    assert abs(float(box.width) / 72 - pmf.COLUMN_W) < 0.01 and abs(float(box.height) / 72 - 3.75) < 0.01


def test_short_report_text_has_no_names_or_discussion(tmp_path):
    """The short report's text fills completely and carries no names, citations or discussion."""
    import make_manuscript as mm
    import make_short_report as msr
    seps = np.array(SEPS)
    idl = 1e-4 * seps ** -1.0 + 3e-5
    settled = [12] * 14 + [11, 10, 10, 9, 8, 8, 7, 7, 7, 7, 6]
    pi, pp = tmp_path / "idl.txt", tmp_path / "pyn.txt"
    write_curve(pi, seps, idl, settled)
    write_curve(pp, seps, idl * np.where(seps < 1.5, 1.4, 0.9), settled)
    c_idl, st = pfc.read_final_curve(str(pi))
    c_pyn, _ = pfc.read_final_curve(str(pp))
    v = mm.values(c_idl, c_pyn, st)
    v["COMMIT"] = " at commit abc1234"
    tex = mm.fill(msr.TEX, v)
    for word in ("\\author", "\\cite", "\\bibliography", "Discussion", "Wagner", "Vijayakumar", "\\email"):
        assert word not in tex
    abstract = tex[tex.index("\\begin{abstract}"):tex.index("\\end{abstract}")]
    assert len(abstract.split()) < 90
    assert "commit abc1234" in tex and "IDL port" in tex
