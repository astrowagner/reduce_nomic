"""Tests for the Procyon_4 pipeline test's report scripts.

The scripts are in ``analysis/procyon4_pipeline_test_2026-12/report/``: the final-curve reader
and figures (``plot_final_curves.py``, ``plot_report_v2_figures.py``,
``plot_manuscript_figures.py``), the report builders (``make_report.py``, ``make_report_v2.py``,
``make_manuscript.py``, ``make_short_report.py``), the winning-parameter reader
(``winning_parameters.py``) and the number checks (``check_manuscript_numbers.py``), on
synthetic curves and runs.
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
    v["PARAM_ROWS"], v["PARAM_NOTE"] = msr.param_rows(str(params_csv(tmp_path)))
    tex = mm.fill(msr.TEX, v)
    for word in ("\\author", "\\cite", "\\bibliography", "Discussion", "Wagner", "Vijayakumar", "\\email"):
        assert word not in tex
    abstract = tex[tex.index("\\begin{abstract}"):tex.index("\\end{abstract}")]
    assert len(abstract.split()) < 90
    assert "commit abc1234" in tex and "IDL port" in tex


#: A synthetic run's two winners: annulus to (0-based index, kind, search winner's index, kept
#: partitions, per-partition parameters).  Annulus 1 is a validation trial that replaced the
#: search's winner and keeps chop B alone; annulus 2 keeps both chops, chop A at the no-cut values.
WINNERS = {
    1: (9, "validation", 4, ["left_B"],
        {"left_A": dict(bin=1, n_ang=2, filter=25, angsep=0.0, anglemax=79, corr_thresh=0.5, noise_max=1.2,
                        coronoise_max=1.1, k_klip=1),
         "left_B": dict(bin=1, n_ang=1, filter=25, angsep=0.0, anglemax=79, corr_thresh=0.0752679123,
                        noise_max=1.874661, coronoise_max=2.583342, k_klip=35)}),
    2: (2, "winner", 2, ["left_A", "left_B"],
        {"left_A": dict(bin=16, n_ang=1, filter=0, angsep=0.03993651, anglemax=51, corr_thresh=0.0,
                        noise_max=3.0, coronoise_max=3.0, k_klip=19),
         "left_B": dict(bin=16, n_ang=3, filter=0, angsep=0.03993651, anglemax=51, corr_thresh=0.8618091,
                        noise_max=1.191932, coronoise_max=3.0, k_klip=9)}),
}

PARAM_ORDER = ("k_klip", "bin", "n_ang", "filter", "angsep", "anglemax", "corr_thresh", "noise_max",
               "coronoise_max")
#: The synthetic run's annulus edges, pixels.
EDGES = [0.0, 39.11, 83.8]


def write_run(run_dir, winners=WINNERS):
    """Write a small finished KLIP-TPE run with the files ``winning_parameters.py`` reads.

    Parameters
    ----------
    run_dir : pathlib.Path
        New run folder.
    winners : dict, default WINNERS
        Annulus to (index, kind, search winner's index, kept partitions, per-partition
        parameters), as :data:`WINNERS`.

    Returns
    -------
    None
        Writes ``final_grid/winners.txt``, ``final_grid/election.json``, ``results.jsonl`` (the
        annulus-2 winner logged twice, as a resumed run logs it), ``klip_stitched_params.txt``,
        each winner's ``annulusNN/evalNNNN_setup.txt`` and ``run_setup.txt``, in klip-tpe's
        layouts, with the annulus edges of :data:`EDGES`.
    """
    import json
    (run_dir / "final_grid").mkdir(parents=True)
    lines = ["# klip_tpe final-image grid winners -- 2026-12-12T23:00:58\n", "# run: %s\n" % run_dir]
    elect, recs = {}, []
    for a, (idx, kind, start, sel, per) in winners.items():
        lines.append("%d   %s  %d    # run %s\n" % (a, run_dir, idx, kind))
        cfg = {"params": dict(per[sel[0]]), "per_partition": per, "selected": sel}
        elect[str(a)] = {"start": {"run": "run", "kind": "winner", "eval_index": start, "config": cfg},
                         "winner": {"run": "run", "kind": kind, "eval_index": idx, "config": cfg},
                         "changed": idx != start, "tile_px": [EDGES[a - 1], EDGES[a]]}
        rec = {"annulus": a - 1, "index": idx, "phase": "tpe", "config": cfg,
               "k_used": {p: per[p]["k_klip"] for p in sel}, "score": 1.0}
        recs += [rec] * (2 if a == 2 else 1)
        recs.append({"annulus": a - 1, "index": idx + 100, "phase": "tpe", "config": cfg, "k_used": {}, "score": 0.5})
        d = run_dir / ("annulus%02d" % a)
        d.mkdir()
        setup = ["# KLIP-TPE step setup -- 2026-12-11T14:48:09  (klip_tpe 0.1.0)\n", "phase         : eval\n",
                 "annulus       : %d\n" % a, "step          : %d\n" % (idx + 1), "k_klip        : 18\n",
                 "inrad/outrad  : %.1f / %.1f px\n" % (EDGES[a - 1], EDGES[a]),
                 "nights        : %s\n" % ",".join(sel), "per-partition k*: x\n",
                 "# injected sources:  rho_arcsec   PA_deg     contrast\n", "       0.420      308.63     5.000E-04\n",
                 "# PER-PARTITION block\n", "   partition" + "".join("%15s" % k for k in PARAM_ORDER) + "\n"]
        setup += ["%12s" % p + "".join("%15.4g" % per[p][k] for k in PARAM_ORDER) + "\n" for p in sel]
        (d / ("eval%04d_setup.txt" % (idx + 1))).write_text("".join(setup))
    (run_dir / "final_grid" / "winners.txt").write_text("".join(lines))
    (run_dir / "final_grid" / "election.json").write_text(json.dumps({"annuli": elect}))
    (run_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    top = [" ann  inner_px  outer_px       k      bin    n_ang   filter     angsep   anglemax       corr      noise"
           "       coro   best_SNR  valid    contrast  partitions\n"]
    blk = [" ann   partition" + "".join("%15s" % k for k in PARAM_ORDER) + "\n"]
    for a, (idx, kind, start, sel, per) in winners.items():
        p0 = per[sel[0]]
        top.append("%4d %9.2f %9.2f %7.6g %8.6g %8.6g %8.6g %10.6g %10.6g %10.6g %10.6g %10.6g %10.3f %6d %11.3E  %s\n"
                   % (a, EDGES[a - 1], EDGES[a], p0["k_klip"], p0["bin"], p0["n_ang"], p0["filter"], p0["angsep"], p0["anglemax"],
                      p0["corr_thresh"], p0["noise_max"], p0["coronoise_max"], 10.0, 1, 5e-4, ",".join(sel)))
        blk += ["%4d %11s" % (a, p) + "".join("%15.6g" % per[p][k] for k in PARAM_ORDER) + "\n" for p in sel]
    (run_dir / "klip_stitched_params.txt").write_text(
        "# Per-annulus optimal parameters used for klip_stitched.fits\n# klip_tpe 0.1.0\n" + "".join(top)
        + "\n# per-partition blocks (one row per annulus x selected partition)\n" + "".join(blk))
    bounds = {"corr_thresh": (0.0, 1.0), "noise_max": (0.3, 3.0), "coronoise_max": (0.3, 3.0)}
    rs = ["ann_edges          : %s\n" % EDGES, "# searched parameters  (name: [lo, hi]  kind  grid/choices)\n"]
    rs += ["  %s_%s: [%.3f, %.3f]  float\n" % (k, p, lo, hi) for p in ("left_A", "left_B")
           for k, (lo, hi) in bounds.items()]
    (run_dir / "run_setup.txt").write_text("".join(rs))


def test_winning_parameters_reads_a_run_and_checks_every_record(tmp_path):
    """The winners come out once per annulus and chop, every record agreeing, trials counted from 1."""
    import winning_parameters as wp
    write_run(tmp_path / "run")
    rows, report, problems = wp.run_winners("idl_port", str(tmp_path / "run"))
    assert problems == 0 and report[-1].startswith("  annulus 2")
    by = {(r["annulus"], r["chop"]): r for r in rows}
    a1b, a1a = by[(1, "B")], by[(1, "A")]
    assert (a1b["trial"], a1b["kind"], a1b["search_trial"], a1b["changed"]) == (10, "validation", 5, 1)
    assert a1b["kept"] == 1 and a1b["k_klip"] == 35 and a1b["no_cut"] == 0
    assert a1a["kept"] == 0 and a1a["no_cut"] == ""
    assert by[(2, "A")]["no_cut"] == 1 and by[(2, "B")]["no_cut"] == 0 and by[(2, "A")]["records"] == 2
    assert by[(2, "B")]["angsep"] == 0.03993651 and by[(2, "B")]["changed"] == 0
    assert (a1b["inner_px"], a1b["outer_px"], by[(2, "A")]["inner_px"], by[(2, "A")]["outer_px"]) == (0.0, 39.11, 39.11, 83.8)


def test_winning_parameters_flags_a_disagreement_and_refuses_to_overwrite(tmp_path):
    """A record that disagrees is reported and fails the run; an existing CSV is never overwritten."""
    import winning_parameters as wp
    write_run(tmp_path / "run")
    p = tmp_path / "run" / "klip_stitched_params.txt"
    t = p.read_text().splitlines()
    i = next(j for j, l in enumerate(t) if l.split()[:2] == ["1", "left_B"])
    t[i] = t[i].replace("             35", "             36", 1)
    p.write_text("\n".join(t) + "\n")
    rows, report, problems = wp.run_winners("idl_port", str(tmp_path / "run"))
    assert problems == 1 and any("klip_stitched_params.txt 36" in l for l in report)
    out = tmp_path / "w.csv"
    with pytest.raises(SystemExit) as e:
        wp.main([str(out), "idl_port=%s" % (tmp_path / "run")])
    assert e.value.code == 1 and out.exists() and (tmp_path / "w_check.txt").exists()
    with pytest.raises(SystemExit) as e:
        wp.main([str(out), "idl_port=%s" % (tmp_path / "run")])
    assert "refusing to overwrite" in str(e.value.code)


def test_printed_match_allows_half_a_unit_of_the_last_digit():
    """Rounded text agrees with the full value within half a unit of its last printed digit, no further."""
    import winning_parameters as wp
    assert wp.printed_match(0.0752679123, "0.07527") and wp.printed_match(0.0752679123, "0.0752679")
    assert wp.printed_match(5e-4, "5.000E-04") and wp.printed_match(35, "35")
    assert not wp.printed_match(35, "36") and not wp.printed_match(0.0752679123, "0.07528")


def params_csv(tmp_path):
    """Write ``winning_parameters.py``'s CSV for two synthetic runs labeled as the report's.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Folder for the two runs and the CSV.

    Returns
    -------
    pathlib.Path
        The CSV, for two runs that both hold :data:`WINNERS`.
    """
    import winning_parameters as wp
    for label in ("idl_port", "pynomic"):
        write_run(tmp_path / label)
    out = tmp_path / "params.csv"
    with pytest.raises(SystemExit) as e:
        wp.main([str(out), "idl_port=%s" % (tmp_path / "idl_port"), "pynomic=%s" % (tmp_path / "pynomic")])
    assert e.value.code == 0
    return out


def test_parameters_table_follows_the_csv_and_reads_back(tmp_path):
    """The table's rows say what the CSV holds, and the checker reads them back and catches a change."""
    import check_manuscript_numbers as cmn
    import make_short_report as msr
    rows, note = msr.param_rows(str(params_csv(tmp_path)))
    lines = rows.splitlines()
    assert len(lines) == 4
    assert lines[0] == ("1 & 0--39.11 & IDL port & 10\\tablenotemark{a} & B & 1 & 25 & 0 & 79 & -- / 35 & "
                        "-- / 1 & -- & 0.08, 1.87, 2.58 \\\\")
    assert lines[2].startswith("2 & 39.11--83.80 & IDL port & 3 & A, B & 16")
    assert lines[3] == (" &  & pyNOMIC & 3 & A, B & 16 & none & 0.04 & 51 & 19 / 9 & 1 / 3 & none & "
                        "0.86, 1.19, 3.00 \\\\")
    assert note == ("A validation trial that the final grid chose over the search's winner, trial 5 in the IDL "
                    "port's annulus~1 and 5 in pyNOMIC's annulus~1.")
    tex = "\\label{tab:params}\n\\startdata\n" + rows + "\n\\enddata\n"
    n, bad = cmn.check_params(tex, str(tmp_path / "params.csv"))
    assert n == 4 and bad == []
    n, bad = cmn.check_params(tex.replace("0.08, 1.87", "0.09, 1.87", 1), str(tmp_path / "params.csv"))
    assert len(bad) == 1 and "frame cut B" in bad[0]
    n, bad = cmn.check_params(tex.replace("39.11--83.80", "39.11--83.90", 1), str(tmp_path / "params.csv"))
    assert len(bad) == 2 and all("radii" in b for b in bad)
    assert "0.86" in cmn.param_numbers(str(tmp_path / "params.csv"))


def test_parameter_formats():
    """No high-pass reads none, angsep 0 reads 0, thresholds take two decimals."""
    import make_short_report as msr
    assert msr.fmt_param("filter", "0") == "none" and msr.fmt_param("filter", 1) == "none"
    assert msr.fmt_param("filter", "25") == "25" and msr.fmt_param("angsep", "0.0") == "0"
    assert msr.fmt_param("angsep", 0.10593845) == "0.11" and msr.fmt_param("noise_max", "3.0") == "3.00"
    assert msr.fmt_param("anglemax", "79") == "79" and msr.fmt_param("k_klip", 35) == "35"
    assert msr.fmt_radius("0.0") == "0" and msr.fmt_radius(83.8) == "83.80" and msr.fmt_radius("307.26") == "307.26"


def test_winning_parameters_checks_the_annulus_radii(tmp_path):
    """An annulus edge that one record gives differently is reported."""
    import winning_parameters as wp
    write_run(tmp_path / "run")
    p = tmp_path / "run" / "annulus02" / "eval0003_setup.txt"
    p.write_text(p.read_text().replace("39.1 / 83.8 px", "39.1 / 85.0 px"))
    rows, report, problems = wp.run_winners("idl_port", str(tmp_path / "run"))
    assert problems == 1 and any("eval0003_setup.txt radii" in l for l in report)
