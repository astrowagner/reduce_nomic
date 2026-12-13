"""Build the PDF report of the Procyon_4 pipeline test: pyNOMIC frames vs. reduce_nomic frames.

The report covers the two reductions, the shared KLIP-TPE set-up, the final
contrast curves (Figure 1, Table 2, Appendix A), the annulus-by-annulus
comparison, run time and temporal binning, chop A near the star, caveats, open
questions and provenance. The curve tables are read from the two runs'
``contrast_curve.txt`` files; the other tables hold numbers from the analysis
reports listed in Notes.

Usage
-----
python3 make_report.py OURS_CURVE PYNOMIC_CURVE FIGURE_PNG OUT_PDF

Parameters
----------
OURS_CURVE : str
    Final ``contrast_curve.txt`` of the run on the reduce_nomic frames.
PYNOMIC_CURVE : str
    Final ``contrast_curve.txt`` of the run on pyNOMIC's frames.
FIGURE_PNG : str
    Figure 1, as drawn by ``plot_final_curves.py``; it is placed at the width
    its own dpi gives.
OUT_PDF : str
    Path of the report to write; it must not exist.

Returns
-------
None
    Writes OUT_PDF [only if absent] and prints its page count.

Notes
-----
Sources of the numbers typed into the tables, all on patrick under
``/mnt/RAID64TB/NOMIC/_analysis/procyon4_pipeline_test_2026-12/``:

- Table 1: ``qa_inputs_*`` reports, the same-frames conversion's summary and
  the port's per-frame record (``port_rerun_de3202c``).
- Table 3: ``compare_annulus/compare_annulus0[1-6]_*.txt`` (``compare_annulus.py``).
- Tables 4 and 5: ``trial_costs/trial_costs_*.txt`` (``trial_costs.py``) and
  each run's ``annulus_done.json`` and heartbeat.
- Table 6: annulus 1's ``results.jsonl`` of each run, grouped by the chops a
  trial's reduction used.
- Final-grid changes: each run's log and ``final_grid/election.txt``.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_final_curves import EDGES, read_final_curve  # noqa: E402

import numpy as np  # noqa: E402

TITLE = "Procyon_4 Pipeline Test"
SUBTITLE = "KLIP-TPE on pyNOMIC and reduce_nomic Frames of the Same NOMIC Night"
META = ("LBTI/NOMIC, Procyon, night folder Procyon_20211220 · klip-tpe e9123c2 · "
        "report dated December 13, 2026")

FONT_DIRS = ("/usr/share/fonts/truetype/dejavu",)


def _font_dir():
    """Find a folder holding the DejaVu fonts.

    Returns
    -------
    str
        The first of ``FONT_DIRS`` that holds ``DejaVuSans.ttf``, else
        matplotlib's own font folder.
    """
    for d in FONT_DIRS:
        if os.path.isfile(os.path.join(d, "DejaVuSans.ttf")):
            return d
    import matplotlib
    return os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")


def register_fonts():
    """Register DejaVu Sans and DejaVu Sans Mono with reportlab.

    DejaVu covers the symbols the report uses (σ, ″, ×, ≤, ≥), which
    reportlab's built-in fonts lack.

    Returns
    -------
    None
        Registers the families ``DejaVuSans`` (with bold and oblique) and
        ``DejaVuSansMono``.
    """
    from reportlab.lib.fonts import addMapping
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    d = _font_dir()
    for name, fn in (("DejaVuSans", "DejaVuSans.ttf"), ("DejaVuSans-Bold", "DejaVuSans-Bold.ttf"),
                     ("DejaVuSans-Oblique", "DejaVuSans-Oblique.ttf"),
                     ("DejaVuSans-BoldOblique", "DejaVuSans-BoldOblique.ttf"),
                     ("DejaVuSansMono", "DejaVuSansMono.ttf")):
        pdfmetrics.registerFont(TTFont(name, os.path.join(d, fn)))
    addMapping("DejaVuSans", 0, 0, "DejaVuSans")
    addMapping("DejaVuSans", 1, 0, "DejaVuSans-Bold")
    addMapping("DejaVuSans", 0, 1, "DejaVuSans-Oblique")
    addMapping("DejaVuSans", 1, 1, "DejaVuSans-BoldOblique")


def styles():
    """Make the paragraph styles of the report.

    Returns
    -------
    dict
        Style name to ``ParagraphStyle``: title, subtitle, meta, h1, h2, body,
        bullet, caption, cell, cellb and note.
    """
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle

    base = dict(fontName="DejaVuSans", fontSize=9.3, leading=12.6, textColor=colors.HexColor("#1a1a1a"))
    s = {
        "title": ParagraphStyle("title", fontName="DejaVuSans-Bold", fontSize=18, leading=22, spaceAfter=3),
        "subtitle": ParagraphStyle("subtitle", fontName="DejaVuSans", fontSize=11.5, leading=15, spaceAfter=4),
        "meta": ParagraphStyle("meta", fontName="DejaVuSans", fontSize=8.3, leading=11,
                               textColor=colors.HexColor("#555555"), spaceAfter=10),
        "h1": ParagraphStyle("h1", fontName="DejaVuSans-Bold", fontSize=12.5, leading=16, spaceBefore=11, spaceAfter=4,
                             keepWithNext=1),
        "h2": ParagraphStyle("h2", fontName="DejaVuSans-Bold", fontSize=10.3, leading=13.5, spaceBefore=8, spaceAfter=3,
                             keepWithNext=1),
        "body": ParagraphStyle("body", spaceAfter=5, **base),
        "bullet": ParagraphStyle("bullet", leftIndent=13, bulletIndent=3, spaceAfter=3.5, **base),
        "caption": ParagraphStyle("caption", fontName="DejaVuSans", fontSize=8.2, leading=10.8,
                                  textColor=colors.HexColor("#333333"), spaceBefore=3, spaceAfter=8),
        "cell": ParagraphStyle("cell", fontName="DejaVuSans", fontSize=7.8, leading=9.7),
        "cellb": ParagraphStyle("cellb", fontName="DejaVuSans-Bold", fontSize=7.8, leading=9.7),
        "note": ParagraphStyle("note", fontName="DejaVuSans", fontSize=7.6, leading=9.8,
                               textColor=colors.HexColor("#444444"), spaceAfter=6),
    }
    return s


def table(rows, widths, st, header_rows=1, align_right_from=None):
    """Make a table of wrapped cells with a shaded header.

    Parameters
    ----------
    rows : list of list of str
        Cell texts, in reportlab's paragraph markup; the first ``header_rows``
        rows are the header.
    widths : list of float
        Column widths, points.
    st : dict
        Styles from :func:`styles`.
    header_rows : int, default 1
        Rows drawn bold on a gray background.
    align_right_from : int, optional
        First column whose body cells are right-aligned (numbers); None leaves
        every column left-aligned.

    Returns
    -------
    reportlab.platypus.Table
        The table, which repeats its header on a new page.
    """
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph, Table, TableStyle

    right = ParagraphStyle("cellr", parent=st["cell"], alignment=2)
    right_b = ParagraphStyle("cellbr", parent=st["cellb"], alignment=2)
    data = []
    for i, r in enumerate(rows):
        cells = []
        for j, c in enumerate(r):
            numeric = align_right_from is not None and j >= align_right_from
            if i < header_rows:
                cells.append(Paragraph(c, right_b if numeric else st["cellb"]))
            else:
                cells.append(Paragraph(c, right if numeric else st["cell"]))
        data.append(cells)
    t = Table(data, colWidths=widths, repeatRows=header_rows, hAlign="LEFT", spaceAfter=8)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, header_rows - 1), colors.HexColor("#E9E9E9")),
        ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 0.6, colors.HexColor("#8C8C8C")),
        ("LINEBELOW", (0, header_rows), (-1, -1), 0.3, colors.HexColor("#C8C8C8")),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#8C8C8C")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    return t


def sci(x, digits=3):
    """Format a contrast as ``a.bc × 10^n`` in reportlab markup.

    Parameters
    ----------
    x : float
        A positive number.
    digits : int, default 3
        Significant figures.

    Returns
    -------
    str
        The number, e.g. ``2.65 × 10<super>−4</super>``.
    """
    e = int(np.floor(np.log10(x)))
    m = x / 10 ** e
    if round(m, digits - 1) >= 10:
        m, e = m / 10, e + 1
    return "%.*f × 10<super>−%d</super>" % (digits - 1, m, -e) if e < 0 else "%.*f × 10<super>%d</super>" % (digits - 1, m, e)


def build(ours_curve, pynomic_curve, figure_png, out_pdf):
    """Write the report.

    Parameters
    ----------
    ours_curve : str
        Final ``contrast_curve.txt`` of the run on the reduce_nomic frames.
    pynomic_curve : str
        Final ``contrast_curve.txt`` of the run on pyNOMIC's frames.
    figure_png : str
        Figure 1.
    out_pdf : str
        Path of the PDF to write; it must not exist.

    Returns
    -------
    int
        The number of pages written [the PDF is written to ``out_pdf``].
    """
    from PIL import Image as PILImage
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.units import inch
    from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, Paragraph,
                                    SimpleDocTemplate)

    if os.path.exists(out_pdf):
        raise FileExistsError(out_pdf)
    ours, ours_n = read_final_curve(ours_curve)
    pyn, pyn_n = read_final_curve(pynomic_curve)
    if ours.shape != pyn.shape or not np.array_equal(ours[:, 0], pyn[:, 0]):
        raise ValueError("the two curves do not share their separations")
    sep, c_o, c_p = ours[:, 0], ours[:, 1], pyn[:, 1]
    ratio = c_p / c_o
    med_in, med_out, med_all = np.median(ratio[sep < 1.5]), np.median(ratio[sep > 1.5]), np.median(ratio)

    register_fonts()
    st = styles()
    P = lambda text, style="body": Paragraph(text, st[style])  # noqa: E731

    def bullets(items):
        return ListFlowable([ListItem(P(t, "bullet"), leftIndent=13, value="•") for t in items],
                            bulletType="bullet", start="•", leftIndent=13, bulletFontSize=8)

    W = letter[0] - 2 * 0.85 * inch
    story = [P(TITLE, "title"), P(SUBTITLE, "subtitle"), P(META, "meta")]

    # 1. Summary
    story += [P("1. Summary", "h1"), P(
        "The same KLIP-TPE optimization was run on two reductions of one LBTI/NOMIC night of Procyon: "
        "our Python port of the IDL reduction (<b>reduce_nomic</b>, called <i>ours</i> below) and Vivek "
        "Vijayakumar's <b>pyNOMIC</b>. Both reductions use the same raw frames in the same 388 temporal bins "
        "per chop position, with the same frame rejections and the same bins for the PSF template. What "
        "differs is calibration, chop subtraction, alignment and centering. The two runs shared one machine, "
        "each with half of the CPU and its own GPU.")]
    story.append(bullets([
        "<b>Inside 1.5″ our frames reach deeper.</b> The final 5σ contrast is 1.3–2.2× deeper from 0.58″ "
        "to 1.37″ and about equal at 0.35″; the median ratio pyNOMIC / ours inside 1.5″ is %.2f "
        "(Figure 1)." % med_in,
        "<b>From 1.5″ out, pyNOMIC's frames are slightly deeper,</b> by a median %.0f %%: from 28 %% deeper "
        "at 3.2″ to 13 %% shallower at 4.6″. Over all 25 separations the median ratio is %.2f."
        % (100 * (1 - med_out), med_all),
        "<b>Our run took 3.07× as long</b>, 34.7 h against 11.3 h. Almost all of the difference is in "
        "annuli 2 and 5, where the search on our frames settled on unbinned frames. In annulus 2 that paid "
        "off; in annulus 5 it bought nothing.",
        "<b>Our chop A adds little near the star.</b> In annulus 1 the search on our frames left chop A out "
        "of all of its 100 best trials. On pyNOMIC's frames chop A worked alone and together with chop B.",
        "<b>Unbinned pyNOMIC frames score worse near 1″.</b> Among annulus 2's random warm-up trials, "
        "pyNOMIC's frames trailed ours at bin ≤ 4 (median score 1.16 against 3.19) and nearly caught up at "
        "bin ≥ 10 (2.74 against 3.86). This points to frame-to-frame noise or jitter in pyNOMIC's frames "
        "that averaging suppresses.",
    ]))

    # 2. The two reductions
    story += [P("2. The Two Reductions", "h1"), P(
        "<b>Data.</b> One night of LBTI/NOMIC imaging of Procyon (folder Procyon_20211220), with 81.5° of "
        "field rotation. Our reduction has 38,803 chop A and 38,804 chop B chop-subtracted frames; "
        "pyNOMIC's has 38,804 of each."), P(
        "<b>What each pipeline does.</b> reduce_nomic does the calibration, chop subtraction, alignment and "
        "centering, then a pre-clean, peak scaling, 100-frame median bins and the IDL clean, which selects "
        "the bins for the PSF template. In the pyNOMIC run, pyNOMIC's calibration, chop subtraction, "
        "alignment and centering stand, and every step after centering is the port's own code."), P(
        "<b>Same frames, same bins.</b> pyNOMIC's frames were matched to ours by raw frame number and chop "
        "position: the first raw frame of each coadd matched 77,606 of our 77,607 frames. All 37,975 chop A "
        "frames that our pre-clean kept were found, and 37,952 of 37,953 in chop B; the missing one is the "
        "night's first frame, which pyNOMIC's list lacks. Each of our 388 bins per chop was then built from "
        "the same frames (the median after peak scaling), and our IDL clean's selection built both runs' "
        "PSF templates. Both input sets passed the same checks, with the star within 0.01 px of the array "
        "center and the first and last parallactic angles agreeing within 0.001°.")]
    story.append(KeepTogether([
        P("<b>Table 1.</b> The two input sets.", "caption"),
        table([
            ["", "reduce_nomic (ours)", "pyNOMIC"],
            ["Frames kept, chop A / chop B", "37,975 / 37,953", "the same frames (37,952 in chop B)"],
            ["Bins per chop", "388", "388"],
            ["Bins in the PSF template, chop A / chop B", "317 / 347", "317 / 347 (our selection)"],
            ["PSF FWHM, chop A / chop B", "16.19 / 16.02 px", "16.06 / 15.89 px (0.992× ours)"],
            ["Exposure of the kept frames, chop A / chop B", "6,255.6 / 6,414.0 s", "6,256.7 / 6,252.9 s"],
            ["Raw frames per coadd", "1 to 11, following the chop state", "always 2"],
        ], [0.36 * W, 0.30 * W, 0.34 * W], st)]))
    story.append(P(
        "<b>A difference that remains: coadd length.</b> Every pyNOMIC coadd holds 2 raw frames. Ours follow "
        "the chop state, as the IDL reduction does: a coadd closes when a kept frame arrives in the other "
        "chop state. In chop B, 704 of our kept frames hold 4 or more raw frames, so about 2 % of chop B's "
        "frames do not hold the same raw data in the two sets, and our chop B has 161 s (2.6 %) more "
        "exposure. Chop A agrees within 1.1 s."))

    # 3. Set-up
    story += [P("3. The KLIP-TPE Set-Up", "h1"), bullets([
        "klip-tpe e9123c2, with the same options for both runs.",
        "Six annuli with edges at 0, 0.70, 1.50, 2.50, 3.50, 4.50 and 5.50″ (0.0179″ per pixel), searched "
        "one after another with 10,000, 10,000, 5,000, 2,500, 2,500 and 2,500 trials. The first 5 % of each "
        "annulus' trials are random.",
        "Each trial injects test sources, reduces with KLIP and scores their recovery. Annulus 1 injects at "
        "a fixed contrast of 5 × 10<super>−4</super>; the others calibrate their own injected contrast. Trial "
        "scores therefore compare across the runs only where the two contrasts agree: in annulus 1, and in "
        "annuli 2 and 5, whose contrasts agree within 6 %.",
        "Chop A and chop B are separate partitions, each with its own KLIP parameters. The parameters "
        "<font name='DejaVuSansMono'>bin</font>, <font name='DejaVuSansMono'>filter</font>, "
        "<font name='DejaVuSansMono'>angsep</font> and <font name='DejaVuSansMono'>anglemax</font> are shared "
        "between them.",
        "The best candidates of each annulus are validated on fresh injections. A final grid then re-elects "
        "each annulus' winner on the stitched image and measures the final contrast curve.",
        "Both runs ran at once on one machine, each with 46 CPU threads and its own GPU, starting at "
        "12:37 MST on December 11, 2026.",
    ])]

    # 4. Results
    # The table comes before the figure so that it can fill the page the set-up ends on.
    story += [P("4. Results", "h1"), P("4.1 Final Contrast Curves", "h2"), P(
        "Figure 1 compares the two final curves, and Table 2 gives their ratio by annulus. Inside 1.5″ the "
        "median ratio pyNOMIC / ours over the five separations is %.2f; beyond 1.5″ it is %.2f over 20 "
        "separations. Appendix A lists every separation." % (med_in, med_out))]
    band_rows = [["Annulus", "Separations (″)", "Points", "Median ratio", "Range"]]
    for i in range(6):
        m = (sep >= EDGES[i]) & (sep < EDGES[i + 1])
        r = ratio[m]
        band_rows.append(["%d" % (i + 1), "%.2f–%.2f" % (EDGES[i], EDGES[i + 1]), "%d" % m.sum(),
                          "%.2f" % np.median(r), "%.2f–%.2f" % (r.min(), r.max())])
    band_rows.append(["All", "0.35–5.40", "%d" % len(sep), "%.2f" % med_all,
                      "%.2f–%.2f" % (ratio.min(), ratio.max())])
    story.append(KeepTogether([
        P("<b>Table 2.</b> The ratio pyNOMIC / ours of the final curves, by annulus.", "caption"),
        table(band_rows, [0.14 * W, 0.22 * W, 0.14 * W, 0.20 * W, 0.20 * W], st, align_right_from=2)]))
    with PILImage.open(figure_png) as im:
        px_w, px_h = im.size
        dpi = (im.info.get("dpi") or (400, 400))[0] or 400
    fig_w = min(px_w / dpi * inch, W)
    fig_h = fig_w * px_h / px_w
    story.append(KeepTogether([
        Image(figure_png, width=fig_w, height=fig_h),
        P("<b>Figure 1.</b> (a) Final 5σ contrast of the two runs from the injection-recovery grid on each "
          "run's stitched final image: the median over 12 position angles per separation out to 3.2″, and "
          "over 6–11 beyond, where the grid excluded the rest of its 12 laid-out positions; the same "
          "positions in both runs. Dotted lines mark the annulus edges; the annulus numbers are along the "
          "top. (b) The ratio pyNOMIC / ours: above 1 our frames reach deeper.", "caption")]))
    story.append(P(
        "<b>What the final grids changed.</b> On our frames, annulus 1 took validation trial 9647 over the "
        "search's winner, trial 8445; a held-out check on the curve's grid puts it 0.48 ± 0.09 S/N ahead. "
        "The second sweep changed nothing, and all 258 curve positions settled. On pyNOMIC's frames, "
        "annuli 3 and 6 took other validation trials (4644 over 1991, and 1855 over 843)."))

    story.append(P("4.2 Annulus by Annulus", "h2"))
    story.append(P(
        "Before the final grid, each annulus' own winner was compared three ways: the injection-recovery "
        "5σ contrast at the annulus' grid separations, the noise-calibrated curve and the KLIP-FM "
        "cross-check. The ratios are pyNOMIC / ours, given inside and beyond the separation named."))
    e5 = " × 10<super>−5</super>"
    story.append(KeepTogether([
        P("<b>Table 3.</b> Each annulus' winner, before the final grid.", "caption"),
        table([
            ["Annulus", "Injection-recovery 5σ, ours / pyNOMIC", "Noise-calibrated curve, ratio",
             "KLIP-FM check, ratio", "Better"],
            ["1", "0.35″: 1.89 / 3.14 × 10<super>−4</super> (pyNOMIC: 9 of 12 positions settled, "
                  "1.57 × 10<super>−4</super> for those 9)",
             "0.39 inside 0.40″; 0.95 beyond", "0.98; 0.94", "mixed"],
            ["2", "1.10″: 7.55 / 9.59" + e5, "1.49 inside 1.1″; 1.36 beyond", "3.46; 2.23", "ours"],
            ["3", "1.86″: 4.39 / 3.84; 2.14″: 4.73 / 3.86" + e5, "2.34 inside 2.0″; 1.47 beyond",
             "1.53; 1.40", "mixed"],
            ["4", "2.86″: 3.08 / 2.86; 3.14″: 3.47 / 2.45" + e5, "0.77 inside 3.0″; 0.92 beyond",
             "0.88; 0.89", "pyNOMIC by 10–30&nbsp;%"],
            ["5", "3.86″: 3.49 / 3.78; 4.14″: 3.36 / 2.64" + e5, "0.99 inside 4.0″; 1.02 beyond",
             "1.01; 1.02", "even"],
            ["6", "4.86″: 3.75 / 2.93; 5.14″: 3.69 / 3.20" + e5, "0.94 inside 5.0″; 0.92 beyond",
             "0.91; 0.83", "pyNOMIC by 5–20&nbsp;%"],
        ], [0.09 * W, 0.37 * W, 0.22 * W, 0.14 * W, 0.18 * W], st)]))
    story.append(P(
        "Annulus 3 is mixed because the injection-recovery grid puts pyNOMIC 12–18 % deeper while the "
        "noise-calibrated curve and the KLIP-FM check put ours 1.4–2.3× deeper. On the final image "
        "(Table 2) annulus 3 comes out even."))

    story.append(P("4.3 Run Time and Temporal Binning", "h2"))
    story.append(P(
        "A KLIP reduction's cost grows with the number of frames. The search's "
        "<font name='DejaVuSansMono'>bin</font> parameter averages <i>b</i> consecutive frames first, so a "
        "trial at bin <i>b</i> reduces about 388 / <i>b</i> frames per chop."))
    story.append(KeepTogether([
        P("<b>Table 4.</b> Where the run time went. Search time and median reduction time per annulus, and "
          "the bin of each annulus' search winner.", "caption"),
        table([
            ["Annulus", "Search, ours (h)", "Search, pyNOMIC (h)", "Median reduction, ours (s)",
             "Median reduction, pyNOMIC (s)", "Winner's bin, ours / pyNOMIC"],
            ["1", "2.27", "4.70", "3.6", "12.4", "1 / 1"],
            ["2", "6.74", "0.97", "14.8", "1.0", "1 / 16"],
            ["3", "0.64", "0.79", "2.5", "2.5", "23 / 33"],
            ["4", "0.42", "0.65", "3.9", "3.6", "34 / 29"],
            ["5", "16.90", "0.97", "177", "3.0", "1 / 46"],
            ["6", "1.73", "1.13", "5.1", "3.3", "43 / 28"],
            ["Final grid", "4.24", "1.04", "", "", ""],
            ["Whole run", "34.73", "11.33", "", "", ""],
        ], [0.12 * W, 0.15 * W, 0.17 * W, 0.18 * W, 0.20 * W, 0.18 * W], st, align_right_from=1)]))
    story.append(P(
        "In annulus 2 the search on our frames ran 52 % of its trials at bin 1, and none on pyNOMIC's "
        "frames, which ran 96 % at bin 10 or more. In annulus 5 our search went back to bin 1, with "
        "reductions of about 3 min each; the result there is even (Tables 2 and 3)."))
    story.append(KeepTogether([
        P("<b>Table 5.</b> Annulus 2's random warm-up trials by bin: trials, median score and maximum "
          "score. The warm-up is drawn the same way in both runs, and annulus 2's two injected contrasts "
          "agree within 6 %, so the scores compare.", "caption"),
        table([
            ["Bin", "Ours", "pyNOMIC"],
            ["≤ 4", "36 trials: 3.19, 8.34", "43 trials: 1.16, 5.10"],
            ["≥ 10", "399 trials: 3.86, 9.02", "407 trials: 2.74, 8.63"],
        ], [0.16 * W, 0.30 * W, 0.30 * W], st)]))
    story.append(P(
        "Without binning our frames score far better; with heavy binning the two are close. Averaging "
        "helped pyNOMIC's frames, and the search went there; on ours, keeping every frame paid off at a "
        "cost in time. The samples at bin ≤ 4 are small."))

    # A heading's keepWithNext does not reach into a KeepTogether, so the heading goes inside it.
    story.append(KeepTogether([
        P("4.4 Chop A Near the Star", "h2"),
        P("<b>Table 6.</b> Annulus 1's search trials, grouped by the chops their reduction used: trials, "
          "and the score's median, 90th percentile and maximum.", "caption"),
        table([
            ["Chops used", "Ours", "pyNOMIC"],
            ["Chop A alone", "359 trials: 0.03, 0.81, 1.61", "1,124 trials: 1.54, 3.88, 7.02"],
            ["Chop B alone", "8,549 trials: 5.18, 10.43, 15.32", "1,056 trials: 1.66, 2.78, 6.59"],
            ["Both", "1,092 trials: 0.26, 1.13, 3.49", "7,819 trials: 3.57, 8.40, 12.11"],
            ["The 100 best", "all chop B alone", "all both"],
        ], [0.20 * W, 0.36 * W, 0.36 * W], st)]))
    story.append(P(
        "The searches sampled these groups unevenly, so the medians are not like for like. But our chop A "
        "never scored above 1.6 alone, against 7.0 for pyNOMIC's, and adding it to chop B lowered the "
        "score; our final annulus 1 winner uses chop B alone. Earlier single-night runs on our frames of "
        "nights 3 and 4 also chose chop B alone in annulus 1. From annulus 2 out, both runs' winners used "
        "both chops. Since the frames and bins are the same, the cause lies in a step the pipelines do "
        "differently for chop A: calibration, chop subtraction, alignment or centering."))

    # 5. Caveats
    story += [P("5. Caveats", "h1"), bullets([
        "One night and one search per reduction. TPE searches are stochastic, and the scatter between "
        "repeated searches was not measured here, so differences of 10–20 % at a single separation may not "
        "be significant.",
        "The final curves use each run's own elected winners, so their differences mix the data with the "
        "searches' outcomes.",
        "Validated scores are not compared across the runs in annuli 3, 4 and 6, whose injected contrasts "
        "differ by 30 % or more; contrast limits are compared instead.",
        "The coadd-length difference in chop B (about 2 % of frames, 2.6 % of exposure) remains.",
        "Beyond 3.2″ the final curve rests on 6–11 position angles per separation.",
    ])]

    # 6. Open questions
    story += [P("6. Open Questions and Next Steps", "h1"), bullets([
        "Look directly at the two input cubes: our chop A near the star (frame-to-frame centering, and the "
        "residuals after subtracting the median PSF) and pyNOMIC's frame-to-frame noise near 1″.",
        "Decide whether to equalize the coadd lengths in chop B, which would change our side too.",
        "A repeat of both searches with another seed would show how much of the 10–20 % differences "
        "beyond 1.5″ is search-to-search scatter.",
    ])]

    # 7. Provenance
    story += [P("7. Provenance", "h1"), bullets([
        "Runs on patrick: <font name='DejaVuSansMono'>Procyon_20211220/klip_tpe/run_pipeline_test</font> "
        "(ours) and <font name='DejaVuSansMono'>Procyon_20211220_pyNOMIC_sameframes/klip_tpe/"
        "run_pipeline_test</font> (pyNOMIC), both under /mnt/RAID64TB/NOMIC.",
        "Inputs: reduce_nomic de3202c (per-frame record) and 2a3c969 (same-frames conversion).",
        "Analysis: reduce_nomic <font name='DejaVuSansMono'>analysis/procyon4_pipeline_test_2026-12/</font>: "
        "<font name='DejaVuSansMono'>compare_annulus.py</font>, "
        "<font name='DejaVuSansMono'>trial_costs.py</font> and "
        "<font name='DejaVuSansMono'>compare_final_curves.py</font>, with outputs in "
        "<font name='DejaVuSansMono'>_analysis/procyon4_pipeline_test_2026-12/</font> on patrick. This "
        "report and Figure 1 come from <font name='DejaVuSansMono'>report/make_report.py</font> and "
        "<font name='DejaVuSansMono'>report/plot_final_curves.py</font> there.",
        "Checks: the final curves were cross-checked by an independent reading of both "
        "<font name='DejaVuSansMono'>contrast_curve.txt</font> files, which gave the same ratios. The "
        "annulus comparisons and costs were recomputed from each run's files by the scripts above.",
    ])]

    # Appendix A
    appendix = [P("Appendix A. The Final Curves", "h1")]
    rows = [["Separation (″)", "Annulus", "Ours", "pyNOMIC", "Ratio pyNOMIC / ours", "Positions"]]
    for s_, a_, b_, r_ in zip(sep, c_o, c_p, ratio):
        ann = int(np.searchsorted(EDGES, s_, side="right"))
        n_o, n_p = ours_n.get(round(s_, 3), (None,))[0], pyn_n.get(round(s_, 3), (None,))[0]
        pos = "%d" % n_o if n_o == n_p else "%s / %s" % (n_o, n_p)
        rows.append(["%.3f" % s_, "%d" % ann, sci(a_), sci(b_), "%.2f" % r_, pos])
    appendix.append(P("<b>Table A1.</b> 5σ contrast of the final image's injection-recovery grid, the median "
                      "over the settled position angles (last column; the same in both runs).", "caption"))
    appendix.append(table(rows, [0.15 * W, 0.11 * W, 0.20 * W, 0.20 * W, 0.20 * W, 0.12 * W], st,
                          align_right_from=0))
    # The appendix starts a page only when it does not fit below the provenance.
    story.append(KeepTogether(appendix))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("DejaVuSans", 7.5)
        canvas.setFillGray(0.4)
        canvas.drawString(0.85 * inch, 0.55 * inch, "%s: %s" % (TITLE, "pyNOMIC vs. reduce_nomic frames"))
        canvas.drawRightString(letter[0] - 0.85 * inch, 0.55 * inch, "Page %d" % doc.page)
        canvas.restoreState()

    doc = SimpleDocTemplate(out_pdf, pagesize=letter, leftMargin=0.85 * inch, rightMargin=0.85 * inch,
                            topMargin=0.8 * inch, bottomMargin=0.85 * inch, title="%s: %s" % (TITLE, SUBTITLE),
                            subject="KLIP-TPE on pyNOMIC and reduce_nomic frames of Procyon_20211220",
                            creator="reduce_nomic analysis/procyon4_pipeline_test_2026-12/report/make_report.py")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return doc.page


def main(argv=None):
    """Build the report from the command line.

    Parameters
    ----------
    argv : list of str, optional
        OURS_CURVE, PYNOMIC_CURVE, FIGURE_PNG and OUT_PDF; defaults to
        ``sys.argv[1:]``.

    Returns
    -------
    None
        Writes the PDF and prints its page count.
    """
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 4:
        sys.exit(__doc__)
    n = build(*argv)
    print("%s: %d pages" % (argv[3], n))


if __name__ == "__main__":
    main()
