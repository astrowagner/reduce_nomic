"""Build version 2 of the Procyon_4 pipeline-test report: figures first, little text.

Kevin asked on Dec 13, 2026 for a report that is "more figure heavy and less text
heavy", with the four-panel image of the clean and injected final stitches front
and center. Version 2 has four figures (the final stitches of both runs, the
final contrast curves, the run time per annulus, and what the searches learned
about chop A and temporal binning), a few lines each of results, set-up, caveats
and next steps, and the tables in an appendix. Version 1 (``make_report.py``)
stays as it was.

Usage
-----
python3 make_report_v2.py OURS_CURVE PYNOMIC_CURVE FIG_STITCHES FIG_CURVES FIG_TIME FIG_CHOPS OUT_PDF

Parameters
----------
OURS_CURVE : str
    Final ``contrast_curve.txt`` of the run on the reduce_nomic frames.
PYNOMIC_CURVE : str
    Final ``contrast_curve.txt`` of the run on pyNOMIC's frames.
FIG_STITCHES : str
    Figure 1, the clean and injected final stitches and their S/N maps.
FIG_CURVES : str
    Figure 2, the final contrast curves and their ratio (``plot_final_curves.py``).
FIG_TIME : str
    Figure 3, the search time and median reduction time per annulus.
FIG_CHOPS : str
    Figure 4, annulus 1's scores by chops used and annulus 2's warm-up scores by bin.
OUT_PDF : str
    Path of the report to write; it must not exist.

Returns
-------
None
    Writes OUT_PDF [only if absent] and prints its page count.

Notes
-----
Each figure is placed at the width its own dpi gives. The numbers typed into the
captions come from the recorded analysis cells that drew the figures (the residual
ratios of the clean stitches, the injected contrasts' ratios) and from the sources
listed in ``make_report.py``; the curve medians are computed here from the two curve
files.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_report as mr  # noqa: E402
from plot_final_curves import EDGES, read_final_curve  # noqa: E402

import numpy as np  # noqa: E402

TITLE = "Procyon_4 Pipeline Test"
SUBTITLE = "KLIP-TPE on pyNOMIC and reduce_nomic Frames of the Same NOMIC Night"
META = ("LBTI/NOMIC, Procyon, night folder Procyon_20211220 · klip-tpe e9123c2 · "
        "report dated December 13, 2026 (version 2)")


def figure(path, caption, st, max_w):
    """Make a figure block: the image at its own size and its caption, kept together.

    Parameters
    ----------
    path : str
        PNG file with its dpi in its metadata (400 if absent).
    caption : str
        Caption in reportlab markup.
    st : dict
        Styles from ``make_report.styles``.
    max_w : float
        Largest width allowed, points.

    Returns
    -------
    reportlab.platypus.KeepTogether
        The image and its caption.
    """
    from PIL import Image as PILImage
    from reportlab.lib.units import inch
    from reportlab.platypus import Image, KeepTogether, Paragraph

    with PILImage.open(path) as im:
        px_w, px_h = im.size
        dpi = (im.info.get("dpi") or (400, 400))[0] or 400
    w = min(px_w / dpi * inch, max_w)
    return KeepTogether([Image(path, width=w, height=w * px_h / px_w), Paragraph(caption, st["caption"])])


def build(ours_curve, pynomic_curve, fig_stitches, fig_curves, fig_time, fig_chops, out_pdf):
    """Write the report.

    Parameters
    ----------
    ours_curve, pynomic_curve : str
        The two runs' final ``contrast_curve.txt``.
    fig_stitches, fig_curves, fig_time, fig_chops : str
        Figures 1 to 4.
    out_pdf : str
        Path of the PDF to write; it must not exist.

    Returns
    -------
    int
        The number of pages written [the PDF is written to ``out_pdf``].
    """
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.units import inch
    from reportlab.platypus import KeepTogether, ListFlowable, ListItem, Paragraph, SimpleDocTemplate

    if os.path.exists(out_pdf):
        raise FileExistsError(out_pdf)
    ours, ours_n = read_final_curve(ours_curve)
    pyn, pyn_n = read_final_curve(pynomic_curve)
    if ours.shape != pyn.shape or not np.array_equal(ours[:, 0], pyn[:, 0]):
        raise ValueError("the two curves do not share their separations")
    sep, c_o, c_p = ours[:, 0], ours[:, 1], pyn[:, 1]
    ratio = c_p / c_o
    med_in, med_out = np.median(ratio[sep < 1.5]), np.median(ratio[sep > 1.5])
    band = [np.median(ratio[(sep >= EDGES[i]) & (sep < EDGES[i + 1])]) for i in range(6)]

    mr.register_fonts()
    st = mr.styles()
    P = lambda text, style="body": Paragraph(text, st[style])  # noqa: E731

    def bullets(items):
        return ListFlowable([ListItem(P(t, "bullet"), leftIndent=13, value="•") for t in items],
                            bulletType="bullet", start="•", leftIndent=13, bulletFontSize=8)

    W = letter[0] - 2 * 0.85 * inch
    story = [P(TITLE, "title"), P(SUBTITLE, "subtitle"), P(META, "meta")]

    story += [P("Key Results", "h1"), bullets([
        "<b>Inside 1.5″ our frames reach deeper:</b> 1.3–2.2× from 0.58″ to 1.37″, and about equal at 0.35″ "
        "(median ratio pyNOMIC / ours %.2f)." % med_in,
        "<b>From 1.5″ out, pyNOMIC's frames are slightly deeper,</b> by a median %.0f %%." % (100 * (1 - med_out)),
        "<b>Our run took 3.07× as long</b> (34.7 h against 11.3 h), mostly in the unbinned searches of annuli 2 and 5.",
        "<b>Our chop A barely works near the star,</b> and pyNOMIC's unbinned frames score low near 1″.",
    ])]

    story.append(figure(fig_stitches,
        "<b>Figure 1.</b> The final stitched images of both runs, clean and with the 28 validation sources injected "
        "(circled). (a) All four images divided by one radial profile, the robust σ of our clean image, so equal "
        "colors mean equal contrast in both runs. pyNOMIC's clean residuals are 1.2–1.7 times ours in every "
        "annulus, most at 0.7–1.5″ (1.72×). (b) klip-tpe's S/N maps, each against its own noise. The injected "
        "contrasts differ by annulus, because each run calibrates its own: pyNOMIC's are 0.94, 1.84, 0.77, 1.02 "
        "and 1.35 times ours in annuli 2–6, and both use 5 × 10<super>−4</super> in annulus 1. North up, east left.",
        st, W))

    story += [P("What Was Compared", "h1"), bullets([
        "<b>Same frames, two pre-processings:</b> the same night, raw frames, 388 temporal bins per chop, frame "
        "rejections and PSF-template bins. Only calibration, chop subtraction, alignment and centering differ: our "
        "reduce_nomic (a Python port of the IDL reduction) against Vivek Vijayakumar's pyNOMIC.",
        "<b>Same KLIP-TPE search:</b> klip-tpe e9123c2, six annuli out to 5.5″, chops A and B as partitions, and "
        "10,000 / 10,000 / 5,000 / 2,500 / 2,500 / 2,500 trials.",
        "<b>Run together:</b> both runs at once on patrick, each with 46 CPU threads and its own GPU.",
        "<b>One remaining input difference:</b> coadd lengths in chop B (about 2 % of frames; our chop B has 2.6 % "
        "more exposure). Table 1 lists the two input sets.",
    ])]

    story.append(figure(fig_curves,
        "<b>Figure 2.</b> (a) Final 5σ contrast from each run's injection-recovery grid on its stitched image, the "
        "median over 6–12 position angles per separation. (b) The ratio pyNOMIC / ours; above 1 our frames reach "
        "deeper. Median ratio by annulus: %s. The final grids re-elected annulus 1 on our frames (trial 9647 over "
        "8445, +0.48 ± 0.09 S/N on held-out points) and annuli 3 and 6 on pyNOMIC's. Appendix Table A1 lists every "
        "separation." % ", ".join("%.2f" % b for b in band),
        st, W))

    story.append(figure(fig_time,
        "<b>Figure 3.</b> Where the run time went. (a) Search hours per annulus; above each bar, the bin of the "
        "search's winner. A trial at bin <i>b</i> reduces about 388 / <i>b</i> frames per chop. (b) Median "
        "reduction time per trial. The final grids added 4.2 h (ours) and 1.0 h (pyNOMIC). In annulus 2 the "
        "unbinned search paid off; in annulus 5 it did not (Figure 2).",
        st, W))

    story.append(figure(fig_chops,
        "<b>Figure 4.</b> What the searches learned about the frames. (a) Annulus 1's trials by the chops their "
        "reduction used (boxes 25–75 %, whiskers 5–95 %, triangles the best trial). Our chop A never scored above "
        "1.6 alone, against 7.0 for pyNOMIC's; the search sampled the groups unevenly, so compare the best trials "
        "more than the medians. (b) Annulus 2's random warm-up trials, drawn the same way in both runs: pyNOMIC's "
        "frames score low unbinned and catch up with heavy binning, which points to frame-to-frame noise or jitter "
        "that averaging suppresses.",
        st, W))

    story.append(KeepTogether([
        P("<b>Table 1.</b> The two input sets.", "caption"),
        mr.table([
            ["", "reduce_nomic (ours)", "pyNOMIC"],
            ["Frames kept, chop A / chop B", "37,975 / 37,953", "the same frames (37,952 in chop B)"],
            ["Bins per chop", "388", "388"],
            ["Bins in the PSF template, chop A / chop B", "317 / 347", "317 / 347 (our selection)"],
            ["PSF FWHM, chop A / chop B", "16.19 / 16.02 px", "16.06 / 15.89 px (0.992× ours)"],
            ["Exposure of the kept frames, chop A / chop B", "6,255.6 / 6,414.0 s", "6,256.7 / 6,252.9 s"],
            ["Raw frames per coadd", "1 to 11, following the chop state", "always 2"],
        ], [0.36 * W, 0.30 * W, 0.34 * W], st)]))

    story += [P("Caveats", "h1"), bullets([
        "One night and one search per run: the search-to-search scatter was not measured, so a 10–20 % difference "
        "at one separation may not be significant.",
        "Each final curve uses its own run's winners, so the curves mix the data with the searches' outcomes.",
        "Trial scores compare across the runs only where the injected contrasts agree: annuli 1, 2 and 5.",
    ])]
    story += [P("Next Steps", "h1"), bullets([
        "Look directly at the two input cubes: our chop A near the star, and pyNOMIC's frame-to-frame noise near 1″.",
        "Decide whether to equalize the coadd lengths in chop B (this would change our side too).",
        "Repeat both searches with another seed to measure the scatter.",
    ])]
    story += [P("Provenance", "h1"), P(
        "Runs on patrick: <font name='DejaVuSansMono'>Procyon_20211220/klip_tpe/run_pipeline_test</font> (ours) and "
        "<font name='DejaVuSansMono'>Procyon_20211220_pyNOMIC_sameframes/klip_tpe/run_pipeline_test</font> "
        "(pyNOMIC). Figures and tables come from reduce_nomic "
        "<font name='DejaVuSansMono'>analysis/procyon4_pipeline_test_2026-12/</font> (report/, "
        "compare_final_curves.py, compare_annulus.py, trial_costs.py). The final curves were cross-checked by an "
        "independent reading of both curve files.", "note")]

    # Appendix
    rows = [["Separation (″)", "Annulus", "Ours", "pyNOMIC", "Ratio pyNOMIC / ours", "Positions"]]
    for s_, a_, b_, r_ in zip(sep, c_o, c_p, ratio):
        ann = int(np.searchsorted(EDGES, s_, side="right"))
        n_o, n_p = ours_n.get(round(s_, 3), (None,))[0], pyn_n.get(round(s_, 3), (None,))[0]
        pos = "%d" % n_o if n_o == n_p else "%s / %s" % (n_o, n_p)
        rows.append(["%.3f" % s_, "%d" % ann, mr.sci(a_), mr.sci(b_), "%.2f" % r_, pos])
    story += [KeepTogether([
        P("Appendix", "h1"),
        P("<b>Table A1.</b> The final curves: 5σ contrast of each final image's injection-recovery grid, the median "
          "over the settled position angles (last column; the same in both runs).", "caption"),
        mr.table(rows, [0.15 * W, 0.11 * W, 0.20 * W, 0.20 * W, 0.20 * W, 0.12 * W], st, align_right_from=0)])]
    e5 = " × 10<super>−5</super>"
    from reportlab.lib.styles import ParagraphStyle
    small = dict(st, cell=ParagraphStyle("cell_small", parent=st["cell"], fontSize=7.3, leading=9.0),
                 cellb=ParagraphStyle("cellb_small", parent=st["cellb"], fontSize=7.3, leading=9.0))
    story.append(KeepTogether([
        P("<b>Table A2.</b> Each annulus' search winner before the final grid: the injection-recovery 5σ contrast at "
          "the annulus' grid separations (ours / pyNOMIC), and the ratio pyNOMIC / ours of the noise-calibrated "
          "curve and of the KLIP-FM check, inside / beyond the separation in brackets. In annulus 1, 9 of pyNOMIC's "
          "12 positions settled.", "caption"),
        mr.table([
            ["Annulus", "Injection-recovery 5σ, ours / pyNOMIC", "Noise-calibrated, ratio", "KLIP-FM, ratio",
             "Better"],
            ["1", "0.35″: 1.89 / 3.14 × 10<super>−4</super>", "0.39 / 0.95 (0.40″)", "0.98 / 0.94", "mixed"],
            ["2", "1.10″: 7.55 / 9.59" + e5, "1.49 / 1.36 (1.1″)", "3.46 / 2.23", "ours"],
            ["3", "1.86″: 4.39 / 3.84; 2.14″: 4.73 / 3.86" + e5, "2.34 / 1.47 (2.0″)", "1.53 / 1.40", "mixed"],
            ["4", "2.86″: 3.08 / 2.86; 3.14″: 3.47 / 2.45" + e5, "0.77 / 0.92 (3.0″)", "0.88 / 0.89",
             "pyNOMIC, 10–30&nbsp;%"],
            ["5", "3.86″: 3.49 / 3.78; 4.14″: 3.36 / 2.64" + e5, "0.99 / 1.02 (4.0″)", "1.01 / 1.02", "even"],
            ["6", "4.86″: 3.75 / 2.93; 5.14″: 3.69 / 3.20" + e5, "0.94 / 0.92 (5.0″)", "0.91 / 0.83",
             "pyNOMIC, 5–20&nbsp;%"],
        ], [0.1 * W, 0.41 * W, 0.18 * W, 0.12 * W, 0.19 * W], small)]))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("DejaVuSans", 7.5)
        canvas.setFillGray(0.4)
        canvas.drawString(0.85 * inch, 0.55 * inch, "%s: pyNOMIC vs. reduce_nomic frames (version 2)" % TITLE)
        canvas.drawRightString(letter[0] - 0.85 * inch, 0.55 * inch, "Page %d" % doc.page)
        canvas.restoreState()

    doc = SimpleDocTemplate(out_pdf, pagesize=letter, leftMargin=0.85 * inch, rightMargin=0.85 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.8 * inch, title="%s: %s" % (TITLE, SUBTITLE),
                            subject="KLIP-TPE on pyNOMIC and reduce_nomic frames of Procyon_20211220 (version 2)",
                            creator="reduce_nomic analysis/procyon4_pipeline_test_2026-12/report/make_report_v2.py")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return doc.page


def main(argv=None):
    """Build the report from the command line.

    Parameters
    ----------
    argv : list of str, optional
        The seven paths of the usage line; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Writes the PDF and prints its page count.
    """
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 7:
        sys.exit(__doc__)
    n = build(*argv)
    print("%s: %d pages" % (argv[6], n))


if __name__ == "__main__":
    main()
