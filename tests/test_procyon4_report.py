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
