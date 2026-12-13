"""Tests of compare_final_curves.py (analysis/procyon4_pipeline_test_2026-12/) on two synthetic finished runs."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis", "procyon4_pipeline_test_2026-12"))
import compare_final_curves as cf  # noqa: E402


def make_run(root, name, curve, settled, changed):
    """Write a finished run's final curve and final-grid files in klip-tpe's layout.

    Parameters
    ----------
    root : pathlib.Path
        Folder to hold the run.
    name : str
        The run folder's name.
    curve : list of tuple
        ``(separation, contrast)`` rows of the final curve.
    settled : dict of float to tuple
        ``(n_settled, n_tested, n_laid_out)`` by separation.
    changed : int or None
        The annulus whose winner the election replaced, or None.

    Returns
    -------
    run : str
        The run folder.
    """
    run = root / name
    (run / "final_grid").mkdir(parents=True)
    lines = ["# Final-image injection-recovery SNR=5 contrast curve (one injection per reduction on the stitch)",
             "# klip_tpe 0.1.0 -- 2026-12-11T23:50:07",
             "# the curve is measured on the stitch, so not trimmed at the seams; annulus edges (px) = 0.0, 39.1, 83.8",
             "# injection contrast per annulus = 5.000E-04, 1.591E-04",
             "# separation_arcsec   contrast_snr5"]
    lines += [f"     {s:.3f}     {c:.4E}" for s, c in curve]
    lines += ["# position angles per separation: settled, tested and laid out (the rest excluded)",
              "# sep_arcsec   n_settled   n_tested   n_laid_out"]
    lines += [f"#    {s:.3f}          {a}         {b}           {c}" for s, (a, b, c) in settled.items()]
    lines += ["# seam, annulus 1: inner - (edge of the stitch), outer 0.81 (seam), the curve near each tile edge",
              "# per-sample 5*contrast/SNR points (validation injections):", "#   sep(\")    5sig_contrast_sample   annulus",
              "     0.3500     9.9999E-01     1",
              "# KLIP-FM cross-check 5-sigma contrast (clean forward-model pass)", "# sep_arcsec   contrast_5sig",
              "     0.3000     8.8888E-01"]
    (run / "contrast_curve.txt").write_text("\n".join(lines) + "\n")
    win = ["# klip_tpe final-image grid winners -- 2026-12-11T23:48:47", "# run: x"]
    for a in (1, 2):
        note = "run_pipeline_test validation, changed" if a == changed else "run_pipeline_test winner, the validation's winner"
        win.append(f"{a}   /mnt/x/{name}/run_pipeline_test  {100 * a + 5}    # {note}")
    (run / "final_grid" / "winners.txt").write_text("\n".join(win) + "\n")
    el = ["# klip_tpe final-image grid -- 2026-12-11T23:48:47",
          "# election: ... a finalist replaces the winner when its mean paired gain exceeds 2 x its standard error",
          "", "== sweep 1 =="]
    for a in (1, 2):
        if a == changed:
            el.append(f"annulus {a}  36 points  run_pipeline_test validation eval 99 replaces run_pipeline_test eval 7  (5 reductions)")
        else:
            el.append(f"annulus {a}  36 points  run_pipeline_test winner eval 7 stays  (5 reductions)")
    el += ["== sweep 2 ==", "final grid: sweep 2 changed no winner" if changed else "", "== winners =="]
    (run / "final_grid" / "election.txt").write_text("\n".join(el) + "\n")
    return str(run)


def two_runs(tmp_path):
    """Write the two synthetic runs.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's temporary folder.

    Returns
    -------
    runs : list of str
        Run 1 (no replacement) and run 2 (annulus 2's winner replaced).
    """
    r1 = make_run(tmp_path, "kim", [(0.35, 2e-4), (0.583, 2e-4), (0.833, 1e-4), (1.1, 1e-4)],
                  {0.35: (12, 12, 12), 0.583: (12, 12, 12), 0.833: (11, 11, 12), 1.1: (12, 12, 12)}, None)
    r2 = make_run(tmp_path, "alice", [(0.35, 1e-4), (0.583, 3e-4), (0.833, 1e-4), (1.1, 2e-4), (1.3, 5e-5)],
                  {0.35: (9, 12, 12), 0.583: (12, 12, 12)}, 2)
    return [r1, r2]


def test_read_final_curve(tmp_path):
    """Only the first section is the curve; the header gives edges and contrasts; the table gives settled counts."""
    r1, _ = two_runs(tmp_path)
    curve, settled, edges, contrasts = cf.read_final_curve(os.path.join(r1, "contrast_curve.txt"))
    assert curve.shape == (4, 2) and curve[0, 0] == 0.35 and curve[-1, 1] == 1e-4
    assert settled[0.833] == (11, 11, 12) and edges == [0.0, 39.1, 83.8] and contrasts == [5e-4, 1.591e-4]


def test_read_election(tmp_path):
    """The winners lose their paths; a replacement is listed with its sweep."""
    _, r2 = two_runs(tmp_path)
    winners, changes = cf.read_election(r2)
    assert winners[1] == "2 205 # run_pipeline_test validation, changed"
    assert changes[0].startswith("sweep 1: annulus 2") and "replaces" in changes[0]  # the header's rule is skipped
    assert changes[-1] == "final grid: sweep 2 changed no winner" and len(changes) == 2


def test_report_and_main(tmp_path, capsys):
    """The ratios at common separations, their summary by annulus band, and --out never overwrites."""
    runs = two_runs(tmp_path)
    text = cf.report(runs, ["Kim", "Alice"], 0.0179)
    assert "annulus edges: 0.00, 0.70, 1.50 arcsec" in text
    rows = {ln.split()[0]: ln.split() for ln in text.splitlines() if ln.strip()[:1].isdigit() and "e-0" in ln}
    assert rows["0.350"] == ["0.350", "2.000e-04", "1.000e-04", "0.50", "12/12", "9/12"]
    assert rows["0.833"] == ["0.833", "1.000e-04", "1.000e-04", "1.00", "11/11", "-"]
    assert "1.300" not in rows  # only separations both runs have
    band = [ln.split() for ln in text.split("ratio by band")[1].splitlines()]
    assert ["annulus", "1", "2", "1.00", "0.50-1.50"] in band and ["annulus", "2", "2", "1.50", "1.00-2.00"] in band
    assert ["all", "4", "1.25", "0.50-2.00"] in band
    assert "(no replacement)" in text and "replaces" in text
    out = str(tmp_path / "curves")
    assert cf.main(runs + ["--labels", "Kim", "Alice", "--out", out]) == 0
    assert cf.main(runs + ["--out", out]) == 0
    assert len([f for f in os.listdir(tmp_path) if f.startswith("curves_")]) == 2
    assert "kim: " in capsys.readouterr().out
