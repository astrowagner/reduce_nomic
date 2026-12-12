"""Tests of compare_annulus.py (analysis/procyon4_pipeline_test_2026-12/) on two synthetic finished annuli."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis", "procyon4_pipeline_test_2026-12"))
import compare_annulus as ca  # noqa: E402

BLOCK_COLS = ["k_klip", "bin", "n_ang", "filter", "angsep", "anglemax", "corr_thresh", "noise_max", "coronoise_max"]


def setup_text(step, nights, median, search, parts):
    """Write a step setup file's text in klip-tpe's layout.

    Parameters
    ----------
    step : int
        The trial's eval number.
    nights : str
        The partitions used, comma-separated.
    median : float
        The validated median S/N.
    search : float
        The annulus' best search score.
    parts : dict of str to list
        Each used partition's PER-PARTITION values, in ``BLOCK_COLS`` order.

    Returns
    -------
    text : str
        The file's text.
    """
    lines = ["# KLIP-TPE step setup -- 2026-12-11T15:02:15  (klip_tpe 0.1.0)", "phase         : final",
             "annulus       : 1", f"step          : {step}", "k_klip        : 18",
             "inrad/outrad  : 0.0 / 39.1 px", f"nights        : {nights}",
             "per-partition k*: " + " ".join(f"{p}={v[0]}" for p, v in parts.items()),
             f"median_SNR    : {median}", "validated     : 1", f"search_score  : {search}",
             "# injected sources:  rho_arcsec   PA_deg     contrast", "       0.420       64.73     5.000E-04",
             "# PER-PARTITION block", "   partition " + " ".join(f"{c:>14s}" for c in BLOCK_COLS)]
    lines += [f"{p:>12s} " + " ".join(f"{str(x):>14s}" for x in v) for p, v in parts.items()]
    lines.append("  per-partition combine weights: " + " ".join("1.0000" for _ in parts))
    return "\n".join(lines) + "\n"


def make_run(root, name, winner0, final, cands, grid, calibrated, fm, trials):
    """Write the files of one run's finished annulus 1.

    Parameters
    ----------
    root : pathlib.Path
        Folder to hold the run.
    name : str
        The run folder's name.
    winner0 : int
        The winner's trial index, counted from 0.
    final : str
        ``final_setup.txt``'s text.
    cands : list of str
        The ``valid_candNN_setup.txt`` texts.
    grid : str
        ``contrast_grid.txt``'s data row.
    calibrated, fm : list of tuple
        ``(separation, contrast)`` rows of the two curves.
    trials : list of tuple
        ``(annulus counted from 0, index, score, partitions used)`` records, in file order.

    Returns
    -------
    run : str
        The run folder.
    """
    run = root / name
    ann = run / "annulus01"
    ann.mkdir(parents=True)
    done = {"annulus": 1, "elapsed_s": 7200.0, "winner_index": winner0,
            "card": {"search_s": 3600.0, "busy_fraction": 0.5, "lanes": {"cpu": 6, "cards": [4], "dropped": 0}},
            "main": {"busy_fraction": 0.3, "step_s": {"score": 0.1, "record": 0.1, "propose": 0.05, "rest": 0.05},
                     "rest_s": {"best": 0.0}},
            "cpu": {"busy_fraction": 0.9, "idle_dry_fraction": 0.1}}
    (ann / "annulus_done.json").write_text(json.dumps(done))
    (ann / "final_setup.txt").write_text(final)
    for i, c in enumerate(cands, 1):
        (ann / f"valid_cand{i:02d}_setup.txt").write_text(c)
    (ann / "contrast_grid.txt").write_text(
        "# annulus 1  injection-recovery 5-sigma contrast  (one injection per reduction)\n"
        "# sep_arcsec   contrast_median   p16   p84   n_settled   n_tested   n_blocked   median_settled\n" + grid + "\n")
    text = "# annulus 1  injection-calibrated 5-sigma contrast  (contrast_inj=5.000e-04)\n# sep_arcsec   contrast_5sig\n"
    text += "".join(f"    {s:.4f}     {c:.4e}\n" for s, c in calibrated)
    text += "# KLIP-FM cross-check 5-sigma contrast  (annulus 1, clean forward-model pass)\n# sep_arcsec   contrast_5sig\n"
    text += "".join(f"    {s:.4f}     {c:.4e}\n" for s, c in fm)
    text += "# annulus 1  injection-recovery 5-sigma contrast  (one injection per reduction)\n"
    text += "# sep_arcsec   contrast_5sig\n    0.3500     2.0000e-04\n"
    (ann / "contrast_curve.txt").write_text(text)
    with open(run / "results.jsonl", "w") as f:
        for a, i, s, parts in trials:
            f.write(json.dumps({"annulus": a, "index": i, "phase": "tpe", "score": s,
                                "k_used": {p: 5 for p in parts}}) + "\n")
    return str(run)


def two_runs(tmp_path):
    """Write the two synthetic runs used by the tests.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's temporary folder.

    Returns
    -------
    runs : list of str
        Run 1 (chop B alone wins) and run 2 (both chops win).
    """
    b = {"left_B": [35, 1, 1, 23, 0, 79, 0.001487, 1.875, 2.583]}
    ab = {"left_A": [25, 1, 5, 21, 0, 81, 0, 3, 3], "left_B": [15, 1, 8, 21, 0, 81, 0.04053, 1.136, 2.195]}
    r1 = make_run(tmp_path, "kim", 2, setup_text(3, "left_B", 11.336, 15.324, b),
                  [setup_text(5, "left_B", 10.0, 15.324, b), setup_text(3, "left_B", 11.148, 15.324, b)],
                  "0.3500 1.8878e-04 1.1318e-04 3.9539e-04 12 12 0 1.8878e-04",
                  [(0.30, 4e-4), (0.35, 2e-4), (0.45, 3e-4), (0.50, 2e-4)], [(0.30, 3e-3), (0.50, 2e-4)],
                  [(0, 0, 1.0, ("left_A",)), (0, 1, 2.0, ("left_B",)), (0, 2, 13.811, ("left_B",)),
                   (0, 1, 4.0, ("left_B",)), (0, 3, 3.0, ("left_A", "left_B")), (1, 0, 99.0, ("left_A",))])
    r2 = make_run(tmp_path, "alice", 1, setup_text(2, "left_A,left_B", 9.81, 12.112, ab),
                  [setup_text(2, "left_A,left_B", 10.532, 12.112, ab)],
                  "0.3500 3.1402e-04 7.0311e-05 nan 9 12 3 1.5707e-04",
                  [(0.30, 2e-4), (0.35, 1e-4), (0.45, 3e-4), (0.50, 4e-4)], [(0.30, 6e-3), (0.50, 1e-4)],
                  [(0, 0, 5.0, ("left_A", "left_B")), (0, 1, 11.905, ("left_A", "left_B")), (0, 2, 1.0, ("left_A",))])
    return [r1, r2]


def test_readers(tmp_path):
    """The setup, curve, grid and trial readers return what klip-tpe's files hold; a trial's last record counts."""
    r1, r2 = two_runs(tmp_path)
    head, parts = ca.read_setup(os.path.join(r2, "annulus01", "final_setup.txt"))
    assert head["step"] == "2" and head["nights"] == "left_A,left_B" and head["median_SNR"] == "9.81"
    assert head["per-partition k*"] == "left_A=25 left_B=15"
    assert parts["left_A"]["k_klip"] == "25" and parts["left_B"]["corr_thresh"] == "0.04053"
    curves = ca.read_curves(os.path.join(r1, "annulus01", "contrast_curve.txt"))
    assert curves["calibrated"].shape == (4, 2) and curves["fm"].shape == (2, 2) and curves["recovery"].shape == (1, 2)
    grid = ca.read_grid(os.path.join(r2, "annulus01", "contrast_grid.txt"))
    assert grid[0]["n_blocked"] == 3 and grid[0]["p84"] != grid[0]["p84"]  # nan
    trials = ca.read_trials(os.path.join(r1, "results.jsonl"), 0)
    assert trials[1] == (4.0, ("left_B",)) and len(trials) == 4  # the last record of a trial counts


def test_ratio_summary():
    """Curves are matched at the separations both have, and the ratio is summarized on each side of the split."""
    rows, parts = ca.ratio_summary([[0.30, 4e-4], [0.35, 2e-4], [0.45, 3e-4], [0.50, 2e-4], [0.60, 1e-4]],
                                   [[0.30, 2e-4], [0.35, 1e-4], [0.45, 3e-4], [0.50, 4e-4]], 0.40)
    assert [round(r[3], 6) for r in rows] == [0.5, 0.5, 1.0, 2.0]
    assert parts["inner"] == (2, 0.5, 0.5, 0.5) and parts["outer"] == (2, 1.5, 1.0, 2.0)


def test_report_and_out(tmp_path, capsys):
    """The report gives each run's winner, lanes, limits, curve ratios, parameters and partition use; --out never
    overwrites an earlier report."""
    runs = two_runs(tmp_path)
    text = ca.report(runs, ["Kim", "Alice"], 1, 0.40, 3)
    lines = text.splitlines()
    row = next(x for x in lines if x.strip().startswith("winner eval"))
    assert row.split()[-2:] == ["3", "2"]
    assert next(x for x in lines if "its search score" in x).split()[-2:] == ["13.811", "11.905"]
    assert next(x for x in lines if "elected at" in x).split()[-2:] == ["11.148", "10.532"]
    assert next(x for x in lines if "median on fresh draws" in x).split()[-2:] == ["11.336", "9.81"]
    assert next(x for x in lines if "partitions used" in x).split()[-2:] == ["left_B", "left_A,left_B"]
    assert "< 0.4\": 2 separations, ratio median 0.50, range 0.50-0.50" in text
    assert ">= 0.4\": 2 separations, ratio median 1.50, range 1.00-2.00" in text
    assert "blocked 3" in text and "9/12" in text
    k_row = next(x for x in lines if x.strip().startswith("k_klip"))
    assert k_row.split() == ["k_klip", "-", "35", "25", "15"]
    assert "the 3 best: left_B 2; left_A,left_B 1" in text
    assert "the 3 best: left_A,left_B 2; left_A 1" in text
    assert "trials the card scored" in text and "4 of 10 (40 %)" in text
    out = str(tmp_path / "rep")
    assert ca.main(runs + ["--annulus", "1", "--labels", "Kim", "Alice", "--top", "3", "--out", out]) == 0
    assert ca.main(runs + ["--annulus", "1", "--top", "3", "--out", out]) == 0
    reps = sorted(f for f in os.listdir(tmp_path) if f.startswith("rep_"))
    assert len(reps) == 2  # a second report never overwrites the first
    printed = capsys.readouterr().out
    assert "kim:left_B" in printed and "Kim:left_B" in printed
