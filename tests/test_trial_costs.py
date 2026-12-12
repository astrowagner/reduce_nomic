"""Tests of trial_costs.py (analysis/procyon4_pipeline_test_2026-12/) on a synthetic run with one finished annulus."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis", "procyon4_pipeline_test_2026-12"))
import trial_costs as tc  # noqa: E402

FINAL = """# KLIP-TPE step setup -- 2026-12-11T17:24:24  (klip_tpe 0.1.0)
phase         : final
annulus       : 1
step          : 3
bin           : 16
nights        : left_A,left_B
median_SNR    : 9.164
search_score  : 10.071
# injected sources:  rho_arcsec   PA_deg     contrast
       1.100       14.59     1.590E-04
# PER-PARTITION block
   partition         k_klip            bin          n_ang
      left_A             19             16              1
      left_B              9             16              3
  per-partition combine weights: 1.0000 1.0000
"""


def make_run(tmp_path):
    """Write a run whose annulus 1 is done and whose annulus 2 is running.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's temporary folder.

    Returns
    -------
    run : str
        The run folder.
    """
    run = tmp_path / "alice"
    ann = run / "annulus01"
    ann.mkdir(parents=True)
    (ann / "annulus_done.json").write_text(json.dumps({"card": {"search_s": 5400.0}}))
    (ann / "final_setup.txt").write_text(FINAL)
    recs = [  # annulus, index, score, reduce_s, t_dispatch, bin, partitions
        (0, 0, 2.0, 10.0, 1000.0, 1, ("left_A", "left_B")),
        (0, 1, 3.0, 8.0, 1010.0, 3, ("left_B",)),
        (0, 2, 9.0, 1.0, 1020.0, 16, ("left_A", "left_B")),
        (0, 3, 7.0, 0.5, 1030.0, 19, ("left_A", "left_B")),
        (0, 1, 4.0, 6.0, 1040.0, 3, ("left_B",)),  # a later record of trial 1 replaces the first
        (1, 0, 5.0, 20.0, 2000.0, 1, ("left_A", "left_B")),
        (1, 1, 6.0, 2.0, 5600.0, 7, ("left_A",)),
    ]
    with open(run / "results.jsonl", "w") as f:
        for a, i, s, r, t, b, parts in recs:
            phase = "warmup" if (a, i) in ((0, 0), (0, 2)) else "tpe"
            f.write(json.dumps({"annulus": a, "index": i, "phase": phase, "score": s, "reduce_s": r,
                                "meta": {"t_dispatch": t}, "config": {"params": {"bin": b}},
                                "k_used": {p: 5 for p in parts}}) + "\n")
        f.write(json.dumps({"annulus": 1, "index": 2, "score": None}) + "\n")  # no score: left out
    return str(run)


def test_read_records(tmp_path):
    """One record per trial, the last counting; records without a score are left out."""
    trials = tc.read_records(os.path.join(make_run(tmp_path), "results.jsonl"))
    assert sorted(trials) == [0, 1] and len(trials[0]) == 4 and len(trials[1]) == 2
    assert trials[0][1]["score"] == 4.0 and trials[0][1]["reduce_s"] == 6.0 and trials[0][1]["parts"] == ("left_B",)


def test_annulus_block(tmp_path):
    """A finished annulus takes its hours from annulus_done.json and its winner from final_setup.txt; a running
    one the span of its dispatch times."""
    run = make_run(tmp_path)
    trials = tc.read_records(os.path.join(run, "results.jsonl"))
    row = tc.annulus_block(trials[0], os.path.join(run, "annulus01"), 2)
    assert row["done"] and row["hours"] == 1.5 and row["n"] == 4
    assert row["red_med"] == 3.5 and abs(row["red_sum_h"] - 17.5 / 3600) < 1e-12
    assert row["bin_frac"] == [0.25, 0.25, 0.0, 0.5]
    assert row["bin_top"] == 17.5  # the 2 best: bins 16 and 19
    assert row["both"] == 0.75
    assert row["light"] == (2, 3.0, 4.0) and row["heavy"] == (2, 8.0, 9.0)
    assert row["light_w"] == (1, 2.0, 2.0) and row["heavy_w"] == (1, 9.0, 9.0)  # the warm-up trials alone
    assert row["winner"] == ("eval 3, bin 16, left_A k 19 n_ang 1; left_B k 9 n_ang 3; validated 9.164 "
                             "on fresh draws")
    row2 = tc.annulus_block(trials[1], os.path.join(run, "annulus02"), 2)
    assert not row2["done"] and row2["hours"] == 1.0 and row2["winner"] == "running"
    assert row2["heavy"][0] == 0


def test_report_and_main(tmp_path, capsys):
    """The report has a row per annulus, a star on a running one, and --out never overwrites."""
    run = make_run(tmp_path)
    text = tc.report([run], ["Alice"], 2)
    assert "annulus 1 winner: eval 3, bin 16" in text and "annulus 2 winner: running" in text
    assert "1.00*" in text and "1.50 " in text and "random warm-up trials only" in text
    out = str(tmp_path / "costs")
    assert tc.main([run, "--labels", "Alice", "--top", "2", "--out", out]) == 0
    assert tc.main([run, "--top", "2", "--out", out]) == 0
    assert len([f for f in os.listdir(tmp_path) if f.startswith("costs_")]) == 2
    assert "alice: " in capsys.readouterr().out
