"""Tests of analysis/procyon3-4_2026-11/card_bench.py's timing summaries, image check and arguments.

These run everywhere: they use synthetic timings, images and nvidia-smi logs, and need neither a
card nor klip_tpe. The card path itself is exercised by a dry run with ``--backend numpy``.
"""
import importlib.util
import os

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location(
    "card_bench", os.path.join(HERE, "..", "analysis", "procyon3-4_2026-11", "card_bench.py"))
cb = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cb)


def level_rows(k, repeats, t1, serial):
    """Return a level's synthetic timed jobs.

    Parameters
    ----------
    k : int
        Number of processes.
    repeats : int
        Jobs in each process.
    t1 : float
        One job's time alone, s.
    serial : bool
        True: the card serializes the jobs, so each takes k t1 and the level as long as k repeats
        jobs; False: each job takes t1 whatever the others do.

    Returns
    -------
    list of list
        ``[process, job, start epoch s, seconds, sha1]`` rows.
    """
    dt = k * t1 if serial else t1
    return [[i, j, 1000.0 + j * dt + 1e-3 * i, dt, "a"] for i in range(k) for j in range(repeats)]


def test_summarize_level_room_and_serial():
    """With room on the card the throughput grows as k; serialized, it stays at 1 / t1."""
    for k in (1, 2, 4, 6):
        room = cb.summarize_level(level_rows(k, 5, 2.0, False), k)
        ser = cb.summarize_level(level_rows(k, 5, 2.0, True), k)
        assert room["jobs"] == ser["jobs"] == 5 * k
        assert room["median_s"] == pytest.approx(2.0)
        assert room["throughput"] == pytest.approx(k / 2.0, rel=1e-3)
        assert ser["median_s"] == pytest.approx(2.0 * k)
        assert ser["throughput"] == pytest.approx(1 / 2.0, rel=1e-3)


def test_summarize_level_without_jobs():
    """A level with no timed jobs gives None times."""
    s = cb.summarize_level([], 4)
    assert s["jobs"] == 0 and s["throughput"] is None and s["median_s"] is None


def test_serial_bound_cases():
    """Serialized jobs give g = 1, saturated; jobs with room give g <= 1/6, not saturated."""
    ser = [cb.summarize_level(level_rows(k, 5, 2.0, True), k) for k in (1, 2, 4, 6)]
    g, sat = cb.serial_bound(ser)
    assert g == pytest.approx(1.0, rel=1e-3) and sat
    room = [cb.summarize_level(level_rows(k, 5, 2.0, False), k) for k in (1, 2, 4, 6)]
    g, sat = cb.serial_bound(room)
    assert g == pytest.approx(1 / 6, rel=1e-2) and not sat


def test_serial_bound_half_on_the_card():
    """A job that holds the card half of its time saturates at 2 / t1: g = 0.5."""
    t1, levels = 2.0, []
    for k in (1, 2, 4, 6):
        thr = min(k / t1, 1 / (0.5 * t1))
        n = 5 * k
        dt = k / thr                       # each process' job time at that throughput
        rows = [[i, j, 1000.0 + j * dt, dt, "a"] for i in range(k) for j in range(5)]
        levels.append(cb.summarize_level(rows, k))
        assert levels[-1]["throughput"] == pytest.approx(thr, rel=1e-6) and levels[-1]["jobs"] == n
    g, sat = cb.serial_bound(levels)
    assert g == pytest.approx(0.5, rel=1e-6) and sat


def test_serial_bound_needs_level_one_and_another():
    """Without a level of one process, or with that level alone, there is no bound."""
    assert cb.serial_bound([cb.summarize_level(level_rows(2, 3, 1.0, False), 2)]) == (None, False)
    assert cb.serial_bound([cb.summarize_level(level_rows(1, 3, 1.0, False), 1)]) == (None, False)


def test_compare_images_footprint_and_sigma():
    """The footprint counts pixels finite in one image only; differences come in the CPU image's sigma."""
    rng = np.random.default_rng(3)
    cpu = rng.normal(0, 2.0, (64, 64))
    cpu[:5] = np.nan
    card = cpu + 1e-5
    card[5, 0] = np.nan                    # one more NaN on the card
    out = cb.compare_images(card, cpu)
    assert out["footprint_differs"] == 1
    assert out["finite_cpu"] == 59 * 64 and out["finite_card"] == 59 * 64 - 1
    assert out["sigma"] == pytest.approx(2.0, rel=0.1)
    assert out["max_abs"] == pytest.approx(1e-5, rel=1e-6)
    assert out["max_sigma"] == pytest.approx(1e-5 / out["sigma"], rel=1e-6)
    with pytest.raises(ValueError):
        cb.compare_images(card[:10], cpu)


def test_image_sha1_is_stable_with_nan():
    """The hash takes NaN as bits: equal images hash equal, a changed pixel does not."""
    a = np.arange(12, dtype=float).reshape(3, 4)
    a[0, 0] = np.nan
    b = a.copy()
    assert cb.image_sha1(a) == cb.image_sha1(b)
    b[2, 3] += 1e-3
    assert cb.image_sha1(a) != cb.image_sha1(b)


def test_smi_utilization_reads_the_log(tmp_path):
    """The mean of utilization.gpu over the rows that parse, and their number."""
    p = tmp_path / "smi_k1.csv"
    p.write_text(",".join(cb.SMI_FIELDS) + "\n"
                 "2026/11/28 21:00:00.000, 0, GPU-x, RTX, 40, 10, 2000, 97000, 150.0, 2000, 50\n"
                 "2026/11/28 21:00:01.000, 0, GPU-x, RTX, 60, 12, 2100, 97000, 160.0, 2000, 51\n"
                 "2026/11/28 21:00:02.000, 0, GPU-x, RTX, [N/A], 12, 2100, 97000, 160.0, 2000, 51\n")
    mean, n = cb.smi_utilization(str(p))
    assert n == 2 and mean == pytest.approx(50.0)
    assert cb.smi_utilization(str(tmp_path / "none.csv")) == (None, 0)


def fake_kt(tmp_path, commit=None):
    """Return a directory holding an empty ``klip_tpe`` package, with a ``KLIP_TPE_COMMIT`` file if given.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's temporary directory.
    commit : str or None, default None
        The commit written to ``KLIP_TPE_COMMIT``; None writes no file.

    Returns
    -------
    str
        The directory.
    """
    kt = tmp_path / "kt"
    (kt / "klip_tpe").mkdir(parents=True)
    (kt / "klip_tpe" / "__init__.py").write_text("")
    if commit is not None:
        (kt / "KLIP_TPE_COMMIT").write_text(commit + "\n")
    return str(kt)


def test_parse_args_rules(tmp_path):
    """--kt-src must hold klip_tpe; the card needs --device; the levels must hold 1, sorted, once each."""
    kt = fake_kt(tmp_path)
    base = ["--kt-src", kt, "--run-dir", "r", "--inputs", "i", "--annulus", "2", "--out", "o"]
    with pytest.raises(SystemExit):
        cb.parse_args(base)
    with pytest.raises(SystemExit):
        cb.parse_args(base + ["--device", "GPU-x", "--levels", "2", "4"])
    with pytest.raises(SystemExit):
        cb.parse_args(["--kt-src", str(tmp_path / "none")] + base[2:] + ["--backend", "numpy"])
    a = cb.parse_args(base + ["--device", "GPU-x", "--levels", "6", "1", "2", "2"])
    assert a.levels == [1, 2, 6] and a.bin == 1 and a.kind == "inj" and a.kt_src == kt
    a = cb.parse_args(base + ["--backend", "numpy"])
    assert a.device is None


def test_kt_commit_from_the_stamp_or_none(tmp_path):
    """A git archive copy reports its stamp; a plain folder, even inside a repository, reports None."""
    assert cb.kt_commit(fake_kt(tmp_path / "a", "da28d062f2f1845dc0f5503873e2a6d5c3252a11")) == \
        "da28d062f2f1845dc0f5503873e2a6d5c3252a11"
    assert cb.kt_commit(fake_kt(tmp_path / "b")) is None
    assert cb.kt_commit(os.path.join(HERE, "..", "analysis")) is None      # inside reduce_nomic's checkout
