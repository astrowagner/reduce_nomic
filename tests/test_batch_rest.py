"""Tests of analysis/batch_rest_2026-12: batch_states.py and run_batch_rest.sh on a synthetic archive.

The archive holds a plan of nine rows (done, partial, to do on both sides, a sky test, a night
given by its old name, a missing folder, and a second done row), the batch log, the preflight
table and a folder-name map. The launcher runs against this repository, through an interpreter
wrapper that puts the repository on ``PYTHONPATH``; its stop, interrupt and refusal paths use a
stand-in repository whose ``.git`` points at this one and whose batch tool is a fake.
"""
import csv
import importlib.util
import os
import pathlib
import signal
import stat
import subprocess
import sys
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
HERE = ROOT / "analysis" / "batch_rest_2026-12"
LAUNCHER = HERE / "run_batch_rest.sh"

spec = importlib.util.spec_from_file_location("batch_states", HERE / "batch_states.py")
batch_states = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch_states)

PLAN = [  # id, night (as written in the plan), side, out
    ("main_A_20200101_left", "A_20200101", "left", "reduced_py"),
    ("main_B_20200102_left", "B_20200102", "left", "reduced_py"),
    ("main_C_20200103_left", "C_20200103", "left", "reduced_py"),
    ("sky_F_20200106_left_nosky", "F_20200106", "left", "reduced_py/skytest_nosky"),
    ("main_C_20200103_right", "C_20200103", "right", "reduced_py"),
    ("main_D_20200104_left", "D_1", "left", "reduced_py"),
    ("main_E_20200105_left", "E_20200105", "left", "reduced_py"),
    ("main_G_20200107_left", "G_20200107", "left", "reduced_py"),
]
TODO = ["main_C_20200103_left", "main_C_20200103_right", "main_D_20200104_left"]


def write_csv(path, header, rows):
    """Write a CSV file with a header.

    Parameters
    ----------
    path : pathlib.Path
        File to write.
    header : list of str
        Column names.
    rows : list of sequence
        Rows, in header order.

    Returns
    -------
    None
        Writes ``path``.
    """
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def make_archive(tmp):
    """Build the synthetic archive and its batch folder.

    Parameters
    ----------
    tmp : pathlib.Path
        Empty folder.

    Returns
    -------
    archive : pathlib.Path
        The archive root, with ``_batch/2026-11/{plan,plan_log,preflight}.csv``, the night
        folders A, B, C, D (renamed from D_1), F and G, and ``folder_name_map.csv``.
    """
    arch = tmp / "NOMIC"
    batch = arch / "_batch" / "2026-11"
    batch.mkdir(parents=True)
    for night in ("A_20200101", "B_20200102", "C_20200103", "D_20200104", "F_20200106", "G_20200107"):
        (arch / night / "raw").mkdir(parents=True)
    (arch / "A_20200101" / "reduced_py").mkdir()
    (arch / "A_20200101" / "reduced_py" / "A_20200101_left_summary.json").write_text("{}")
    (arch / "B_20200102" / "reduced_py").mkdir()
    (arch / "B_20200102" / "reduced_py" / "B_20200102_left_badmap.fits").write_text("")
    (arch / "G_20200107" / "reduced_py").mkdir()
    (arch / "G_20200107" / "reduced_py" / "G_20200107_left_summary.json").write_text("{}")
    write_csv(arch / "folder_name_map.csv", ["old_name", "new_name"],
              [("D_1", "D_20200104"), ("calib", "calib")])
    write_csv(batch / "plan.csv", ["id", "night", "side", "out", "set", "note"],
              [(i, n, s, o, "{}", "") for i, n, s, o in PLAN])
    write_csv(batch / "plan_log.csv", ["id", "night", "side", "out", "start", "end", "minutes", "exit", "log"], [
        ("main_A_20200101_left", "A_20200101", "left", "reduced_py", "", "", "3.0", "interrupted", ""),
        ("main_A_20200101_left", "A_20200101", "left", "reduced_py", "", "", "10.0", "0", ""),
        ("main_B_20200102_left", "B_20200102", "left", "reduced_py", "", "", "1.0", "1", ""),
        ("main_G_20200107_left", "G_20200107", "left", "reduced_py", "", "", "30.0", "0", ""),
    ])
    hdr = ["folder", "night_old", "side", "settings", "n_science", "first", "last", "sky_folders",
           "n_sky_frames", "missing_skies", "existing_outputs", "scratch_gb", "minutes_low", "minutes_high",
           "problems"]
    write_csv(batch / "preflight.csv", hdr, [
        ("A_20200101", "A", "left", "", "1000", "", "", "", "0", "", "0", "10.0", "8.0", "12.0", ""),
        ("C_20200103", "C", "left", "", "2000", "", "", "", "0", "", "0", "20.0", "10.0", "20.0", ""),
        ("C_20200103", "C", "right", "", "2000", "", "", "", "0", "", "0", "20.0", "10.0", "20.0", ""),
        ("D_20200104", "D_1", "left", "", "3000", "", "", "", "0", "", "0", "30.0", "25.0", "35.0", ""),
        ("G_20200107", "G", "left", "", "4000", "", "", "", "0", "", "0", "40.0", "10.0", "20.0", ""),
    ])
    return arch


def run_states(arch, out_dir):
    """Run batch_states.main on the synthetic archive.

    Parameters
    ----------
    arch : pathlib.Path
        Archive root.
    out_dir : pathlib.Path
        Existing output folder.

    Returns
    -------
    status : int
        main's return value.
    """
    b = arch / "_batch" / "2026-11"
    return batch_states.main([str(arch), str(b / "plan.csv"), str(b / "plan_log.csv"), str(b / "preflight.csv"),
                              str(out_dir)])


def test_planned_outputs_copy_matches_package():
    from reduce_nomic.pipeline import planned_outputs
    for pre in ("Procyon_20211220_left", "BetaLeo_20220518_right"):
        assert batch_states.planned_outputs(pre) == planned_outputs(pre)


def test_resolve_copy_matches_package(tmp_path):
    from reduce_nomic import names
    arch = make_archive(tmp_path)
    for name in ("D_1", "D_20200104", "calib", "A_20200101", "Z_unknown"):
        assert batch_states.resolve(str(arch), name) == names.resolve(str(arch), name).folder
    bare = tmp_path / "bare"
    bare.mkdir()
    assert batch_states.resolve(str(bare), "D_1") == names.resolve(str(bare), "D_1").folder == "D_1"


def test_states_todo_and_calibration(tmp_path, capsys):
    arch = make_archive(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    assert run_states(arch, out) == 0
    rows = {r["id"]: r for r in csv.DictReader(open(out / "states.csv"))}
    assert [r for r in rows] == [p[0] for p in PLAN]
    assert rows["main_A_20200101_left"]["state"] == "done"
    assert rows["main_A_20200101_left"]["last_exit"] == "0"
    assert rows["main_A_20200101_left"]["minutes_logged"] == "10.0"
    assert rows["main_B_20200102_left"]["state"] == "partial"
    assert rows["main_B_20200102_left"]["last_exit"] == "1"
    assert rows["main_C_20200103_left"]["state"] == "todo"
    assert rows["sky_F_20200106_left_nosky"]["state"] == "todo"
    assert rows["main_D_20200104_left"]["night"] == "D_20200104"
    assert rows["main_D_20200104_left"]["state"] == "todo"
    assert rows["main_E_20200105_left"]["state"] == "missing folder"
    assert rows["main_G_20200107_left"]["state"] == "done"
    assert (out / "todo_ids.txt").read_text().split() == TODO
    text = capsys.readouterr().out
    # ratios 10 / 10 = 1.0 (A) and 30 / 15 = 2.0 (G): median 1.5, quartiles 1.25 and 1.75
    assert "median 1.50 (25-75 %: 1.25-1.75)" in text
    # middles 15 + 15 + 30 = 60 min, times 1.5 = 1.5 h
    assert "calibrated total: 1.5 h" in text
    assert "partial: main_B_20200102_left" in text
    assert "missing folder: main_E_20200105_left" in text


def test_states_refuses_existing_outputs(tmp_path):
    arch = make_archive(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "todo_ids.txt").write_text("x\n")
    with pytest.raises(SystemExit):
        run_states(arch, out)
    assert (out / "todo_ids.txt").read_text() == "x\n"
    assert not (out / "states.csv").exists()


def make_python(tmp, pythonpath, touch_stop=False):
    """Write an interpreter wrapper for the launcher.

    Parameters
    ----------
    tmp : pathlib.Path
        Folder for the wrapper.
    pythonpath : pathlib.Path
        Folder put on PYTHONPATH, where ``import reduce_nomic`` finds the package.
    touch_stop : bool, default False
        When the wrapper runs a batch tool, first touch STOP_AFTER_CURRENT in the newest
        ``rest_*`` folder of the synthetic archive's batch folder.

    Returns
    -------
    python : pathlib.Path
        The executable wrapper.
    """
    py = tmp / "bin" / "python"
    py.parent.mkdir(parents=True, exist_ok=True)
    stop = ""
    if touch_stop:
        stop = ('case "$*" in *batch_reduce.py*) d=$(ls -d "$ARCHIVE"/_batch/2026-11/rest_* | tail -1); '
                'touch "$d/STOP_AFTER_CURRENT" ;; esac\n')
    py.write_text(f"#!/bin/sh\n{stop}PYTHONPATH={pythonpath} exec {sys.executable} \"$@\"\n")
    py.chmod(py.stat().st_mode | stat.S_IXUSR)
    return py


def launch(arch, repo, py, **env):
    """Run the launcher and wait for it.

    Parameters
    ----------
    arch : pathlib.Path
        Archive root.
    repo : pathlib.Path
        Value of REPO.
    py : pathlib.Path
        Value of PY.
    **env : str
        Further environment variables.

    Returns
    -------
    proc : subprocess.CompletedProcess
        Its exit status and output.
    """
    e = dict(os.environ, ARCHIVE=str(arch), REPO=str(repo), PY=str(py), **env)
    return subprocess.run(["bash", str(LAUNCHER)], env=e, capture_output=True, text=True, timeout=300)


def run_dir(arch):
    """Return the launcher's one run folder.

    Parameters
    ----------
    arch : pathlib.Path
        Archive root.

    Returns
    -------
    folder : pathlib.Path
        The only ``rest_*`` folder of the batch folder.
    """
    dirs = sorted((arch / "_batch" / "2026-11").glob("rest_*"))
    assert len(dirs) == 1
    return dirs[0]


def test_launcher_syntax():
    assert subprocess.run(["bash", "-n", str(LAUNCHER)]).returncode == 0


def test_launcher_dry_run_lists_every_row_to_do(tmp_path):
    arch = make_archive(tmp_path)
    log_before = (arch / "_batch" / "2026-11" / "plan_log.csv").read_text()
    p = launch(arch, ROOT, make_python(tmp_path, ROOT), DRY_RUN="1", WORKERS="8")
    assert p.returncode == 0, p.stdout + p.stderr
    d = run_dir(arch)
    log = (d / "launcher.log").read_text()
    assert (d / "todo_ids.txt").read_text().split() == TODO
    for k, i in enumerate(TODO, 1):
        assert f"[{k}/3] {i}" in log
    assert log.count(": to do\n") == 3
    assert "--workers 8" in log and "--display" in log
    assert " D_20200104 --side left " in log
    assert "end: 3 of 3 started, 0 not done" in log
    assert (arch / "_batch" / "2026-11" / "plan_log.csv").read_text() == log_before
    assert not (d / "failed_ids.txt").exists()


def make_standin_repo(tmp, fake_tool):
    """Build a stand-in repository: this repository's history and package, and a fake batch tool.

    Parameters
    ----------
    tmp : pathlib.Path
        Folder to hold it.
    fake_tool : str
        Python source of the stand-in ``tools/batch_reduce.py``.

    Returns
    -------
    repo : pathlib.Path
        Folder with ``.git`` pointing at this repository's git folder, ``reduce_nomic`` linked
        to this repository's package, and the fake tool.
    """
    repo = tmp / "standin"
    (repo / "tools").mkdir(parents=True)
    (repo / ".git").write_text(f"gitdir: {ROOT / '.git'}\n")
    (repo / "reduce_nomic").symlink_to(ROOT / "reduce_nomic")
    (repo / "tools" / "batch_reduce.py").write_text(fake_tool)
    return repo


FAKE_TOOL = '''
import os, sys, time
only = sys.argv[sys.argv.index("--only") + 1]
marks = os.environ["MARKS"]
open(os.path.join(marks, "started_" + only), "w").close()
try:
    time.sleep(float(os.environ.get("FAKE_SLEEP", "0")))
except KeyboardInterrupt:
    open(os.path.join(marks, "interrupted_" + only), "w").close()
    print("interrupted; stopping", flush=True)
    sys.exit(1)
print(only + ": done", flush=True)
'''


def test_launcher_stop_file_stops_before_the_next_row(tmp_path):
    arch = make_archive(tmp_path)
    marks = tmp_path / "marks"
    marks.mkdir()
    repo = make_standin_repo(tmp_path, FAKE_TOOL)
    p = launch(arch, repo, make_python(tmp_path, repo, touch_stop=True), MARKS=str(marks))
    assert p.returncode == 1, p.stdout + p.stderr
    log = (run_dir(arch) / "launcher.log").read_text()
    assert f"{TODO[0]}: done" in log
    assert f"STOP_AFTER_CURRENT found: stopping before {TODO[1]}" in log
    assert sorted(x.name for x in marks.iterdir()) == [f"started_{TODO[0]}"]


def test_launcher_ctrl_c_stops_after_the_row_in_progress(tmp_path):
    arch = make_archive(tmp_path)
    marks = tmp_path / "marks"
    marks.mkdir()
    repo = make_standin_repo(tmp_path, FAKE_TOOL)
    e = dict(os.environ, ARCHIVE=str(arch), REPO=str(repo), PY=str(make_python(tmp_path, repo)),
             MARKS=str(marks), FAKE_SLEEP="30")
    proc = subprocess.Popen(["bash", str(LAUNCHER)], env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, start_new_session=True)
    t0 = time.time()
    while not (marks / f"started_{TODO[0]}").exists():
        assert time.time() - t0 < 60 and proc.poll() is None, "first row never started"
        time.sleep(0.1)
    time.sleep(0.5)
    os.killpg(proc.pid, signal.SIGINT)
    out, _ = proc.communicate(timeout=60)
    assert proc.returncode == 1, out
    assert (marks / f"interrupted_{TODO[0]}").exists()
    assert not (marks / f"started_{TODO[1]}").exists()
    log = (run_dir(arch) / "launcher.log").read_text()
    assert f"interrupted: stopping after {TODO[0]}" in log
    assert (run_dir(arch) / "failed_ids.txt").read_text().split() == [TODO[0]]


def test_launcher_refuses_another_package(tmp_path):
    arch = make_archive(tmp_path)
    other = tmp_path / "other"
    (other / "reduce_nomic").mkdir(parents=True)
    (other / "reduce_nomic" / "__init__.py").write_text("")
    p = launch(arch, ROOT, make_python(tmp_path, other), DRY_RUN="1")
    assert p.returncode == 1
    assert "imports reduce_nomic from" in p.stdout
    assert not list((arch / "_batch" / "2026-11").glob("rest_*"))


def test_launcher_refuses_a_copy_without_the_last_package_commit(tmp_path):
    arch = make_archive(tmp_path)
    repo = tmp_path / "old"
    (repo / "tools").mkdir(parents=True)
    (repo / "tools" / "batch_reduce.py").write_text("")
    g = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=g)
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True, env=g)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "x"], check=True, env=g)
    p = launch(arch, repo, make_python(tmp_path, ROOT), DRY_RUN="1")
    assert p.returncode == 1
    assert "does not hold de3202c" in p.stdout
    assert not list((arch / "_batch" / "2026-11").glob("rest_*"))


def test_launcher_rejects_bad_settings(tmp_path):
    arch = make_archive(tmp_path)
    py = make_python(tmp_path, ROOT)
    assert "WORKERS must be" in launch(arch, ROOT, py, WORKERS="0").stdout
    assert "WORKERS must be" in launch(arch, ROOT, py, WORKERS="6x").stdout
    assert "DRY_RUN must be" in launch(arch, ROOT, py, DRY_RUN="yes").stdout
    assert not list((arch / "_batch" / "2026-11").glob("rest_*"))
