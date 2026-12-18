"""Tests of analysis/klip_tpe_queue_2026-12/run_queue.sh with stand-in run scripts.

The stand-ins record the arguments and the worker budget each smoke test and run got, and write their
folders (a run's with ``final_results.json`` unless told to fail), so the queue's order, re-reading,
skips, waits, stops and options are checked without klip-tpe.
"""
import os
import shutil
import stat
import subprocess
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUEUE_SH = os.path.join(ROOT, "analysis", "klip_tpe_queue_2026-12", "run_queue.sh")
ALICE = "GPU-eb5590c8-23aa-43e8-d3ca-1225db70ca0e"
KIM = "GPU-0024ebca-d392-ec00-f29a-95dfb4f26e6a"
RUNS = [("Procyon_20221108", "single_night_six_annuli"), ("Procyon_20230201", "single_night_six_annuli"),
        ("Procyon_20230205", "single_night_six_annuli")]

pytestmark = pytest.mark.skipif(shutil.which("flock") is None, reason="flock (util-linux) is not installed")


def _stand_in(path, run_dir, label, extra=""):
    """Write a stand-in run or smoke script.

    Parameters
    ----------
    path : pathlib.Path
        The script to write.
    run_dir : pathlib.Path
        The folder it makes; it refuses when that folder exists, as the real scripts do.
    label : str
        A line it prints, to find in the logs.
    extra : str, default ""
        Shell lines run after the folder is made and before ``final_results.json`` is written.

    Returns
    -------
    None
        Writes ``path`` (executable).
    """
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n"
                    f"RUN={run_dir}\n"
                    '[ ! -e "${RUN}" ] || { echo "${RUN} exists"; exit 1; }\n'
                    'mkdir "${RUN}"\necho "$*" > "${RUN}/args.txt"\necho "${WORKERS}" > "${RUN}/workers.txt"\n'
                    f'echo "{label}"\n{extra}\n'
                    'echo "{}" > "${RUN}/final_results.json"\n')
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _setup(tmp_path, runs=RUNS, extras=None, lines=None):
    """Write a stand-in archive, a stand-in klip-tpe, a queue file and a copy of the queue script.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's temporary folder.
    runs : list of tuple of 2 str, default RUNS
        ``(folder, tag)`` of the runs whose scripts to write.
    extras : dict or None, default None
        ``{(folder, tag, kind): shell lines}`` for a run (kind "run") or a smoke test (kind "smoke").
    lines : list of str or None, default None
        The queue file's lines; by default one "FOLDER TAG" line per run.

    Returns
    -------
    queue_sh : str
        The queue script's copy.
    queue : pathlib.Path
        The queue file (its folder takes STOP_AFTER_CURRENT, queue.log and queue.lock).
    env : dict
        Environment with ARCHIVE, KT, CARD and POLL set and WORKERS unset.
    """
    extras = extras or {}
    archive = tmp_path / "NOMIC"
    for folder, tag in runs:
        kt = archive / folder / "klip_tpe"
        kt.mkdir(parents=True, exist_ok=True)
        _stand_in(kt / f"run_{tag}.sh", kt / f"run_{tag}", f"{folder} {tag} running",
                  extras.get((folder, tag, "run"), ""))
        _stand_in(kt / f"run_{tag}_smoke.sh", kt / f"smoke_{tag}", f"{folder} {tag} smoke",
                  extras.get((folder, tag, "smoke"), ""))
        (kt / f"resume_{tag}.sh").write_text("#!/usr/bin/env bash\nexit 0\n")
    kt_exe = tmp_path / "venv" / "bin" / "klip-tpe"
    kt_exe.parent.mkdir(parents=True)
    kt_exe.write_text("#!/usr/bin/env bash\nexit 0\n")
    kt_exe.chmod(kt_exe.stat().st_mode | stat.S_IXUSR)
    qdir = tmp_path / "queue_alice"
    qdir.mkdir()
    queue = qdir / "queue.txt"
    queue.write_text("\n".join(lines if lines is not None else ["# the queue"] + [f"{f} {t}" for f, t in runs]) + "\n")
    queue_sh = str(tmp_path / "run_queue.sh")
    shutil.copyfile(QUEUE_SH, queue_sh)
    env = dict(os.environ, ARCHIVE=str(archive), KT=str(kt_exe), CARD="alice", POLL="1")
    env.pop("WORKERS", None)
    return queue_sh, queue, env


def _kt(tmp_path, folder):
    """Path of a stand-in folder's klip_tpe/."""
    return tmp_path / "NOMIC" / folder / "klip_tpe"


def _run(queue_sh, queue, env, timeout=60):
    """Run the queue script and return the finished process."""
    return subprocess.run(["bash", queue_sh, str(queue)], env=env, capture_output=True, text=True, timeout=timeout)


def test_runs_in_order_with_smoke_tests_the_card_and_46_workers(tmp_path):
    """Each line gets its smoke test, then its run, in order, with Alice, --batch auto and WORKERS=46."""
    queue_sh, queue, env = _setup(tmp_path)
    r = _run(queue_sh, queue, env)
    assert r.returncode == 0, r.stdout + r.stderr
    starts = [ln.split("starting ")[1] for ln in r.stdout.splitlines() if "starting " in ln]
    assert starts == [f"{f} {t}" for f, t in RUNS]
    for folder, tag in RUNS:
        kt = _kt(tmp_path, folder)
        for d in (kt / f"smoke_{tag}", kt / f"run_{tag}"):
            assert (d / "args.txt").read_text().split() == ["--gpu-device", ALICE, "--batch", "auto"]
            assert (d / "workers.txt").read_text().strip() == "46"
        assert f"{folder} {tag} smoke" in (kt / f"smoke_{tag}.log").read_text()
        assert f"{folder} {tag} running" in (kt / f"run_{tag}.log").read_text()
    assert "every run in the queue has finished" in r.stdout
    assert "every run in the queue has finished" in (queue.parent / "queue.log").read_text()
    again = _run(queue_sh, queue, env)
    assert again.returncode == 0 and "starting" not in again.stdout


def test_kim_and_a_worker_budget(tmp_path):
    """CARD=kim gives Kim's UUID; WORKERS passes through; a bad CARD is refused before anything runs."""
    queue_sh, queue, env = _setup(tmp_path, runs=RUNS[:1])
    r = _run(queue_sh, queue, dict(env, CARD="Kim", WORKERS="30"))
    assert r.returncode == 0, r.stdout + r.stderr
    d = _kt(tmp_path, RUNS[0][0]) / f"run_{RUNS[0][1]}"
    assert (d / "args.txt").read_text().split() == ["--gpu-device", KIM, "--batch", "auto"]
    assert (d / "workers.txt").read_text().strip() == "30"
    queue_sh2, queue2, env2 = _setup(tmp_path / "b", runs=RUNS[:1])
    bad = _run(queue_sh2, queue2, dict(env2, CARD="bob"))
    assert bad.returncode == 2 and not (_kt(tmp_path / "b", RUNS[0][0]) / f"smoke_{RUNS[0][1]}").exists()


def test_batch_and_extra_arguments_reach_smoke_tests_and_runs(tmp_path):
    """BATCH replaces --batch auto, and EXTRA_ARGS is appended, split on spaces, to smoke tests and runs alike."""
    queue_sh, queue, env = _setup(tmp_path, runs=RUNS[:1])
    r = _run(queue_sh, queue, dict(env, WORKERS="2", BATCH="1", EXTRA_ARGS="--score-threads 4"))
    assert r.returncode == 0, r.stdout + r.stderr
    kt = _kt(tmp_path, RUNS[0][0])
    for d in (kt / f"smoke_{RUNS[0][1]}", kt / f"run_{RUNS[0][1]}"):
        assert (d / "args.txt").read_text().split() == ["--gpu-device", ALICE, "--batch", "1",
                                                        "--score-threads", "4"]
        assert (d / "workers.txt").read_text().strip() == "2"
    assert "BATCH=1, EXTRA_ARGS=--score-threads 4" in (queue.parent / "queue.log").read_text()


def test_lines_added_while_running_are_taken(tmp_path):
    """The queue file is read before each run, so a line added during the first run runs next."""
    folder, tag = RUNS[0]
    added = f"{RUNS[1][0]} {RUNS[1][1]}"
    queue_sh, queue, env = _setup(tmp_path, runs=RUNS[:2], lines=[f"{folder} {tag}"])
    extra = f'echo "{added}" >> {queue}'
    _stand_in(_kt(tmp_path, folder) / f"run_{tag}.sh", _kt(tmp_path, folder) / f"run_{tag}", "first", extra)
    r = _run(queue_sh, queue, env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (_kt(tmp_path, RUNS[1][0]) / f"run_{RUNS[1][1]}" / "final_results.json").exists()


def test_stop_file_before_and_after_a_run(tmp_path):
    """STOP_AFTER_CURRENT stops before the next run: before the first, or once the run in progress ends."""
    queue_sh, queue, env = _setup(tmp_path)
    (queue.parent / "STOP_AFTER_CURRENT").touch()
    r = _run(queue_sh, queue, env)
    assert r.returncode == 0 and "is there: stopping" in r.stdout
    assert not (_kt(tmp_path, RUNS[0][0]) / f"smoke_{RUNS[0][1]}").exists()
    folder, tag = RUNS[0]
    queue_sh2, queue2, env2 = _setup(tmp_path / "b", extras={(folder, tag, "run"): ""})
    stop = queue2.parent / "STOP_AFTER_CURRENT"
    _stand_in(_kt(tmp_path / "b", folder) / f"run_{tag}.sh", _kt(tmp_path / "b", folder) / f"run_{tag}", "first",
              f"touch {stop}")
    r2 = _run(queue_sh2, queue2, env2)
    assert r2.returncode == 0
    assert (_kt(tmp_path / "b", folder) / f"run_{tag}" / "final_results.json").exists()
    assert not (_kt(tmp_path / "b", RUNS[1][0]) / f"smoke_{RUNS[1][1]}").exists()


def test_an_unfinished_run_nobody_holds_stops_the_queue(tmp_path):
    """A run folder without final_results.json and with a free lock stops the queue with the resume hint."""
    queue_sh, queue, env = _setup(tmp_path)
    (_kt(tmp_path, RUNS[1][0]) / f"run_{RUNS[1][1]}").mkdir()
    r = _run(queue_sh, queue, env)
    assert r.returncode == 1
    assert f"resume it with resume_{RUNS[1][1]}.sh" in r.stdout
    assert (_kt(tmp_path, RUNS[0][0]) / f"run_{RUNS[0][1]}" / "final_results.json").exists()
    assert not (_kt(tmp_path, RUNS[2][0]) / f"smoke_{RUNS[2][1]}").exists()


def test_waits_for_a_run_held_elsewhere_then_goes_on(tmp_path):
    """A run whose lock someone holds is waited for; once it ends with final_results.json the queue goes on."""
    queue_sh, queue, env = _setup(tmp_path, runs=RUNS[:2])
    held = _kt(tmp_path, RUNS[0][0]) / f"run_{RUNS[0][1]}"
    held.mkdir()
    (held / "run.lock").touch()
    holder = subprocess.Popen(["flock", "--exclusive", str(held / "run.lock"), "bash", "-c",
                               f"sleep 3; echo '{{}}' > {held / 'final_results.json'}"])
    time.sleep(0.5)
    r = _run(queue_sh, queue, env)
    holder.wait(timeout=30)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "is running elsewhere: waiting for it to end" in r.stdout
    assert "finished elsewhere" in r.stdout
    assert not (_kt(tmp_path, RUNS[0][0]) / f"smoke_{RUNS[0][1]}").exists()
    assert (_kt(tmp_path, RUNS[1][0]) / f"run_{RUNS[1][1]}" / "final_results.json").exists()


def test_a_held_run_that_ends_unfinished_stops_the_queue(tmp_path):
    """A run held elsewhere that ends without final_results.json stops the queue."""
    queue_sh, queue, env = _setup(tmp_path, runs=RUNS[:2])
    held = _kt(tmp_path, RUNS[0][0]) / f"run_{RUNS[0][1]}"
    held.mkdir()
    (held / "run.lock").touch()
    holder = subprocess.Popen(["flock", "--exclusive", str(held / "run.lock"), "sleep", "2"])
    time.sleep(0.5)
    r = _run(queue_sh, queue, env)
    holder.wait(timeout=30)
    assert r.returncode == 1 and "ended without final_results.json: stopping" in r.stdout
    assert not (_kt(tmp_path, RUNS[1][0]) / f"run_{RUNS[1][1]}").exists()


def test_failures_stop_the_queue(tmp_path):
    """A failed smoke test, a failed run, a missing script or a bad line stops the queue."""
    folder, tag = RUNS[0]
    queue_sh, queue, env = _setup(tmp_path, extras={(folder, tag, "smoke"): "exit 4"})
    r = _run(queue_sh, queue, env)
    assert r.returncode == 1 and "smoke test" in r.stdout and "failed (status 4)" in r.stdout
    assert not (_kt(tmp_path, folder) / f"run_{tag}").exists()
    queue_sh2, queue2, env2 = _setup(tmp_path / "b", extras={(RUNS[1][0], RUNS[1][1], "run"): "exit 3"})
    r2 = _run(queue_sh2, queue2, env2)
    assert r2.returncode == 1 and "ended without final_results.json (status 3)" in r2.stdout
    assert not (_kt(tmp_path / "b", RUNS[2][0]) / f"smoke_{RUNS[2][1]}").exists()
    queue_sh3, queue3, env3 = _setup(tmp_path / "c", runs=RUNS[:1], lines=[f"{folder} {tag}", "Missing_19990101 x"])
    r3 = _run(queue_sh3, queue3, env3)
    assert r3.returncode == 1 and "run_x.sh is not there" in r3.stdout
    queue_sh4, queue4, env4 = _setup(tmp_path / "d", runs=RUNS[:1], lines=[f"{folder} {tag} extra"])
    r4 = _run(queue_sh4, queue4, env4)
    assert r4.returncode == 1 and "is not \"FOLDER TAG\"" in r4.stdout


def test_an_existing_smoke_test_is_skipped_and_one_queue_per_folder(tmp_path):
    """A smoke folder that is there skips the smoke test; a second queue on the same folder is refused."""
    folder, tag = RUNS[0]
    queue_sh, queue, env = _setup(tmp_path, runs=RUNS[:1])
    (_kt(tmp_path, folder) / f"smoke_{tag}").mkdir()
    lock = queue.parent / "queue.lock"
    lock.touch()
    holder = subprocess.Popen(["flock", "--exclusive", str(lock), "sleep", "3"])
    time.sleep(0.5)
    refused = _run(queue_sh, queue, env)
    holder.wait(timeout=30)
    assert refused.returncode == 1 and "another queue holds" in refused.stderr
    r = _run(queue_sh, queue, env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "smoke test skipped" in r.stdout
    assert (_kt(tmp_path, folder) / f"run_{tag}" / "final_results.json").exists()
