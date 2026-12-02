"""Tests of analysis/procyon7-8_2026-11/make_venv.sh: its refusals, which change nothing."""
import os
import subprocess

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "analysis", "procyon7-8_2026-11", "make_venv.sh")


def _run(args, home):
    """Run the script with a given home folder.

    Parameters
    ----------
    args : list of str
        The script's arguments.
    home : pathlib.Path
        The ``HOME`` it sees.

    Returns
    -------
    result : subprocess.CompletedProcess
        Its exit status and output.
    """
    env = dict(os.environ, HOME=str(home))
    return subprocess.run(["bash", SCRIPT] + args, env=env, capture_output=True, text=True)


@pytest.fixture
def fake_venv(tmp_path):
    """Make a folder that looks like a venv: bin/pip and bin/python that fail if run.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's temporary folder.

    Returns
    -------
    venv : str
        The folder.
    bin/pip, bin/python : file
        Executable stubs that exit 99.
    """
    v = tmp_path / "oldvenv" / "bin"
    v.mkdir(parents=True)
    for name in ("pip", "python"):
        p = v / name
        p.write_text("#!/bin/sh\nexit 99\n")
        p.chmod(0o755)
    return str(tmp_path / "oldvenv")


def test_bad_commit_and_not_a_venv(tmp_path, fake_venv):
    r = _run(["not-hex", fake_venv], tmp_path)
    assert r.returncode == 2 and "hex digits" in r.stderr
    r = _run(["683f0eb", str(tmp_path / "nowhere")], tmp_path)
    assert r.returncode == 2 and "is it a venv" in r.stderr


def test_existing_target_changes_nothing(tmp_path, fake_venv):
    home = tmp_path / "home"
    (home / "venvs" / "klip-tpe-683f0eb").mkdir(parents=True)
    before = sorted(os.listdir(home / "venvs"))
    r = _run(["683f0eb", fake_venv, str(tmp_path / "no_repo")], home)
    assert r.returncode == 1 and "exists; nothing changed" in r.stderr
    assert sorted(os.listdir(home / "venvs")) == before
    assert not (home / "klip-tpe-683f0eb").exists()        # no clone was tried
