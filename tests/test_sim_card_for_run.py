"""Tests of analysis/procyon7-8_2026-11/sim_card_for_run.py, which settles a run script's cards as on patrick.

The tests use a stand-in ``klip_tpe`` package whose ``cli`` settles the placement from ``card.json`` and the
command line, answers the container's way (no card, a few cores) until the script stands in for patrick,
and records whether ``card.json`` was to be written, so they need no klip-tpe checkout.
"""
import importlib.util
import os
import sys
import tempfile
import textwrap

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "analysis", "procyon7-8_2026-11", "sim_card_for_run.py")
PARSE_CHECK = os.path.join(HERE, "..", "analysis", "procyon3-4_2026-11", "parse_check.py")


def load():
    """Import sim_card_for_run.py as a module.

    Returns
    -------
    module
        The script's module.
    """
    spec = importlib.util.spec_from_file_location("sim_card_for_run", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sim = load()


def fake_klip_tpe(root):
    """Write a stand-in ``klip_tpe`` package with the CLI functions the script calls.

    Parameters
    ----------
    root : pathlib.Path
        Directory to hold the package.

    Returns
    -------
    str
        ``root`` as a string, to give as ``--kt-src``.
    """
    pkg = root / "klip_tpe"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "parallel.py").write_text(textwrap.dedent('''
        def resolve_workers(spec):
            """Answer as the container would: 4 cores for auto."""
            return 4 if spec in (None, "", "auto") else int(spec)
        '''))
    (pkg / "cli.py").write_text(textwrap.dedent('''
        import argparse
        import json
        import os

        AUTO_TRIAL_SHARE = 50.0
        AUTO_CARD_SHARE = 20.0
        RECORDS = []

        def _build_parser():
            """Build a parser with the resume command and the card options."""
            ap = argparse.ArgumentParser(prog="klip-tpe")
            sub = ap.add_subparsers(dest="cmd", required=True)
            r = sub.add_parser("resume")
            r.add_argument("--run-dir")
            r.add_argument("--workers", default="auto")
            r.add_argument("--gpu-place", choices=("whole", "split", "side"))
            r.add_argument("--gpu-device")
            return ap

        def _auto_card_share(place="split"):
            """Answer as the container would: no card."""
            return 0.0

        def _card_for_run(a, record=True):
            """Settle the placement from the command line, else card.json, else side; note the record flag."""
            RECORDS.append(record)
            path = os.path.join(a.run_dir, "card.json")
            rec = json.load(open(path)) if os.path.exists(path) else None
            a.gpu_place = a.gpu_place or (rec or {}).get("place") or "side"
            a.gpu_share = _auto_card_share(a.gpu_place)
            a.gpu_queue = 2

        def _resolve_workers(a, log=print):
            """Leave two threads for a card's lane under side."""
            from .parallel import resolve_workers
            n = resolve_workers(a.workers)
            return n - 2 if a.gpu_place == "side" and a.gpu_share > 0 else n
        '''))
    return str(root)


def write_args(path, argv):
    """Write a command line as the stub interpreter captures it.

    Parameters
    ----------
    path : pathlib.Path
        File to write.
    argv : list of str
        The arguments, each ended by a NUL byte in the file.
    """
    path.write_bytes(b"".join(a.encode() + b"\0" for a in argv))


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    """Keep sys.path, any klip_tpe modules and the scratch folder's parent as they were around a test."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    for name in ("klip_tpe", "klip_tpe.cli", "klip_tpe.parallel"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield scratch
    for name in ("klip_tpe", "klip_tpe.cli", "klip_tpe.parallel"):
        sys.modules.pop(name, None)


WRAPPED = ["/x/klip_tpe_linked.py", "--link", "bin", "--", "resume", "--run-dir", "/runs/joint", "--workers", "auto"]


def run(tmp_path, capsys, card=None, extra=()):
    """Run the script on WRAPPED with the stand-in package and return its printed settings.

    Parameters
    ----------
    tmp_path : pathlib.Path
        The test's folder.
    capsys : pytest.CaptureFixture
        pytest's capture of stdout.
    card : str or None, default None
        The run's card.json text; None for a new run.
    extra : sequence of str, default ()
        Arguments appended to the command line.

    Returns
    -------
    settings : dict of str to str
        Each printed ``name: value`` line.
    """
    src = fake_klip_tpe(tmp_path / "kt")
    args = tmp_path / "joint.args"
    write_args(args, WRAPPED)
    argv = ["--kt-src", src, "--parse-check", PARSE_CHECK, "--auto-workers", "96", str(args)]
    if card is not None:
        (tmp_path / "card.json").write_text(card)
        argv += ["--card-json", str(tmp_path / "card.json")]
    if extra:
        argv += ["--extra", *extra]
    assert sim.main(argv) == 0
    out = capsys.readouterr().out
    return dict(line.split(": ", 1) for line in out.splitlines() if ": " in line)


def test_a_resume_to_side_stands_in_for_patrick(tmp_path, capsys, isolated):
    got = run(tmp_path, capsys, card='{"place": "whole"}', extra=["--gpu-place", "side"])
    assert (got["gpu_place"], got["gpu_share"], got["gpu_queue"], got["workers"]) == ('"side"', "50.0", "2", "94")
    import klip_tpe.cli as cli
    assert cli.RECORDS == [False]                     # card.json is never written
    assert list(isolated.iterdir()) == []             # the scratch run folder is gone


def test_a_plain_resume_keeps_the_runs_placement_and_a_new_run_takes_side(tmp_path, capsys, isolated):
    got = run(tmp_path, capsys, card='{"place": "whole"}')
    assert (got["gpu_place"], got["workers"]) == ('"whole"', "96")
    for name in ("klip_tpe", "klip_tpe.cli", "klip_tpe.parallel"):
        sys.modules.pop(name, None)
    new = run(tmp_path / "new", capsys)
    assert (new["gpu_place"], new["workers"]) == ('"side"', "94")
