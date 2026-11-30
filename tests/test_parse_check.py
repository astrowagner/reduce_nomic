"""Tests of analysis/procyon3-4_2026-11/parse_check.py, which parses a captured run-script command line.

The tests write a command line the way the stub interpreter captures it (NUL-separated) and parse it
with a stand-in ``klip_tpe`` package whose ``cli._build_parser`` knows a few of klip-tpe's options, so
they need no klip-tpe checkout.
"""
import importlib.util
import os
import sys
import textwrap

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "analysis", "procyon3-4_2026-11", "parse_check.py")


def load():
    """Import parse_check.py as a module.

    Returns
    -------
    module
        The script's module.
    """
    spec = importlib.util.spec_from_file_location("parse_check", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pc = load()


def fake_klip_tpe(root):
    """Write a stand-in ``klip_tpe`` package with a ``resume`` command and a few of its options.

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
    (pkg / "cli.py").write_text(textwrap.dedent('''
        import argparse

        def _build_parser():
            """Build a parser with the resume command and the options the check prints."""
            ap = argparse.ArgumentParser(prog="klip-tpe")
            sub = ap.add_subparsers(dest="cmd", required=True)
            r = sub.add_parser("resume")
            r.add_argument("--run-dir")
            r.add_argument("--workers")
            r.add_argument("--threads-per-job", type=int, default=2)
            r.add_argument("--batch")
            r.add_argument("--gpu-share")
            r.add_argument("--gpu-place", choices=("whole", "split"))
            return ap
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
def isolated(monkeypatch):
    """Keep sys.path and any klip_tpe modules as they were around a test."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in ("klip_tpe", "klip_tpe.cli"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield
    for name in ("klip_tpe", "klip_tpe.cli"):
        sys.modules.pop(name, None)


WRAPPED = ["/x/klip_tpe_linked.py", "--link", "bin", "filter", "--", "resume", "--run-dir", "/runs/annB",
           "--workers", "auto", "--threads-per-job", "4"]


def test_read_argv_and_split_wrapper(tmp_path):
    """The captured line comes back as written, an argument with a space included, and splits at '--'."""
    f = tmp_path / "x.args"
    write_args(f, WRAPPED + ["--note", "a b"])
    argv = pc.read_argv(str(f))
    assert argv == WRAPPED + ["--note", "a b"]
    link, rest = pc.split_wrapper(argv)
    assert link == ["bin", "filter"]
    assert rest[:3] == ["resume", "--run-dir", "/runs/annB"]
    with pytest.raises(SystemExit):
        pc.split_wrapper(["/x/klip_tpe_linked.py", "resume"])


def test_main_parses_with_the_given_package_and_the_extra_options_win(tmp_path, capsys, isolated):
    """The resume's options appended with --extra override the script's, and the parser's file is named."""
    src = fake_klip_tpe(tmp_path / "kt")
    f = tmp_path / "resume.args"
    write_args(f, WRAPPED)
    status = pc.main(["--kt-src", src, str(f), "--extra", "--gpu-place", "whole", "--gpu-share", "auto",
                      "--threads-per-job", "2", "--batch", "16"])
    out = capsys.readouterr().out
    assert status == 0
    assert f"parser: {os.path.join(src, 'klip_tpe', 'cli.py')}" in out
    assert "link: bin filter" in out and 'cmd: "resume"' in out
    assert "threads_per_job: 2" in out and 'batch: "16"' in out
    assert 'gpu_place: "whole"' in out and 'gpu_share: "auto"' in out


def test_main_reports_a_line_that_does_not_parse(tmp_path, capsys, isolated):
    """A placement klip-tpe does not know makes the parse fail with status 2."""
    src = fake_klip_tpe(tmp_path / "kt")
    f = tmp_path / "resume.args"
    write_args(f, WRAPPED)
    assert pc.main(["--kt-src", src, str(f), "--extra", "--gpu-place", "both"]) == 2
    assert "does not parse" in capsys.readouterr().err
