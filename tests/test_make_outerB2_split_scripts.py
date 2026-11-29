"""Tests of analysis/procyon3-4_2026-11/make_outerB2_split_scripts.py on synthetic copies of the outerB2 scripts."""
import importlib.util
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location(
    "make_outerB2_split_scripts",
    os.path.join(HERE, "..", "analysis", "procyon3-4_2026-11", "make_outerB2_split_scripts.py"))
mk = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mk)

ROOT = "/mnt/RAID64TB/NOMIC/Procyon_20211219-20211220/klip_tpe"
DESC = "; made by reduce_nomic analysis/procyon3-4_2026-11/make_outerB2_scripts.py from x"


def script(kind):
    """Return a short stand-in for one of the outerB2 scripts.

    Parameters
    ----------
    kind : {"run", "smoke", "resume"}
        Which script.

    Returns
    -------
    str
        The script's text.
    """
    folder = "smoke_outerB2" if kind == "smoke" else "run_outerB2"
    lines = ["#!/usr/bin/env bash", f"# KLIP-TPE {kind} for P (outerB2): words{DESC}", "set -euo pipefail",
             f"RUN={ROOT}/{folder}", "\"$PY\" w.py -- generic \\", "  --pxscale 0.0179 --diam 8.4 --known 4.91 333 \\"]
    if kind == "run":
        lines += [f"  {mk.ANNULI_ALL} \\", "  --contrast0 1e-3 --min-coverage 0.5 \\"]
    elif kind == "smoke":
        lines += [f"  {mk.SMOKE_ANNULUS} --n-init 5 --contrast0 1e-3 --min-coverage 0.5 \\"]
    lines += ["  --run-dir \"${RUN:?}\" \"$@\"", ""]
    return "\n".join(lines)


def test_annB_run_keeps_only_B_annulus_and_drops_known():
    """B's annulus alone, every edge padded, no known source, its own folder and description."""
    out = mk.derive("run", "annB", script("run"))
    assert f"RUN={ROOT}/run_outerB2_annB\n" in out
    assert "--ann-edges 251.40 307.26 --n-iter 10000 --n-init 500" in out and mk.ANNULI_ALL not in out
    assert "--known" not in out and "--min-coverage 0.5 --edge-padding all \\" in out
    desc = out.split("\n")[1]
    assert "(outerB2_annB): the annulus with Procyon B alone" in desc
    assert "make_outerB2_split_scripts.py from run_outerB2.sh" in desc and "make_outerB2_scripts.py" not in desc


def test_inner_run_and_resumes():
    """The inner run keeps the two inner annuli; a resume only changes its folder and drops --known."""
    inner = mk.derive("run", "inner", script("run"))
    assert "--ann-edges 139.66 195.53 251.40 --n-iter 10000 10000 --n-init 500 500" in inner
    for tag in ("annB", "inner"):
        res = mk.derive("resume", tag, script("resume"))
        assert f"RUN={ROOT}/run_outerB2_{tag}\n" in res and "--known" not in res
        assert "--edge-padding" not in res and "--ann-edges" not in res


def test_smoke_only_for_annB():
    """B's annulus gets a 10-evaluation smoke test on its own annulus; the inner run gets none."""
    smoke = mk.derive("smoke", "annB", script("smoke"))
    assert f"RUN={ROOT}/smoke_outerB2_annB\n" in smoke and "--ann-edges 251.40 307.26 --n-iter 10" in smoke
    assert "--known" not in smoke and "--edge-padding all" in smoke
    assert "(outerB2_annB): words" in smoke.split("\n")[1]
    with pytest.raises(SystemExit):
        mk.derive("smoke", "inner", script("smoke"))
    assert [p[3] for p in mk.plan()] == ["run_outerB2_annB.sh", "run_outerB2_annB_smoke.sh", "resume_outerB2_annB.sh",
                                         "run_outerB2_inner.sh", "resume_outerB2_inner.sh"]


def test_derive_refuses_what_does_not_match_once():
    """A script without --known, or with the three-annulus options twice, stops it."""
    with pytest.raises(SystemExit):
        mk.derive("run", "annB", script("run").replace(" --known 4.91 333", ""))
    with pytest.raises(SystemExit):
        mk.derive("run", "annB", script("run") + f"  {mk.ANNULI_ALL}\n")


def test_main_writes_once(tmp_path, capsys):
    """main writes the five scripts, executable, and refuses to write them again."""
    for name, kind in (("run_outerB2.sh", "run"), ("run_outerB2_smoke.sh", "smoke"), ("resume_outerB2.sh", "resume")):
        (tmp_path / name).write_text(script(kind))
    assert mk.main([str(tmp_path)]) == 0
    for _, _, _, dst in mk.plan():
        assert os.access(tmp_path / dst, os.X_OK)
    assert "run_outerB2_inner.sh (from run_outerB2.sh)" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        mk.main([str(tmp_path)])
