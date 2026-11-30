"""Tests of analysis/procyon3-4_2026-11/make_outerB2_annB_extend.py, which writes annB's extend script.

The tests feed it a resume script with the lines it changes, in the form make_outerB2_split_scripts.py
wrote them on patrick, and check the four changes, the refusals and that nothing is overwritten.
"""
import importlib.util
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "analysis", "procyon3-4_2026-11", "make_outerB2_annB_extend.py")


def load():
    """Import make_outerB2_annB_extend.py as a module.

    Returns
    -------
    module
        The script's module.
    """
    spec = importlib.util.spec_from_file_location("make_outerB2_annB_extend", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mx = load()

#: A resume script with the lines the extend changes, as on patrick (paths and arguments shortened).
RESUME = (
    "#!/usr/bin/env bash\n"
    "# Resume the KLIP-TPE generic run for X (outerB2_annB): the annulus with Procyon B alone, run first from its "
    "checkpoint, which holds the search's configuration; Procyon B not a known source, every annulus edge padded; "
    "made by reduce_nomic analysis/procyon3-4_2026-11/make_outerB2_split_scripts.py from resume_outerB2.sh\n"
    "set -euo pipefail\n"
    "RUN=/runs/run_outerB2_annB\n"
    "\"${PY:?}\" /in/klip_tpe_linked.py --link bin filter angsep anglemax -- resume --instrument generic \\\n"
    "  --names P3_left_A P3_left_B P4_left_A P4_left_B \\\n"
    "  --workers \"${WORKERS:-auto}\" --show \\\n"
    "  --run-dir \"${RUN:?}\" \"$@\"\n")


def test_derive_makes_the_four_changes_and_nothing_else():
    """The command becomes extend with --n-iter, --show goes, and the description says so."""
    out = mx.derive(RESUME, 2500)
    old_lines, new_lines = RESUME.split("\n"), out.split("\n")
    assert len(old_lines) == len(new_lines)
    changed = [i for i, (a, b) in enumerate(zip(old_lines, new_lines)) if a != b]
    assert changed == [1, 4, 6, 7]
    assert new_lines[1].startswith("# Extend the KLIP-TPE generic run")
    assert "to 2500 evaluations in all from its checkpoint" in new_lines[1]
    assert new_lines[1].endswith("make_outerB2_annB_extend.py from resume_outerB2_annB.sh")
    assert "-- extend --instrument generic" in new_lines[4] and "-- resume" not in out
    assert new_lines[6] == "  --workers \"${WORKERS:-auto}\" \\"
    assert new_lines[7] == "  --run-dir \"${RUN:?}\" --n-iter 2500 \"$@\""


def test_derive_refuses_a_missing_line_and_a_total_below_one():
    """A resume script without the expected command, or --n-iter 0, writes nothing."""
    with pytest.raises(SystemExit):
        mx.derive(RESUME.replace("-- resume --instrument", "-- generic --instrument"), 2500)
    with pytest.raises(SystemExit):
        mx.derive(RESUME, 0)


def test_main_writes_an_executable_script_once(tmp_path, capsys):
    """main writes extend_outerB2_annB.sh, executable, and refuses to overwrite it."""
    (tmp_path / "resume_outerB2_annB.sh").write_text(RESUME)
    assert mx.main([str(tmp_path), "--n-iter", "2500"]) == 0
    dst = tmp_path / "extend_outerB2_annB.sh"
    assert dst.read_text() == mx.derive(RESUME, 2500)
    assert os.access(dst, os.X_OK)
    assert "wrote" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        mx.main([str(tmp_path)])
