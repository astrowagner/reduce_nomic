"""Tests of analysis/klip_tpe_queue_2026-12/name_run_scripts.py on scripts laid out as tools/klip_tpe_inputs.py writes them."""
import importlib.util
import os
import stat

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location(
    "name_run_scripts", os.path.join(HERE, "..", "analysis", "klip_tpe_queue_2026-12", "name_run_scripts.py"))
nrs = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(nrs)

OLD, NEW, NIGHT = "single_night_four_annuli", "Procyon_20230205_four_annuli", "Procyon_20230205"
ARCH = "/mnt/RAID64TB/NOMIC"


def script(kind):
    """Return a script of one kind as the builder writes it, with the tag in its header, RUN= line and inputs.

    Parameters
    ----------
    kind : {"run", "smoke", "resume"}
        The script's kind.

    Returns
    -------
    text : str
        The script.
    """
    folder = "smoke" if kind == "smoke" else "run"
    head = {"run": "KLIP-TPE generic run", "smoke": "KLIP-TPE smoke test",
            "resume": "Resume the KLIP-TPE generic run"}[kind]
    inp = f"{ARCH}/{NIGHT}/klip_tpe/inputs_{OLD}"
    return (f"#!/usr/bin/env bash\n# {head} for {NIGHT} ({OLD}); made by reduce_nomic tools/klip_tpe_inputs.py\n"
            f"set -euo pipefail\nRUN={ARCH}/{NIGHT}/klip_tpe/{folder}_{OLD}\n"
            f"\"${{PY:?}}\" {inp}/klip_tpe_linked.py -- generic \\\n  --cube {inp}/{NIGHT}_left_cube1_all_c660.fits \\\n"
            f"  --run-dir \"${{RUN:?}}\" \"$@\"\n")


@pytest.fixture
def night(tmp_path):
    """Write the three scripts of OLD into a night folder's klip_tpe/.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's temporary folder.

    Returns
    -------
    folder : pathlib.Path
        The night folder.
    """
    kt = tmp_path / NIGHT / "klip_tpe"
    kt.mkdir(parents=True)
    for kind, name in (("run", f"run_{OLD}.sh"), ("smoke", f"run_{OLD}_smoke.sh"), ("resume", f"resume_{OLD}.sh")):
        (kt / name).write_text(script(kind))
        os.chmod(kt / name, 0o755)
    return tmp_path / NIGHT


def test_writes_three_renamed_copies(night):
    """The copies change only the RUN= line and the header, add one provenance line, and keep the mode."""
    assert nrs.main([str(night), OLD, NEW]) == 0
    kt = night / "klip_tpe"
    for kind, old, new in (("run", f"run_{OLD}.sh", f"run_{NEW}.sh"),
                           ("smoke", f"run_{OLD}_smoke.sh", f"run_{NEW}_smoke.sh"),
                           ("resume", f"resume_{OLD}.sh", f"resume_{NEW}.sh")):
        a, b = (kt / old).read_text().splitlines(), (kt / new).read_text().splitlines()
        assert len(b) == len(a) + 1 and b[2].startswith("# Named for its data set from " + old)
        folder = "smoke" if kind == "smoke" else "run"
        assert b[4] == f"RUN={ARCH}/{NIGHT}/klip_tpe/{folder}_{NEW}"
        assert f"({NEW}; input set inputs_{OLD})" in b[1]
        assert [x for i, x in enumerate(b) if i not in (1, 2, 4)] == [x for i, x in enumerate(a) if i not in (1, 3)]
        assert f"inputs_{OLD}/klip_tpe_linked.py" in b[5]
        assert stat.S_IMODE(os.stat(kt / new).st_mode) == 0o755


@pytest.mark.parametrize("blocker", [f"run_{NEW}.sh", f"run_{NEW}", f"smoke_{OLD}", f"run_{OLD}"])
def test_refuses_and_writes_nothing(night, blocker):
    """An existing new script or folder, or a run of the old name, stops it before anything is written."""
    kt = night / "klip_tpe"
    (kt / blocker).mkdir() if not blocker.endswith(".sh") else (kt / blocker).write_text("x")
    assert nrs.main([str(night), OLD, NEW]) == 1
    assert sorted(p.name for p in kt.iterdir() if NEW in p.name) == ([blocker] if NEW in blocker else [])


def test_refuses_a_script_without_its_run_line(night):
    """A script whose RUN= line does not end in the old folder is refused, and nothing is written."""
    kt = night / "klip_tpe"
    (kt / f"resume_{OLD}.sh").write_text(script("resume").replace(f"run_{OLD}\n", "run_other\n"))
    assert nrs.main([str(night), OLD, NEW]) == 1
    assert not any(NEW in p.name for p in kt.iterdir())


@pytest.mark.parametrize("args", [[OLD, NEW], ["x", OLD, OLD], ["x", OLD, "bad name"]])
def test_bad_arguments(args):
    """Wrong argument counts, a name equal to the tag, or a name with a space are usage errors."""
    assert nrs.main(args) == 2
