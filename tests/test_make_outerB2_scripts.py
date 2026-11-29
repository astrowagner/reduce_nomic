"""Tests of analysis/procyon3-4_2026-11/make_outerB2_scripts.py on synthetic copies of outerB's scripts."""
import importlib.util
import os

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location(
    "make_outerB2_scripts", os.path.join(HERE, "..", "analysis", "procyon3-4_2026-11", "make_outerB2_scripts.py"))
mk = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mk)

ROOT = "/mnt/RAID64TB/NOMIC/Procyon_20211219-20211220/klip_tpe"


def script(kind, batch=True):
    """Return a short stand-in for one of outerB's scripts.

    Parameters
    ----------
    kind : {"run", "smoke", "resume"}
        Which script.
    batch : bool, default True
        Whether the run and smoke stand-ins pass ``--batch 16``.

    Returns
    -------
    str
        The script's text.
    """
    folder = "smoke_outerB" if kind == "smoke" else "run_outerB"
    opts = " --batch 16" if batch and kind != "resume" else ""
    return (f"#!/usr/bin/env bash\n# KLIP-TPE {kind} for P (outerB); made by reduce_nomic tools/klip_tpe_inputs.py\n"
            f"set -euo pipefail\nRUN={ROOT}/{folder}\n\"$KT\" generic --min-coverage 0.5{opts} \\\n"
            f"  --run-dir \"${{RUN:?}}\" \"$@\"\n")


def test_derive_changes_folder_batch_and_description():
    """The run folder gets its 2, --batch 16 goes, and the description names the rerun and the script."""
    out = mk.derive("run_outerB.sh", script("run"))
    assert f"RUN={ROOT}/run_outerB2\n" in out and "--batch 16" not in out
    first, desc = out.split("\n")[:2]
    assert first == "#!/usr/bin/env bash"
    assert "(outerB2)" in desc and "make_outerB2_scripts.py from run_outerB.sh" in desc
    assert "made by reduce_nomic tools/klip_tpe_inputs.py" not in desc
    body_old = [ln for ln in script("run").split("\n")[2:] if "RUN=" not in ln and "--batch" not in ln]
    body_new = [ln for ln in out.split("\n")[2:] if "RUN=" not in ln and "--min-coverage" not in ln]
    assert [ln for ln in body_old if "--min-coverage" not in ln] == body_new


def test_derive_smoke_and_resume():
    """The smoke test's folder becomes smoke_outerB2; the resume script only changes folder and description."""
    smoke = mk.derive("run_outerB_smoke.sh", script("smoke"))
    assert f"RUN={ROOT}/smoke_outerB2\n" in smoke and "--batch 16" not in smoke
    res = mk.derive("resume_outerB.sh", script("resume"))
    assert f"RUN={ROOT}/run_outerB2\n" in res
    assert res.split("\n")[2:] == script("resume").replace("/run_outerB\n", "/run_outerB2\n").split("\n")[2:]


def test_derive_refuses_what_does_not_match_once():
    """A script without --batch 16, with a run folder twice, or a resume with --batch, stops it."""
    with pytest.raises(SystemExit):
        mk.derive("run_outerB.sh", script("run", batch=False))
    with pytest.raises(SystemExit):
        mk.derive("run_outerB.sh", script("run") + f"RUN={ROOT}/run_outerB\n")
    with pytest.raises(SystemExit):
        mk.derive("resume_outerB.sh", script("resume") + "  --batch 16\n")


def test_main_writes_once(tmp_path, capsys):
    """main writes the three scripts, executable, and refuses to write them again."""
    for name, kind in (("run_outerB.sh", "run"), ("run_outerB_smoke.sh", "smoke"), ("resume_outerB.sh", "resume")):
        (tmp_path / name).write_text(script(kind))
    assert mk.main([str(tmp_path)]) == 0
    for name in ("run_outerB2.sh", "run_outerB2_smoke.sh", "resume_outerB2.sh"):
        assert os.access(tmp_path / name, os.X_OK)
    assert "3 lines changed" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        mk.main([str(tmp_path)])
