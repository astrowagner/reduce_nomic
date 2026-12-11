"""Tests of the Procyon_4 pipeline test's scripts on synthetic data: the input build, the check, the conversion
wrapper and the script that starts each run after the 5 + 6 run (analysis/procyon4_pipeline_test_2026-12/)."""
import json
import os
import subprocess
import sys
import time

import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "..", "analysis", "procyon4_pipeline_test_2026-12")
QA = os.path.join(DIR, "qa_inputs_pipeline_test.py")
KIM = "GPU-0024ebca-d392-ec00-f29a-95dfb4f26e6a"
ALICE = "GPU-eb5590c8-23aa-43e8-d3ca-1225db70ca0e"
QA_SMALL = ["--frames", "10", "20", "--rotation", "15", "25"]
RN, PN = "Procyon_20211220", "Procyon_20211220_pyNOMIC"


def write_products(root, night, n=12, size=664, fwhm=16.0, dang=0.0):
    """Write one side's port products for a night: a centered Gaussian star, NaN past a far edge.

    Parameters
    ----------
    root : str
        Archive root.
    night : str
        Night folder name.
    n : int, default 12
        Frames per cube.
    size : int, default 664
        Frame side, pixels; the star sits at ((size - 1) / 2, (size - 1) / 2), the headers' XCEN and YCEN.
    fwhm : float, default 16.0
        The star's FWHM, pixels.
    dang : float, default 0.0
        Added to every angle, degrees.

    Returns
    -------
    <root>/<night>/reduced_py/ : folder
        Each chop's binned and clean cubes and angles (from -10 to 10 deg plus ``dang``), the clean median PSF.
    """
    red = os.path.join(root, night, "reduced_py")
    os.makedirs(red)
    c = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    star = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2.0 * (fwhm / 2.3548) ** 2)).astype(np.float32)
    star[:, :20] = np.nan
    h = fits.Header()
    h["XCEN"], h["YCEN"] = c, c
    ang = np.linspace(-10, 10, n) + dang
    pre = f"{night}_left"
    for cn in (1, 2):
        for tag in ("", "_clean"):
            fits.PrimaryHDU(np.repeat(star[None], n, axis=0), h).writeto(
                os.path.join(red, f"{pre}_cube{cn}_align_cen{tag}_bin.fits"))
            fits.PrimaryHDU(ang).writeto(os.path.join(red, f"{pre}_angles{cn}{tag}_bin.fits"))
        fits.PrimaryHDU(np.nan_to_num(star), h).writeto(os.path.join(red, f"{pre}_cube{cn}_align_cen_clean_median_PSF.fits"))


def build(archive, *sets):
    """Run build_inputs_pipeline_test.sh on a synthetic archive.

    Parameters
    ----------
    archive : str
        Archive root, also the root in the scripts' paths.
    *sets : str
        The script's arguments.

    Returns
    -------
    proc : subprocess.CompletedProcess
        The finished script.
    """
    env = dict(os.environ, ARCHIVE=archive, COMMAND_ARCHIVE=archive, PY=sys.executable)
    return subprocess.run(["bash", os.path.join(DIR, "build_inputs_pipeline_test.sh"), *sets], env=env,
                          capture_output=True, text=True)


def stub_kt(root):
    """Write a stand-in klip-tpe environment whose python records a run's command line and finishes it at once.

    Parameters
    ----------
    root : str
        Folder that receives ``stub/``.

    Returns
    -------
    kt : str
        The stand-in klip-tpe; its ``python`` beside it makes the ``--run-dir`` folder, writes the arguments
        NUL-separated to ``args`` there, WORKERS and PYTHONUNBUFFERED to ``env``, an empty ``final_results.json``,
        and prints a finished run's last line.
    """
    d = os.path.join(root, "stub")
    os.makedirs(d)
    with open(os.path.join(d, "klip-tpe"), "w") as fh:
        fh.write("#!/usr/bin/env bash\necho 'stub klip-tpe: not to be run'; exit 1\n")
    with open(os.path.join(d, "python"), "w") as fh:
        fh.write('#!/usr/bin/env bash\nrun=""; prev=""\nfor a in "$@"; do [ "$prev" = "--run-dir" ] && run="$a"; '
                 'prev="$a"; done\n[ -n "$run" ] || { echo "no --run-dir"; exit 2; }\nmkdir "$run"\n'
                 'printf "%s\\0" "$@" > "$run/args"\n'
                 'echo "WORKERS=${WORKERS:-} PYTHONUNBUFFERED=${PYTHONUNBUFFERED:-}" > "$run/env"\n'
                 'echo "{}" > "$run/final_results.json"\necho "run complete: 1 annuli, 10 evaluations"\n')
    for f in ("klip-tpe", "python"):
        os.chmod(os.path.join(d, f), 0o755)
    return os.path.join(d, "klip-tpe")


def waiter(archive, kt, out, which, **env_extra):
    """Run start_pipeline_test.sh for one set with fast looks and the small check limits.

    Parameters
    ----------
    archive : str
        Archive root.
    kt : str
        The stand-in klip-tpe (``stub_kt``).
    out : str
        The script's OUT folder.
    which : str
        ``pynomic`` or ``reduce_nomic``.
    **env_extra : str
        More environment variables.

    Returns
    -------
    proc : subprocess.CompletedProcess
        The finished script.
    """
    env = dict(os.environ, ARCHIVE=archive, KT=kt, PY_PORT=sys.executable, POLL="1", OUT=out,
               QA_OPTS=" ".join(QA_SMALL))
    env.update(env_extra)
    return subprocess.run(["bash", os.path.join(DIR, "start_pipeline_test.sh"), which], env=env,
                          capture_output=True, text=True, timeout=300)


def fake_run_to_wait_for(archive, finished=True):
    """Make the 5 + 6 run's folder with its lock file, a heartbeat and, when finished, final_results.json.

    Parameters
    ----------
    archive : str
        Archive root.
    finished : bool, default True
        Whether to write final_results.json.

    Returns
    -------
    lock : str
        Its run.lock.
    """
    d = os.path.join(archive, "Procyon_20220115-20220116", "klip_tpe", "run_adi6B")
    os.makedirs(d)
    open(os.path.join(d, "run.lock"), "w").close()
    with open(os.path.join(d, "heartbeat.json"), "w") as fh:
        json.dump({"stage": "final grid: sweep 1, annulus 6: 1 of 339 reductions"}, fh)
    if finished:
        open(os.path.join(d, "final_results.json"), "w").close()
    return os.path.join(d, "run.lock")


def args_of(path):
    """Read a stand-in run's recorded command line.

    Parameters
    ----------
    path : str
        Its ``args`` file.

    Returns
    -------
    argv : list of str
        The arguments.
    """
    return open(path).read().split("\0")[:-1]


def test_build_and_check(tmp_path):
    archive = str(tmp_path / "NOMIC")
    write_products(archive, RN)
    write_products(archive, PN, dang=0.05)
    p = build(archive)
    assert p.returncode == 0, p.stdout + p.stderr
    for night in (RN, PN):
        k = os.path.join(archive, night, "klip_tpe")
        m = json.load(open(os.path.join(k, "inputs_pipeline_test", "manifest.json")))
        assert m["tag"] == "pipeline_test" and m["half"] == 330 and m["keep_nan"] and m["min_coverage"] == 0.4
        assert [q["name"] for q in m["partitions"]] == ["left_A", "left_B"]
        run = open(os.path.join(k, "run_pipeline_test.sh")).read()
        for opt in ("--ann-edges 0 39.11 83.80 139.66 195.53 251.40 307.26", "--n-iter 10000 10000 5000 2500 2500 2500",
                    "--n-init 500 500 250 125 125 125", "--use-contrast 5e-4", "--min-coverage 0.4", "--batch 16",
                    "--edge-padding all", "--link bin filter angsep anglemax"):
            assert opt in run, opt
        assert os.path.exists(os.path.join(k, "run_pipeline_test_smoke.sh"))
        assert os.path.exists(os.path.join(k, "resume_pipeline_test.sh"))
    sets = [os.path.join(archive, n, "klip_tpe", "inputs_pipeline_test") for n in (PN, RN)]
    q = subprocess.run([sys.executable, QA, sets[0], "--compare", sets[1], *QA_SMALL, "--out", str(tmp_path / "qa" / "qa")],
                       capture_output=True, text=True)
    assert q.returncode == 0, q.stdout + q.stderr
    rep = json.load(open([str(tmp_path / "qa" / f) for f in os.listdir(tmp_path / "qa") if f.endswith(".json")][0]))
    assert rep["passed"]
    a = rep["sets"]["set"]["partitions"]["left_A"]
    assert abs(a["center"]["x"] - 329.5) < 0.05 and abs(a["center"]["y"] - 329.5) < 0.05
    assert abs(a["psf"]["fwhm"] - 16.0) < 0.2 and a["psf_offset_px"] < 0.05
    assert abs(rep["compare"]["left_A"]["angle_first_diff"] - 0.05) < 1e-9
    # the same night's angles 5 degrees off fail the comparison
    archive2 = str(tmp_path / "NOMIC2")
    write_products(archive2, PN, dang=5.0)
    assert build(archive2, "pynomic").returncode == 0
    q = subprocess.run([sys.executable, QA, os.path.join(archive2, PN, "klip_tpe", "inputs_pipeline_test"),
                        "--compare", sets[1], *QA_SMALL], capture_output=True, text=True)
    assert q.returncode == 1 and "left_A angle_first within 1 deg" in q.stdout.splitlines()[-1]
    # and the default limits, Procyon_4's, refuse 12 frames turning 20 degrees
    q = subprocess.run([sys.executable, QA, sets[1]], capture_output=True, text=True)
    assert q.returncode == 1 and "300 <= frames <= 450" in q.stdout and "field rotation 75-90 deg" in q.stdout


def test_waiter_waits_then_starts(tmp_path):
    archive = str(tmp_path / "NOMIC")
    write_products(archive, RN)
    write_products(archive, PN, dang=0.05)
    os.makedirs(os.path.join(archive, PN, "reduced_py"), exist_ok=True)
    with open(os.path.join(archive, PN, "reduced_py", f"{PN}_left_summary.json"), "w") as fh:
        fh.write("{}")
    kt = stub_kt(str(tmp_path))
    out = str(tmp_path / "out")
    lock = fake_run_to_wait_for(archive)
    holder = subprocess.Popen(["flock", "--exclusive", lock, "sleep", "5"])
    time.sleep(0.5)
    t0 = time.time()
    p = waiter(archive, kt, out, "reduce_nomic")
    took = time.time() - t0
    holder.wait()
    assert p.returncode == 0, p.stdout + p.stderr
    assert took > 4.0, took                          # it waited for the lock
    k = os.path.join(archive, RN, "klip_tpe")
    smoke, run = args_of(os.path.join(k, "smoke_pipeline_test", "args")), args_of(os.path.join(k, "run_pipeline_test", "args"))
    assert smoke[-4:] == ["--gpu-device", KIM, "--batch", "auto"] and run[-4:] == ["--gpu-device", KIM, "--batch", "auto"]
    assert "--n-iter" in run and run[run.index("--n-iter") + 1:run.index("--n-iter") + 7] == \
        ["10000", "10000", "5000", "2500", "2500", "2500"]
    assert open(os.path.join(k, "run_pipeline_test", "env")).read().split() == ["WORKERS=46", "PYTHONUNBUFFERED=1"]
    assert "run complete:" in open(os.path.join(k, "run_pipeline_test.log")).read()
    log = open(os.path.join(out, "start_pipeline_test_reduce_nomic.log")).read()
    assert "the 5 + 6 run is going: \"stage\": \"final grid" in log and "the 5 + 6 run has finished" in log
    assert "every gate passed" in log
    # the pyNOMIC set next: products there, so no conversion; its check compares with the port's set
    p = waiter(archive, kt, out, "pynomic")
    assert p.returncode == 0, p.stdout + p.stderr
    kp = os.path.join(archive, PN, "klip_tpe")
    assert args_of(os.path.join(kp, "run_pipeline_test", "args"))[-4:] == ["--gpu-device", ALICE, "--batch", "auto"]
    plog = open(os.path.join(out, "start_pipeline_test_pynomic.log")).read()
    assert "made before" in plog and "compared with the other set" in plog
    # a second start finds the run there and refuses before anything else
    p = waiter(archive, kt, out, "reduce_nomic")
    assert p.returncode == 1 and "exists: resume it" in p.stdout


def test_waiter_refusals(tmp_path):
    archive = str(tmp_path / "NOMIC")
    write_products(archive, RN)
    kt = stub_kt(str(tmp_path))
    out = str(tmp_path / "out")
    fake_run_to_wait_for(archive, finished=False)
    # a failed gate stops it before it waits
    p = waiter(archive, kt, out, "reduce_nomic", QA_OPTS="--frames 100 200")
    assert p.returncode == 1 and "failed a gate" in p.stdout
    # the 5 + 6 run ended without final_results.json: nothing starts
    p = waiter(archive, kt, out, "reduce_nomic")
    assert p.returncode == 1 and "ended without final_results.json" in p.stdout
    assert not os.path.exists(os.path.join(archive, RN, "klip_tpe", "smoke_pipeline_test"))
    # products too few to build a set: the build fails, writes nothing, and the script stops before any wait
    archive2 = str(tmp_path / "NOMIC2")
    write_products(archive2, RN, n=4)
    fake_run_to_wait_for(archive2)
    p = waiter(archive2, kt, out, "reduce_nomic")
    assert p.returncode == 1 and "the input build failed: stopping" in p.stdout and "4. waiting" not in p.stdout
    # an unknown set prints the usage
    p = subprocess.run(["bash", os.path.join(DIR, "start_pipeline_test.sh"), "other"], capture_output=True, text=True)
    assert p.returncode == 2 and "usage: bash start_pipeline_test.sh pynomic" in p.stdout


def test_prepare_wrapper(tmp_path):
    sys.path.insert(0, HERE)
    from test_pynomic_to_port_products import SETS, make_pynomic
    root = str(tmp_path / "Fake_pyNOMIC_test")
    make_pynomic(root)
    archive = str(tmp_path / "NOMIC")
    os.makedirs(archive)
    env = dict(os.environ, PY=sys.executable, WORKERS="2", NICE="0", ARCHIVE=archive, PYNOMIC_DIR=root,
               OUT_NIGHT="Fake_pyNOMIC", SETTINGS_NIGHT="Fake_1", LOG_DIR=str(tmp_path / "log"))
    args = ["bash", os.path.join(DIR, "prepare_pynomic_products.sh"), "--"]
    for s in SETS:
        args += ["--set", s]
    p = subprocess.run(args, env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr
    s = json.load(open(os.path.join(archive, "Fake_pyNOMIC", "reduced_py", "Fake_pyNOMIC_left_summary.json")))
    assert s["commit"] == "unknown" and s["settings_night"] == "Fake_1" and s["source"] == root
    assert "done in" in open(str(tmp_path / "log" / "prepare_pynomic_products.log")).read()
    # a second conversion refuses to write over the products
    p = subprocess.run(args, env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode != 0 and "already exist" in p.stdout


def test_rerun_port_record_frames(tmp_path):
    """Reduce a synthetic night, then run rerun_port_record_frames.sh on it: the record is written and every
    product of the second run is identical to the first's; a second rerun into the same folder is refused."""
    sys.path.insert(0, HERE)
    from test_pipeline_synthetic import make_night
    root = str(tmp_path / "archive")
    make_night(root, n=120)
    none = str(tmp_path / "none.json")
    sets = ["obj=\"fakestar\"", "prebin=5", "background_limit=50000.0", "pre_noise_thresh_1=1.0005"]
    for cn in (1, 2):
        for pre in ("pre_", ""):
            sets += [f"{pre}corr_thresh_{cn}=0.5", f"{pre}peak_thresh_{cn}=0.5"]
            if not (pre == "pre_" and cn == 1):
                sets.append(f"{pre}noise_thresh_{cn}=3")
    cli = ["--nights-json", none] + [x for s in sets for x in ("--set", s)]
    env = dict(os.environ, PYTHONPATH=os.path.join(HERE, ".."), REDUCE_NOMIC_DISPLAY_GIF="0")
    env.pop("DISPLAY", None)
    p = subprocess.run([sys.executable, "-m", "reduce_nomic.cli", "Fake_1", "--side", "left", "--workers", "2",
                        "--archive", root, "--out", os.path.join(root, "Fake_1", "reduced_py"),
                        "--work", str(tmp_path / "work0"), *cli], env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-2000:] + p.stderr[-2000:]
    dest = str(tmp_path / "rerun")
    env2 = dict(env, PY=sys.executable, WORKERS="2", NICE="0", ARCHIVE=root, NIGHT="Fake_1", DEST=dest)
    env2.pop("PYTHONPATH")
    script = os.path.join(DIR, "rerun_port_record_frames.sh")
    p = subprocess.run(["bash", script, *cli], env=env2, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-2000:]
    assert "every product identical" in p.stdout and "NOT IDENTICAL" not in p.stdout
    for cn in (1, 2):
        assert os.path.getsize(os.path.join(dest, "reduced_py", f"Fake_1_left_frames{cn}.csv")) > 0
    rep = json.load(open([os.path.join(dest, f) for f in os.listdir(dest) if f.startswith("compare_") and f.endswith(".json")][0]))
    assert rep["identical"] and len(rep["files"]) == 24 and all(f["identical"] for f in rep["files"])
    assert "code" in open(os.path.join(dest, "rerun.log")).read()
    p = subprocess.run(["bash", script, *cli], env=env2, capture_output=True, text=True, timeout=600)
    assert p.returncode == 1 and "exists: give another DEST" in p.stdout


SF = "Procyon_20211220_pyNOMIC_sameframes"


def test_sameframes_gates(tmp_path):
    """The same-frames set stops without the port's second reduction, when it failed or differs, or lacks its
    record; it waits while that reduction runs; with the products made, it runs on Alice like the others."""
    import threading
    archive = str(tmp_path / "NOMIC")
    write_products(archive, RN)
    kt = stub_kt(str(tmp_path))
    out = str(tmp_path / "out")
    fake_run_to_wait_for(archive)
    rerun = os.path.join(out, "port_rerun_de3202c")
    p = waiter(archive, kt, out, "pynomic_sameframes")
    assert p.returncode == 1 and "run rerun_port_record_frames.sh first" in p.stdout
    os.makedirs(rerun)
    with open(os.path.join(rerun, "rerun.log"), "w") as fh:
        fh.write("10:00:00 left_round0 chop states: 200/156,969 frames\nTraceback (most recent call last):\n")
    p = waiter(archive, kt, out, "pynomic_sameframes")
    assert p.returncode == 1 and "second reduction failed" in p.stdout
    with open(os.path.join(rerun, "rerun.log"), "w") as fh:
        fh.write("10:00:00 left split, align, center, pre-clean: 500/77,607 frames\n")

    def finish_later():
        """Write a comparison that found a difference, after the script has looked a few times."""
        time.sleep(3)
        with open(os.path.join(rerun, "compare_20261211_110000.json"), "w") as fh:
            json.dump({"identical": False}, fh)
    th = threading.Thread(target=finish_later)
    th.start()
    t0 = time.time()
    p = waiter(archive, kt, out, "pynomic_sameframes")
    th.join()
    assert p.returncode == 1 and "products differ from the Nov 21 ones" in p.stdout and time.time() - t0 > 2.5
    assert "the second reduction is going: 10:00:00 left split" in p.stdout
    with open(os.path.join(rerun, "compare_20261211_120000.json"), "w") as fh:
        json.dump({"identical": True}, fh)
    p = waiter(archive, kt, out, "pynomic_sameframes")
    assert p.returncode == 1 and "no frame record" in p.stdout
    # with the products made: build, check against the port's set, wait, smoke test and run on Alice
    assert build(archive, "reduce_nomic").returncode == 0
    write_products(archive, SF, dang=0.01)
    with open(os.path.join(archive, SF, "reduced_py", f"{SF}_left_summary.json"), "w") as fh:
        fh.write("{}")
    p = waiter(archive, kt, out, "pynomic_sameframes")
    assert p.returncode == 0, p.stdout + p.stderr
    k = os.path.join(archive, SF, "klip_tpe")
    assert args_of(os.path.join(k, "run_pipeline_test", "args"))[-4:] == ["--gpu-device", ALICE, "--batch", "auto"]
    log = open(os.path.join(out, "start_pipeline_test_pynomic_sameframes.log")).read()
    assert "made before" in log and "compared with the other set" in log


def test_sameframes_converts_after_rerun(tmp_path):
    """After a finished, identical second reduction the same-frames set converts with its record (here into
    frames too small for the 660 px cut, so the build that follows fails, as it should)."""
    sys.path.insert(0, HERE)
    from test_pynomic_to_port_products import SETS, make_pynomic, make_record
    archive = str(tmp_path / "NOMIC")
    os.makedirs(archive)
    kt = stub_kt(str(tmp_path))
    out = str(tmp_path / "out")
    fake_run_to_wait_for(archive)
    root = str(tmp_path / "Fake_pyNOMIC_test")
    make_pynomic(root)
    rerun = os.path.join(out, "port_rerun_de3202c")
    make_record(os.path.join(rerun, "reduced_py"), "Procyon_20211220_left")
    with open(os.path.join(rerun, "compare_20261211_120000.json"), "w") as fh:
        json.dump({"identical": True}, fh)
    open(os.path.join(rerun, "rerun.log"), "w").close()
    conv = " ".join(["--port-pre", "Procyon_20211220_left", "--min-matched", "0.9"] + [x for s in SETS for x in ("--set", s)])
    p = waiter(archive, kt, out, "pynomic_sameframes", PYNOMIC_DIR=root, SETTINGS_NIGHT="Fake_1", CONVERT_ARGS=conv,
               CONVERT_WORKERS="2", NICE="0")
    assert p.returncode == 1 and "the input build failed" in p.stdout, p.stdout + p.stderr
    s = json.load(open(os.path.join(archive, SF, "reduced_py", f"{SF}_left_summary.json")))
    assert s["same_frames"]["match_key"] == "frame_first" and s["same_frames"]["same_frames_as"] == os.path.join(rerun, "reduced_py")
    assert "every product identical; converting" in p.stdout
