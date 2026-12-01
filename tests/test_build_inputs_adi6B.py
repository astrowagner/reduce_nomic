"""Test of analysis/procyon7-8_2026-11/build_inputs_adi6B.sh on a synthetic archive."""
import json
import os
import subprocess
import sys

import numpy as np
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "analysis", "procyon7-8_2026-11", "build_inputs_adi6B.sh")


def _night(root, night, n=12, size=664):
    """Write one side's port products for a night: a centered star in frames large enough for the 660 px cut.

    Parameters
    ----------
    root : str
        Archive root.
    night : str
        Night folder name.
    n : int, default 12
        Frames per cube.
    size : int, default 664
        Frame side, pixels; the star sits at ((size - 1) / 2, (size - 1) / 2).

    Returns
    -------
    <root>/<night>/reduced_py/ : folder
        Each chop's binned and clean cubes and angles (a ramp from -10 to 10 degrees) and the clean
        median PSF, with the star's center in the headers (XCEN, YCEN).
    """
    red = os.path.join(root, night, "reduced_py")
    os.makedirs(red)
    c = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    star = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / 72.0).astype(np.float32)
    h = fits.Header()
    h["XCEN"], h["YCEN"] = c, c
    ang = np.linspace(-10, 10, n)
    for cn in (1, 2):
        pre = f"{night}_left"
        for tag in ("", "_clean"):
            fits.PrimaryHDU(np.repeat(star[None], n, axis=0), h).writeto(
                os.path.join(red, f"{pre}_cube{cn}_align_cen{tag}_bin.fits"))
            fits.PrimaryHDU(ang).writeto(os.path.join(red, f"{pre}_angles{cn}{tag}_bin.fits"))
        fits.PrimaryHDU(star, h).writeto(os.path.join(red, f"{pre}_cube{cn}_align_cen_clean_median_PSF.fits"))


def _build(root, *sets):
    """Run the script on the synthetic archive and return the finished process.

    Parameters
    ----------
    root : str
        Archive root.
    *sets : str
        The script's arguments, the input sets.

    Returns
    -------
    result : subprocess.CompletedProcess
        Its exit status and output.
    """
    env = dict(os.environ, ARCHIVE=root, COMMAND_ARCHIVE="/mnt/RAID64TB/NOMIC", PY=sys.executable)
    return subprocess.run(["bash", SCRIPT, *sets], env=env, capture_output=True, text=True)


def test_three_sets_with_the_planned_options(tmp_path):
    """Each set's scripts carry the six annuli, their budgets, the options and the archive path of the runs."""
    root = str(tmp_path)
    _night(root, "Procyon_20220218")
    _night(root, "Procyon_20220219")
    r = _build(root)
    assert r.returncode == 0, r.stderr
    run_opts = ("--ann-edges 0 39.11 83.80 139.66 195.53 251.40 307.26 --n-iter 10000 10000 5000 2500 2500 2500 "
                "--n-init 500 500 250 125 125 125 \\")
    start_opts = "--use-contrast 5e-4 --min-coverage 0.5 --batch 16 --edge-padding all \\"
    for folder, names in (("Procyon_20220218", "left_A left_B"), ("Procyon_20220219", "left_A left_B"),
                          ("Procyon_20220218-20220219", "P7_left_A P7_left_B P8_left_A P8_left_B")):
        kt = os.path.join(root, folder, "klip_tpe")
        run = open(os.path.join(kt, "run_adi6B.sh")).read()
        smoke = open(os.path.join(kt, "run_adi6B_smoke.sh")).read()
        resume = open(os.path.join(kt, "resume_adi6B.sh")).read()
        assert run_opts in run and start_opts in run, folder
        assert "--ann-edges 0 39.11 --n-iter 10 --n-init 5" in smoke and start_opts in smoke, folder
        assert "--edge-padding" not in resume and "--n-iter" not in resume, folder
        for text in (run, smoke, resume):
            assert f"  --names {names} \\" in text, folder
            assert "--known" not in text, folder
            assert "--link bin filter angsep anglemax --" in text, folder
            assert f"RUN=/mnt/RAID64TB/NOMIC/{folder}/klip_tpe/" in text, folder
        for name in ("run_adi6B.sh", "run_adi6B_smoke.sh", "resume_adi6B.sh"):
            assert subprocess.run(["bash", "-n", os.path.join(kt, name)]).returncode == 0, (folder, name)
        man = json.load(open(os.path.join(kt, "inputs_adi6B", "manifest.json")))
        assert man["half"] == 330 and man["keep_nan"] is True and man["min_coverage"] == 0.5
        assert man["edge_padding"] == "all" and man["use_contrast"] == [5e-4] and man["known"] is None
        assert man["batch"] == 16 and man["link"]["bases"] == ["bin", "filter", "angsep", "anglemax"]
    assert json.load(open(os.path.join(root, "Procyon_20220218-20220219", "klip_tpe", "inputs_adi6B",
                                       "manifest.json")))["nights"] == ["Procyon_20220218", "Procyon_20220219"]


def test_one_set_and_refusals(tmp_path):
    """Build only the set asked for; refuse an unknown set and a set that exists."""
    root = str(tmp_path)
    _night(root, "Procyon_20220218")
    _night(root, "Procyon_20220219")
    r = _build(root, "8")
    assert r.returncode == 0, r.stderr
    assert os.path.isdir(os.path.join(root, "Procyon_20220219", "klip_tpe", "inputs_adi6B"))
    assert not os.path.exists(os.path.join(root, "Procyon_20220218", "klip_tpe"))
    r = _build(root, "9")
    assert r.returncode == 2 and "unknown set 9" in r.stderr
    r = _build(root, "8")
    assert r.returncode != 0 and "exists" in (r.stderr + r.stdout)
