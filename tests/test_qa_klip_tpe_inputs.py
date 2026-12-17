"""Tests of analysis/procyon4_2026-11/qa_klip_tpe_inputs.py on small synthetic input sets."""
import importlib.util
import json
import os
import re

import numpy as np
import pytest
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location(
    "qa_klip_tpe_inputs", os.path.join(HERE, "..", "analysis", "procyon4_2026-11", "qa_klip_tpe_inputs.py"))
qa = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(qa)

PRE = "Star_20230101_left"
HALF = 8


def make_set(tmp_path, keep_nan=False, drop=None, manifest=True, corrupt=False, merged=False):
    """Write a source reduction and an input set cut from it, as tools/klip_tpe_inputs.py would.

    Each chop's source cube has n = 6 frames of ny = nx = 24 pixels with a Gaussian star at the
    center; the input cube is the centered (2 HALF)² region of the frames kept.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Folder for the ``reduced_py`` and ``inputs`` folders.
    keep_nan : bool, default False
        Put NaN in the outer corner of every source frame and record ``keep_nan`` in the manifest.
    drop : list of int or None, default None
        Source-frame indices of chop 1 to leave out, recorded as ``dropped_off_center``.
    manifest : bool, default True
        Write ``manifest.json``.
    corrupt : bool, default False
        Change one pixel of chop 1's first input frame after the cut.
    merged : bool, default False
        Record a frame merged across an angle wrap in chop 1's partition.

    Returns
    -------
    red, inp : str
        The ``reduced_py`` folder and the input set's folder.
    """
    red, inp = tmp_path / "reduced_py", tmp_path / "inputs"
    red.mkdir()
    inp.mkdir()
    n, ny, nx = 6, 24, 24
    yy, xx = np.mgrid[0:ny, 0:nx]
    star = np.exp(-0.5 * ((xx - nx // 2) ** 2 + (yy - ny // 2) ** 2) / 1.5 ** 2).astype(np.float32)
    parts = []
    for cn in (1, 2):
        src = np.stack([star * (1 + 0.01 * k) for k in range(n)]).astype(np.float32)
        if keep_nan:
            src[:, :, nx // 2 + 5:] = np.nan
        ang = np.linspace(0.0, 50.0, n)
        fits.writeto(red / f"{PRE}_cube{cn}_align_cen_bin.fits", src)
        fits.writeto(red / f"{PRE}_angles{cn}_bin.fits", ang)
        d = (drop or []) if cn == 1 else []
        kept = [k for k in range(n) if k not in d]
        cy, cx = ny // 2, nx // 2
        cut = src[kept, cy - HALF:cy + HALF, cx - HALF:cx + HALF].copy()
        if corrupt and cn == 1:
            cut[0, 0, 0] += 1.0
        fits.writeto(inp / f"{PRE}_cube{cn}_all_c{2 * HALF}.fits", cut)
        fits.writeto(inp / f"{PRE}_angles{cn}_all.fits", ang[kept])
        fits.writeto(inp / f"{PRE}_cube{cn}_psf60.fits", star[2:22, 2:22])
        parts.append({"name": f"left_{'AB'[cn - 1]}", "dropped_nan": [],
                      "dropped_off_center": [{"index": k, "offset_px": 9.0} for k in d],
                      "dropped_wrap_averaged": [3] if (merged and cn == 1) else [],
                      "sources": {f"{PRE}_cube{cn}_align_cen_bin.fits": "sha"}})
    if manifest:
        with open(inp / "manifest.json", "w") as fh:
            json.dump({"keep_nan": keep_nan, "partitions": parts}, fh)
    return str(red), str(inp)


def run(red, inp):
    """Run the QA on a set.

    Parameters
    ----------
    red, inp : str
        The ``reduced_py`` folder and the input set's folder.

    Returns
    -------
    status : int
        The QA's exit status.
    """
    return qa.main([red, inp, PRE, str(HALF)])


def test_plain_set_passes(tmp_path, capsys):
    """A finite set with no frame left out passes, with or without a manifest."""
    red, inp = make_set(tmp_path, manifest=False)
    assert run(red, inp) == 0
    out = capsys.readouterr().out
    assert "finite share 1.000;" in out and "equal to the source region True" in out


def test_nan_kept_set_passes_and_reports(tmp_path, capsys):
    """A set built with --keep-nan passes, and the NaN's distance and the centroid are reported."""
    red, inp = make_set(tmp_path, keep_nan=True)
    assert run(red, inp) == 0
    out = capsys.readouterr().out
    # NaN from cut column 13 on; the center is (7.5, 7.5), so the nearest NaN is hypot(5.5, 0.5) = 5.5 px
    assert "(NaN kept)" in out and "nearest NaN to the center 6 px" in out
    # the star sits at cut pixel (8, 8); the NaN columns trim its right wing by under 0.01 px
    xy = [tuple(map(float, m)) for m in re.findall(r"centroid \(([-\d.na]+), ([-\d.na]+)\)", out)]
    assert len(xy) == 2 and all(abs(x - 8) < 0.02 and abs(y - 8) < 0.02 for x, y in xy)


def test_nan_without_keep_nan_fails(tmp_path):
    """NaN in a set whose manifest does not record --keep-nan fails the check."""
    red, inp = make_set(tmp_path, keep_nan=True)
    with open(os.path.join(inp, "manifest.json")) as fh:
        m = json.load(fh)
    m["keep_nan"] = False
    with open(os.path.join(inp, "manifest.json"), "w") as fh:
        json.dump(m, fh)
    assert run(red, inp) == 1


def test_frames_left_out_are_matched(tmp_path, capsys):
    """Frames the manifest lists as left out are skipped in the comparison."""
    red, inp = make_set(tmp_path, drop=[1, 4])
    assert run(red, inp) == 0
    assert "2 of 6 source frames left out; equal to the source region True" in capsys.readouterr().out


def test_frames_left_out_without_manifest_fail(tmp_path):
    """Without the manifest, a cube missing frames does not match its source."""
    red, inp = make_set(tmp_path, drop=[1], manifest=False)
    assert run(red, inp) == 1


@pytest.mark.parametrize("kw", [{"corrupt": True}, {"merged": True}])
def test_changed_or_merged_frames_fail(tmp_path, kw):
    """A changed pixel, or frames merged across a wrap, fail the check."""
    red, inp = make_set(tmp_path, **kw)
    assert run(red, inp) == 1


def test_centroid_search_and_median_frame():
    """A bright pixel far from the center does not pull the centroid when the search is limited."""
    yy, xx = np.mgrid[0:61, 0:61]
    img = np.exp(-0.5 * ((xx - 30) ** 2 + (yy - 30) ** 2) / 1.5 ** 2)
    img[5, 50] = 3.0
    assert qa.centroid(img)[0] == pytest.approx(50.0)
    xc, yc = qa.centroid(img, search=20.0)
    assert abs(xc - 30) < 1e-9 and abs(yc - 30) < 1e-9
    cube = np.stack([img, img + 1, np.full_like(img, np.nan)])
    cube[0, 0, 0] = np.nan
    med, share = qa.median_frame(cube, rows=7)
    assert med[0, 0] == pytest.approx(img[0, 0] + 1) and med[30, 30] == pytest.approx(1.5)
    assert share == pytest.approx((2 * 61 * 61 - 1) / (3 * 61 * 61))


def test_centroid_ignores_nan():
    """The centroid of a symmetric star with NaN beside it is its center."""
    yy, xx = np.mgrid[0:15, 0:15]
    img = np.exp(-0.5 * ((xx - 7) ** 2 + (yy - 7) ** 2) / 1.2 ** 2)
    img[:, 12:] = np.nan
    xc, yc = qa.centroid(img, radius=4.0)
    assert abs(xc - 7) < 1e-9 and abs(yc - 7) < 1e-9
    assert np.isnan(qa.centroid(np.full((5, 5), np.nan))[0])
