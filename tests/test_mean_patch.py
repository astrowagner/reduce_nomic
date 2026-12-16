"""Tests of analysis/procyon4_pipeline_test_2026-12/mean_settings/make_patched_klip.py.

The patched copy of klip-tpe's package must reduce exactly as the original with ``MEAN_ORDER`` None, for
every setting of the two mean flags; with both flags and either order it must leave no constant level in
the residuals, where the original keeps minus the references' level; and the two orders must agree where
the means run over the same pixels, which the masked fit gives.  Skipped without the e9123c2 copy.
"""
import importlib
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "analysis", "procyon4_pipeline_test_2026-12", "mean_settings", "make_patched_klip.py")
SRC = os.environ.get("KLIP_TPE_E9123C2", "/home/claude/kt_e9123c2")

pytestmark = pytest.mark.skipif(not os.path.isfile(os.path.join(SRC, "klip_tpe", "klip.py")),
                                reason="needs the klip-tpe e9123c2 copy")


def load_klip(path):
    """Import ``klip_tpe.klip`` from a folder, apart from any other copy.

    Parameters
    ----------
    path : str
        Folder holding ``klip_tpe/``.

    Returns
    -------
    module : module
        Its ``klip_tpe.klip``.
    """
    for m in [k for k in sys.modules if k == "klip_tpe" or k.startswith("klip_tpe.")]:
        del sys.modules[m]
    sys.path.insert(0, path)
    try:
        return importlib.import_module("klip_tpe.klip")
    finally:
        sys.path.remove(path)


@pytest.fixture(scope="module")
def patched(tmp_path_factory):
    """Make the patched copy once and return its folder."""
    dst = str(tmp_path_factory.mktemp("kt") / "patched")
    subprocess.run([sys.executable, SCRIPT, SRC, dst], check=True, capture_output=True)
    return dst


def frames(level=0.0, nan=False, seed=3):
    """Make a small ADI sequence: a static pattern, noise and a constant level, NaN in a corner if asked.

    Parameters
    ----------
    level : float, default 0.0
        Constant added to every pixel.
    nan : bool, default False
        Whether to blank a corner block in the first frames.
    seed : int, default 3
        Seed of the noise.

    Returns
    -------
    cube : ndarray, shape (24, 48, 48)
        The frames.
    angles : ndarray, shape (24,)
        Their parallactic angles, degrees.
    """
    rng = np.random.default_rng(seed)
    n, s = 24, 48
    yy, xx = np.mgrid[0:s, 0:s]
    r = np.hypot(xx - s / 2, yy - s / 2)
    static = np.cos(r / 3.0)
    cube = static[None] + 0.3 * rng.normal(size=(n, s, s)) + level
    if nan:
        cube[:6, 30:40, 30:40] = np.nan
    return cube.astype(np.float64), np.linspace(-30.0, 40.0, n)


def reduce(klip, cube, angles, spat, temp, fast):
    """Run ``klip_annular`` on one zone with the given flags.

    Parameters
    ----------
    klip : module
        A ``klip_tpe.klip``.
    cube, angles : ndarray
        The frames and their angles.
    spat, temp : bool
        The two mean flags.
    fast : bool
        Whether to use the shared basis.

    Returns
    -------
    res : ndarray, shape of cube
        The residual frames.
    """
    p = klip.KLIPParams(k_klip=4, inrad=6.0, outrad=20.0, n_ang=1, fast=fast, angsep=0.0, anglemax=360.0,
                        n_min_ref=4, spat_mean=spat, temp_mean=temp, nan_fit="masked")
    out = klip.klip_annular(cube, angles, p, 15.0)
    return np.asarray(out[0], float)


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("nan", [False, True])
def test_order_none_is_the_original(patched, fast, nan):
    cube, ang = frames(level=5.0, nan=nan)
    orig = load_klip(SRC)
    a = {(s, t): reduce(orig, cube, ang, s, t, fast) for s in (False, True) for t in (False, True)}
    pk = load_klip(patched)
    pk.MEAN_ORDER = None
    for (s, t), ref in a.items():
        b = reduce(pk, cube, ang, s, t, fast)
        assert np.array_equal(np.isnan(ref), np.isnan(b))
        assert np.array_equal(ref[np.isfinite(ref)], b[np.isfinite(b)]), (s, t)


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("nan", [False, True])
def test_both_orders_remove_the_level_and_agree(patched, fast, nan):
    lo, hi = frames(level=0.0, nan=nan), frames(level=5.0, nan=nan)
    pk = load_klip(patched)
    res = {}
    for order in ("spat_temp", "temp_spat"):
        pk.MEAN_ORDER = order
        a = reduce(pk, lo[0], lo[1], True, True, fast)
        b = reduce(pk, hi[0], hi[1], True, True, fast)
        assert np.nanmax(np.abs(a - b)) < 1e-9, order
        res[order] = a
    assert np.nanmax(np.abs(res["spat_temp"] - res["temp_spat"])) < 1e-9
    pk.MEAN_ORDER = None
    a = reduce(pk, lo[0], lo[1], True, True, fast)
    b = reduce(pk, hi[0], hi[1], True, True, fast)
    assert np.nanmedian(b - a) < -4.0        # the original keeps minus the references' level
