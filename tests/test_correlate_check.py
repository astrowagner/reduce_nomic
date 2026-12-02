"""Tests of analysis/procyon7-8_2026-11/correlate_check.py with a stub klip_tpe package."""
import importlib.util
import os
import sys
import textwrap

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location(
    "correlate_check", os.path.join(HERE, "..", "analysis", "procyon7-8_2026-11", "correlate_check.py"))
cc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cc)

STUB = {
    "__init__.py": "",
    "metrics.py": """
        import numpy as np
        def gaussian_kernel(fwhm, size=None):
            return np.ones((5, 5))
        def matched_filter(img, fwhm, rules=None, rho=None):
            return np.where(np.isfinite(img), img, 0.0) * fwhm
    """,
    "products.py": """
        import numpy as np
        def snr_map(img, fwhm, **kw):
            return img / fwhm
        def noise_profile(img, fwhm, rmin, rmax, **kw):
            r = np.arange(rmin, rmax)
            return r, np.full(r.shape, np.nanstd(img))
    """,
}


@pytest.fixture
def stub_src(tmp_path, monkeypatch):
    """Write a stub klip_tpe package and keep sys.path and sys.modules as they were after the test.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest's temporary folder.
    monkeypatch : pytest.MonkeyPatch
        Restores ``sys.path`` and removes the stub's modules afterwards.

    Returns
    -------
    src : str
        The directory holding the stub package.
    klip_tpe/ : files
        The stub's ``__init__.py``, ``metrics.py`` and ``products.py`` under it.
    """
    src = tmp_path / "src"
    (src / "klip_tpe").mkdir(parents=True)
    for name, text in STUB.items():
        (src / "klip_tpe" / name).write_text(textwrap.dedent(text))
    monkeypatch.setattr(sys, "path", list(sys.path))
    for mod in [m for m in sys.modules if m == "klip_tpe" or m.startswith("klip_tpe.")]:
        monkeypatch.delitem(sys.modules, mod)
    yield str(src)
    for mod in [m for m in sys.modules if m == "klip_tpe" or m.startswith("klip_tpe.")]:
        del sys.modules[mod]


def _image(path, value=1.0):
    """Write a 16 x 16 FITS image with NaN outside a 6 x 6 block of data.

    Parameters
    ----------
    path : pathlib.Path
        The file to write.
    value : float, default 1.0
        The block's value.

    Returns
    -------
    path : str
        The file's path.
    path : file
        The image.
    """
    from astropy.io import fits
    img = np.full((16, 16), np.nan)
    img[5:11, 5:11] = value
    fits.writeto(path, img)
    return str(path)


def test_make_then_compare_same_and_different(stub_src, tmp_path):
    im = _image(tmp_path / "a.fits")
    a, b = str(tmp_path / "a.npz"), str(tmp_path / "b.npz")
    cc.make(stub_src, [im], 2.0, 1.0, 5.0, a)
    cc.make(stub_src, [im], 2.0, 1.0, 5.0, b)
    lines, ok = cc.compare(a, b)
    assert ok and lines[-1] == "5 arrays compared, 0 different or missing"
    with pytest.raises(SystemExit):
        cc.make(stub_src, [im], 2.0, 1.0, 5.0, a)            # refuses to overwrite
    c = str(tmp_path / "c.npz")
    cc.make(stub_src, [im], 2.5, 1.0, 5.0, c)                 # another FWHM changes the maps
    lines, ok = cc.compare(a, c)
    assert not ok
    assert any(ln.startswith("DIFFERENT 0_mf") for ln in lines)


def test_compare_counts_signed_zero_and_nan_by_bytes(tmp_path):
    x = np.array([0.0, np.nan, 1.0])
    y = np.array([-0.0, np.nan, 1.0])
    np.savez(tmp_path / "x.npz", m=x)
    np.savez(tmp_path / "y.npz", m=y)
    lines, ok = cc.compare(str(tmp_path / "x.npz"), str(tmp_path / "y.npz"))
    assert not ok and lines[0] == "DIFFERENT m: 1 of 3 elements"
    lines, ok = cc.compare(str(tmp_path / "x.npz"), str(tmp_path / "x.npz"))
    assert ok                                                 # NaN equals itself byte for byte


def test_box_fraction():
    img = np.full((20, 20), np.nan)
    img[8:12, 8:12] = 1.0                     # rows and columns 8-11
    # a 3 x 3 kernel reaches 2: the box is rows and columns 6-13, 8 x 8 of 20 x 20
    assert cc.box_fraction(img, (3, 3)) == pytest.approx(64 / 400)
    assert cc.box_fraction(np.full((5, 5), np.nan), (3, 3)) == 0.0
