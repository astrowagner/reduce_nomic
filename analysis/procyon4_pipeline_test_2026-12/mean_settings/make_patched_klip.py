"""Copy klip-tpe's package and patch its in-house KLIP so that both mean flags can be done in either order.

klip-tpe ``e9123c2`` (and ``945cbc8``) centers a target with both ``spat_mean`` and ``temp_mean`` on its
own zone mean and then on the references' raw mean frame, while the KL modes are built from references
centered both ways.  The target then keeps minus the references' zone-mean level
(``rings/both_flags_offset_check.py``).  This script copies the ``klip_tpe`` package of a checkout and
changes ``klip.py`` so that a module variable picks how both flags are done:

* ``MEAN_ORDER = None`` (the default): the code as it was, the offset included;
* ``"spat_temp"``: each frame's own zone mean first, then the references' mean frame of the frames so
  centered, for the target and the modes alike;
* ``"temp_spat"``: the references' mean frame first, then each frame's own zone mean of what is left.

With one flag only, or none, the patched code does what the original does.  Every target centering of
the CPU code goes through one function (``_center_target``), and the modes' centering in
``_klip_basis_eig`` follows the same order.  Each replacement must match the original text exactly once.

Usage
-----
python3 make_patched_klip.py SRC_CHECKOUT DST_DIR

Parameters
----------
SRC_CHECKOUT : str
    A klip-tpe checkout, holding ``klip_tpe/``.
DST_DIR : str
    New folder; it must not exist.  The patched package goes in ``DST_DIR/klip_tpe``.

Returns
-------
None
    Writes ``DST_DIR/klip_tpe/`` (the copy, ``klip.py`` patched), ``DST_DIR/PATCH.diff`` (the unified diff
    of ``klip.py``) and ``DST_DIR/SOURCE.txt`` (the checkout and its commit).
"""
import difflib
import os
import shutil
import subprocess
import sys

#: The module variable and the centering function, put after the module's imports.
HEADER_ANCHOR = "import numpy as np\nfrom scipy import ndimage\n"
HEADER_ADD = '''
#: How a target and the KL modes are centered when both ``spat_mean`` and ``temp_mean`` are set (patch for the
#: NOMIC archive session's mean-setting test, reduce_nomic analysis/procyon4_pipeline_test_2026-12/mean_settings):
#: None keeps klip-tpe's own centering, "spat_temp" takes each frame's zone mean and then the references' mean
#: frame of the frames so centered, "temp_spat" the references' mean frame and then each frame's zone mean.
MEAN_ORDER = None


def _center_target(T, R, p):
    """Center a target's zone pixels as the KL modes were centered.

    Parameters
    ----------
    T : ndarray, shape (t, N)
        The t target frames' N zone pixels.
    R : ndarray, shape (m, N)
        The m reference frames' pixels, raw.
    p : KLIPParams
        The parameters, whose ``spat_mean`` and ``temp_mean`` are read.

    Returns
    -------
    T : ndarray, shape (t, N)
        The centered target, a new array.
    """
    if p.spat_mean and p.temp_mean and MEAN_ORDER in ("spat_temp", "temp_spat"):
        if MEAN_ORDER == "spat_temp":
            T = T - T.mean(axis=1, keepdims=True)
            return T - (R - R.mean(axis=1, keepdims=True)).mean(axis=0, keepdims=True)
        T = T - R.mean(axis=0, keepdims=True)
        return T - T.mean(axis=1, keepdims=True)
    if p.spat_mean:
        T = T - T.mean(axis=1, keepdims=True)
    if p.temp_mean:
        T = T - R.mean(axis=0, keepdims=True)
    return T
'''

#: (old text, new text) pairs, each to be found exactly once in klip.py.
REPLACEMENTS = [
    # the KL modes' centering
    ("""    if spat_mean:
        R = R - R.mean(axis=1, keepdims=True)
    if temp_mean:
        R = R - R.mean(axis=0, keepdims=True)
    M = R.shape[0]
""", """    if spat_mean and temp_mean and MEAN_ORDER == "temp_spat":
        R = R - R.mean(axis=0, keepdims=True)
        R = R - R.mean(axis=1, keepdims=True)
    else:
        if spat_mean:
            R = R - R.mean(axis=1, keepdims=True)
        if temp_mean:
            R = R - R.mean(axis=0, keepdims=True)
    M = R.shape[0]
"""),
    # the shared basis' masked fit
    ("""            T = Draw[ts][:, P]
            if p.spat_mean:
                T -= T.mean(axis=1, keepdims=True)
            if p.temp_mean:
                T -= R.mean(axis=0, keepdims=True)
""", """            T = _center_target(Draw[ts][:, P], R, p)
"""),
    # the shared basis on the zone without NaN
    ("""            T = D.copy()
            if p.spat_mean:
                T -= T.mean(axis=1, keepdims=True)
            if p.temp_mean:
                T -= R.mean(axis=0, keepdims=True)
""", """            T = _center_target(D.copy(), R, p)
"""),
    # each target's masked fit
    ("""        Star = T.copy()                   # the raw target, as the FM takes it below
        if p.spat_mean:
            T = T - T.mean()
        if p.temp_mean:
            T = T - R.mean(axis=0, keepdims=True)
""", """        Star = T.copy()                   # the raw target, as the FM takes it below
        T = _center_target(T, R, p)
"""),
    # each target on the zone without NaN
    ("""            Star = T.copy()               # raw target (the FM uses the un-adjusted stellar frame, L493)
            if p.spat_mean:
                T -= T.mean()
            if p.temp_mean:
                T -= R.mean(axis=0, keepdims=True)
""", """            Star = T.copy()               # raw target (the FM uses the un-adjusted stellar frame, L493)
            T = _center_target(T, R, p)
"""),
]


def patch_text(src):
    """Apply the header and the replacements to klip.py's text.

    Parameters
    ----------
    src : str
        The original text.

    Returns
    -------
    text : str
        The patched text.

    Raises
    ------
    ValueError
        If the anchor or an old text is not found exactly once.
    """
    if src.count(HEADER_ANCHOR) != 1:
        raise ValueError("the imports anchor is not found exactly once")
    out = src.replace(HEADER_ANCHOR, HEADER_ANCHOR + HEADER_ADD, 1)
    for i, (old, new) in enumerate(REPLACEMENTS):
        n = out.count(old)
        if n != 1:
            raise ValueError(f"replacement {i} matches {n} times")
        out = out.replace(old, new, 1)
    return out


def main(argv):
    """Copy and patch; see the module docstring.

    Parameters
    ----------
    argv : list of str
        The command line without the program name.

    Returns
    -------
    None
        Writes the files listed in the module docstring.
    """
    if len(argv) != 2:
        sys.exit(__doc__.split("Parameters")[0])
    src, dst = argv
    if os.path.exists(dst):
        sys.exit(f"{dst} exists")
    pkg = os.path.join(src, "klip_tpe")
    if not os.path.isfile(os.path.join(pkg, "klip.py")):
        sys.exit(f"{pkg} holds no klip.py")
    with open(os.path.join(pkg, "klip.py")) as f:
        orig = f.read()
    new = patch_text(orig)
    os.makedirs(dst)
    shutil.copytree(pkg, os.path.join(dst, "klip_tpe"), ignore=shutil.ignore_patterns("__pycache__"))
    with open(os.path.join(dst, "klip_tpe", "klip.py"), "w") as f:
        f.write(new)
    with open(os.path.join(dst, "PATCH.diff"), "w") as f:
        f.writelines(difflib.unified_diff(orig.splitlines(True), new.splitlines(True), "a/klip_tpe/klip.py",
                                          "b/klip_tpe/klip.py"))
    try:
        commit = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    with open(os.path.join(dst, "SOURCE.txt"), "w") as f:
        f.write(f"{os.path.abspath(src)} {commit or 'unknown commit'}\n")
    print(f"patched copy in {dst} from {src} ({commit or 'unknown commit'})")


if __name__ == "__main__":
    main(sys.argv[1:])
