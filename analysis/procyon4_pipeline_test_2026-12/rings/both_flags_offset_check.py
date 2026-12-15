"""Show what klip-tpe's in-house KLIP leaves in the residuals with both mean flags on.

With ``spat_mean`` and ``temp_mean`` both on, klip-tpe ``e9123c2``'s ``klip_annular`` forms the KL modes
from references centered both ways, so every mode has zero mean over the zone, but centers each target
on its own zone mean and then on the references' raw mean frame.  The target then keeps minus the
references' mean level over the zone, which no mode can take out.  This script shows it on synthetic
frames: a constant level plus a static pattern plus noise, reduced with each of the four flag settings,
and the mean over the zone of each residual frame.

Usage
-----
python3 both_flags_offset_check.py [LEVEL]

Parameters
----------
LEVEL : float, default 5.0
    The frames' constant level, in the frames' units.

Returns
-------
None
    Prints, per flag setting, the residual frames' zone mean (its average and spread over the 24
    frames) and the residuals' rms in the zone.
"""
import sys

import numpy as np


def main(argv):
    """Reduce the synthetic frames with each flag setting and print the residual levels.

    Parameters
    ----------
    argv : list of str
        The command line without the program name.

    Returns
    -------
    None
        Prints one line per setting.
    """
    from klip_tpe.klip import KLIPParams, klip_annular
    level = float(argv[0]) if argv else 5.0
    rng = np.random.default_rng(0)
    n, s = 24, 81
    yy, xx = np.mgrid[0:s, 0:s]
    r = np.hypot(xx - 40.0, yy - 40.0)
    static = 0.5 * np.cos(r / 2.0) + 0.3 * np.cos(3 * np.arctan2(yy - 40.0, xx - 40.0))
    cube = (level + static[None] + 0.05 * rng.normal(size=(n, s, s))).astype(np.float32)
    angles = np.linspace(0.0, 60.0, n)
    zone = (r >= 10) & (r < 30)
    for sm, tm in ((False, False), (True, False), (False, True), (True, True)):
        kp = KLIPParams(k_klip=5, inrad=10, outrad=30, n_ang=1, spat_mean=sm, temp_mean=tm)
        res = np.asarray(klip_annular(cube, angles, kp, 4.0)[0], float)
        m = np.nanmean(res[:, zone], axis=1)
        print(f"spat_mean={sm!s:5s} temp_mean={tm!s:5s}: residual zone mean per frame {m.mean():+.4f} "
              f"(spread {m.std():.4f}); residual rms {np.nanstd(res[:, zone]):.4f}")


if __name__ == "__main__":
    main(sys.argv[1:])
