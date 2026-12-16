"""Write the mean-setting test's summary as a Markdown table, one row per swap case and annulus.

Usage
-----
python3 summary_table.py SUMMARY_TXT OUT_MD

Parameters
----------
SUMMARY_TXT : str
    ``mean_settings_test.py``'s ``summary.txt``.
OUT_MD : str
    New Markdown file; it must not exist.

Returns
-------
None
    Writes OUT_MD: per case and annulus, the median S/N of the annulus' sources under ``none``, ``spat``,
    ``temp``, ``spat_temp`` (both, fixed) and ``both_e9123c2``, each with its median ratio to ``none``,
    and the clean image's ring rms under ``none`` and ``temp`` (1e-6 of the stellar peak).  Then, per
    setting, the median and range over the 16 case-annuli of the median ratio to ``none``.  Prints it.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mean_settings_figure import CASES, read_summary  # noqa: E402

#: The settings in the table, with their column names.
COLS = [("none", "None"), ("spat", "Spatial"), ("temp", "Temporal"), ("spat_temp", "Both"),
        ("both_e9123c2", "Both, `e9123c2`")]
#: Sources per annulus in the swap test's grid.
N_SRC = {1: 1, 2: 3, 3: 6, 4: 6}


def main(argv):
    """Write the table; see the module docstring.

    Parameters
    ----------
    argv : list of str
        The command line without the program name.

    Returns
    -------
    None
        Writes and prints the table.
    """
    if len(argv) != 2:
        sys.exit(__doc__.split("Parameters")[0])
    summary, out = argv
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    rows = read_summary(summary)
    head = "| Frames, winners | Annulus (sources) | " + " | ".join(c for _, c in COLS) + \
           " | Ring rms, none → temporal |"
    lines = [head, "|" + "---|" * (len(COLS) + 3)]
    for case, title in CASES:
        for a in (1, 2, 3, 4):
            if (case, a, "none") not in rows:
                continue
            cells = []
            for v, _ in COLS:
                r = rows[(case, a, v)]
                cells.append(f"{r['snr']:.1f}" if v == "none" else f"{r['snr']:.1f} ({r['ratio']:.2f})")
            ring = f"{rows[(case, a, 'none')]['ring'] * 1e6:.2f} → {rows[(case, a, 'temp')]['ring'] * 1e6:.2f}"
            lines.append(f"| {title} | {a} ({N_SRC[a]}) | " + " | ".join(cells) + f" | {ring} |")
    lines.append("")
    lines.append("Median ratio to none over the 16 case-annuli [range]:")
    for v, name in COLS[1:]:
        rat = np.array([rows[(c, a, v)]["ratio"] for c, _ in CASES for a in (1, 2, 3, 4) if (c, a, v) in rows])
        lines.append(f"- {name}: {np.median(rat):.3f} [{rat.min():.3f}, {rat.max():.3f}], n = {rat.size}")
    with open(out, "w") as fo:
        fo.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:])
