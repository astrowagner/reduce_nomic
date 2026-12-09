#!/usr/bin/env python3
"""Time what the display's GIF costs: one frame, the GIF file, and a synthetic night with and without it.

The GIF's frames are taken in the display process from the canvas just drawn
(``reduce_nomic.display._gif_frame``), so the reduction itself does not wait for them; it waits
only for the final view, the GIF written with it. This tool measures those costs on the display's
own figure, the PNG-only view (``Agg``, the renderer behind the Tk window too), filled with
synthetic data that changes at each redraw:

* a redraw of the full view (``FigureCanvasAgg.draw``), for scale;
* one GIF frame from the drawn canvas (copy, resize to ``GIF_WIDTH``, palette, PNG);
* the GIF written from ``GIF_MAX_FRAMES`` such frames (``LiveView._gif_write``), and its size;
* with ``--night``, the wall time of reducing the test suite's synthetic night with the display
  on, the GIF off and then on (``REDUCE_NOMIC_DISPLAY_GIF`` 0 and 1, which the display process
  inherits), each in its own process.

Usage: bench_display_gif.py OUT_DIR [--frames N] [--night FRAMES]

Parameters
----------
OUT_DIR : str
    New folder for the GIF and, with ``--night``, the synthetic archives and products. It must
    not exist yet.
--frames : int, default 400 (``GIF_MAX_FRAMES``)
    Frames in the timed GIF.
--night : int, optional
    Raw frames of the synthetic night to reduce twice; off by default.

Returns
-------
stdout
    One line per measurement: the median and range over the repeats, in seconds, and the GIF's
    frame count and size.
OUT_DIR/bench.gif : file
    The timed GIF.
OUT_DIR/night_gif_off/, OUT_DIR/night_gif_on/ : folders
    [--night] Each run's synthetic archive and products, the display PNG (and GIF) among them.
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO]

#: the synthetic night's settings, as in tools/preview_display.py
NIGHT_CODE = r"""
import os, sys, time
sys.path[:0] = [{repo!r}, os.path.join({repo!r}, "tests")]
from reduce_nomic import display
assert display.GIF_ON == {gif!r}, "REDUCE_NOMIC_DISPLAY_GIF did not set GIF_ON"
from test_pipeline_synthetic import make_night
from reduce_nomic.config import load_settings
from reduce_nomic.pipeline import reduce
root = os.path.join({out!r}, "archive")
make_night(root, n={n})
over = {{"archive": root, "obj": "fakestar", "prebin": 5, "background_limit": 50000.0, "display": True}}
for cn in (1, 2):
    for pre in ("pre_", ""):
        over.update({{f"{{pre}}corr_thresh_{{cn}}": 0.5, f"{{pre}}noise_thresh_{{cn}}": 3, f"{{pre}}peak_thresh_{{cn}}": 0.5}})
st = load_settings("Fake_1", nights_json=os.path.join({out!r}, "none.json"), overrides=over)
t0 = time.time()
reduce(st, "left", workers=2, out_dir=os.path.join({out!r}, "out"))
print("REDUCE_S", time.time() - t0, flush=True)
"""


def feed(view, k: int, rng) -> None:
    """Give the view one step of synthetic data, different at each step.

    Parameters
    ----------
    view : reduce_nomic.display.LiveView
        The view.
    k : int
        Step number; it sets the frame numbers, the star image and the progress shown.
    rng : numpy.random.Generator
        Random numbers for the images.

    Returns
    -------
    None
        Every panel group has new data.
    """
    nums = np.arange(200 * k, 200 * k + 200)
    chop_a = (nums // 6) % 2 == 0
    ys = np.where(chop_a, 192, 320)
    view.add_states(nums, np.full(200, 150), ys, np.where(chop_a, "CHOP_A", "CHOP_B"), ys.astype(float),
                    skipped=3, snrs=np.full(200, 400.0))
    img = np.zeros((512, 512))
    img[21:190, 21:245] = rng.normal(size=(169, 224))
    img[140:150, 135 + k % 50:145 + k % 50] += 50.0
    view.show_chop_image(img, (140.0, 145.0 + k % 50), "CHOP_A", str(nums[-1]))
    view.show_chopsub(rng.normal(size=(512, 512)), rng.normal(size=(512, 512)), f"segment {k}")
    view.show_chunk(rng.normal(size=(200, 200)), {"chunk": k, "cn": 1, "corrs": [0.9] * 20, "noises": [1.0] * 20,
                                                  "peaks": [1.0] * 20, "bad": [3]},
                    {"corr": 0.5, "noise": 3.0, "peak": 0.5})
    view.show_progress("left split, align, center, pre-clean", k + 1, 1000, 10.0 * k, 100.0)


def spread(ts) -> str:
    """Format a list of times as their median and range.

    Parameters
    ----------
    ts : sequence of float
        Times in seconds.

    Returns
    -------
    text : str
        ``median X s (min-max)``.
    """
    return f"median {np.median(ts):.3f} s ({min(ts):.3f}-{max(ts):.3f}, {len(ts)} times)"


def main(argv=None) -> int:
    """Run the measurements and print them.

    Parameters
    ----------
    argv : list of str or None, default None
        Command line without the program name; None for ``sys.argv[1:]``.

    Returns
    -------
    status : int
        0 on success, 2 when OUT_DIR exists.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out_dir")
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--night", type=int, default=None)
    a = ap.parse_args(argv)
    if os.path.exists(a.out_dir):
        print(f"{a.out_dir} exists; give a new folder", file=sys.stderr)
        return 2
    os.makedirs(a.out_dir)
    os.environ.pop("DISPLAY", None)
    from reduce_nomic import display
    n_frames = int(a.frames or display.GIF_MAX_FRAMES)
    lines = []
    view = display.LiveView("Fake_1 left", os.path.join(a.out_dir, "bench.png"), log=lines.append)
    view.start_round("left_round0", "Y of Detected Star (Pixels)", 256.0, "UP-DOWN")
    rng = np.random.default_rng(1)
    t_draw, t_frame, frames = [], [], []
    for k in range(n_frames):
        feed(view, k, rng)
        for key in [g for g in view._draw if g in view._dirty]:
            view._draw[key]()
        view._dirty.clear()
        t0 = time.time()
        view.fig.canvas.draw()
        t1 = time.time()
        frames.append(display._gif_frame(view.fig.canvas.buffer_rgba()))
        t2 = time.time()
        if k < 30:                     # the draws and frames of the first 30 steps are enough to time
            t_draw.append(t1 - t0)
            t_frame.append(t2 - t1)
    print(f"redraw of the full view ({display.PANEL_PX[0]} x {display.PANEL_PX[1]} px): {spread(t_draw)}")
    print(f"one GIF frame from the drawn canvas: {spread(t_frame)}; "
          f"{np.mean([len(f) for f in frames]) / 1e3:.0f} kB kept per frame")
    view._gif_frames = frames
    view.gif = os.path.join(a.out_dir, "bench.gif")
    t0 = time.time()
    view._gif_write()
    print(f"the GIF of {len(frames)} frames: {time.time() - t0:.1f} s, "
          f"{os.path.getsize(view.gif) / 1e6:.1f} MB")
    if a.night:
        for gif in (False, True):
            out = os.path.join(a.out_dir, f"night_gif_{'on' if gif else 'off'}")
            os.makedirs(out)
            code = NIGHT_CODE.format(repo=REPO, gif=gif, out=out, n=int(a.night))
            env = {k: v for k, v in os.environ.items() if k != "DISPLAY"}
            env["REDUCE_NOMIC_DISPLAY_GIF"] = "1" if gif else "0"
            t0 = time.time()
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=out, env=env)
            wall = time.time() - t0
            red = [ln for ln in r.stdout.splitlines() if ln.startswith("REDUCE_S ")]
            if r.returncode != 0 or not red:
                print(r.stderr[-2000:], file=sys.stderr)
                return 1
            gif_line = [ln for ln in r.stdout.splitlines() if "display: GIF " in ln]
            if gif_line and not gif:
                print("a GIF was written with REDUCE_NOMIC_DISPLAY_GIF=0", file=sys.stderr)
                return 1
            print(f"synthetic night of {a.night} frames, display on, GIF {'on' if gif else 'off'}: reduce() "
                  f"{float(red[0].split()[1]):.1f} s, process {wall:.1f} s"
                  + (f"; {gif_line[0].strip()}" if gif_line else ""))
    import matplotlib.pyplot as plt
    plt.close("all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
