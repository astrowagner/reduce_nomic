#!/usr/bin/env python3
"""Time one KLIP-TPE card job alone and with several copies at once, and check it against the CPU.

The klip-tpe dev session's card-idle analysis of 2026-11-28 could not tell whether one bin-1 job
fills the card, and asked for "the same bin-1 card job alone and with 2, 4 and 6 at once". This
script makes that measurement. It rebuilds a finished run's reducer as the run built it
(``edge_fix_prototype.build_reducer``, which reproduces outerB's images to the bit), takes one
annulus' winner with the bin set to 1 (``--bin``), and makes one partition's reduction through
klip-tpe's card reducer (``klip_tpe.gpu_reducer.GPUKLIPReducer.from_cpu``, as the run's card
factory does) the way a card worker does (``klip_tpe.parallel._card_worker_main``): in forked
processes that set ``CUDA_VISIBLE_DEVICES``, warm up, hold their CuPy memory pool to their share of
the card and give its cache back after each job. For each number of processes in ``--levels`` it
times ``--repeats`` jobs in each process after one untimed warm-up job, every process starting at
once, while ``nvidia-smi`` logs the card.

The card workers are separate processes, each with its own CUDA context. Without NVIDIA's
Multi-Process Service (MPS) the GPU time-slices between contexts, and work from different contexts
does not run on its compute engine at the same time (NVIDIA, MPS documentation, "Architecture"):
only the processes' host-side work overlaps. If g is the fraction of one job's time t_1 during which
it holds the card, k processes reach at most min(k / t_1, 1 / (g t_1)) jobs a second, so the highest
throughput measured gives g <= 1 / (t_1 x throughput); the bound is reached once the throughput stops
rising with k. g near 1 is the analysis' "shared" card, a small g its "room". The script records
whether an MPS daemon is running, under which kernels of different processes can share the card.

``nvidia-smi``'s ``utilization.gpu`` is the share of each sample period during which any kernel ran,
so it shows the card idle but not how full its multiprocessors are; the job times decide.

After the levels, the same request is reduced once on the CPU by the partition's own reducer
(``KLIPReducer.reduce``), and the card's image is compared with it: the NaN footprint pixel by pixel,
and the largest difference over the pixels finite in both, in units of the CPU image's robust sigma.
Every card job's image is hashed, so the report also says whether the card gave the same bits every
time. The check passes, as klip-tpe's ``scripts/check_gpu_reducer.py`` does, when the footprints match,
every difference is within 1e-3 sigma and every card image is the same.

Usage
-----
python card_bench.py --kt-src DIR --run-dir RUN --inputs DIR --annulus N --device UUID --out DIR
    [--partition P] [--bin 1] [--kind {inj,clean}] [--levels 1 2 4 6] [--repeats 6]
    [--smi-interval 1] [--cpu-threads 8] [--no-cpu-check] [--param KEY=VALUE]... [--allow-busy]
    [--backend {cupy,numpy}]

``--kt-src`` is a directory holding the ``klip_tpe`` package (``da28d06`` or later: a checkout, or a
copy made with ``git archive`` beside a ``KLIP_TPE_COMMIT`` file naming its commit), ``--run-dir`` the
finished run, ``--inputs`` its input folder (with ``manifest.json``), N the annulus counted from 1,
``--device`` the card as ``CUDA_VISIBLE_DEVICES`` and ``nvidia-smi -i`` take it (its UUID, so both
agree on the card). The script refuses to start when ``nvidia-smi`` lists a compute process on the
card, so it neither slows a running search nor times jobs that share the card with one;
``--allow-busy`` overrides. ``--backend numpy`` runs the same chain on the host, for a dry run where
there is no card. It reads the run and its inputs only, and writes into ``--out`` alone.

Outputs (in ``--out``)
----------------------
card_bench.json : file
    The set-up (command line, card, driver, CUDA and CuPy versions, compute mode, MPS, klip-tpe
    commit, the job), every timed job, each level's summary, the bound on g and the CPU check.
card_bench_jobs.csv : file
    One row per timed job: level, process, job, start (s after the level's first start), seconds
    and the image's SHA-1.
card_bench.txt : file
    The summary printed at the end.
card_bench.png : file
    Seconds per job and jobs per second against the jobs at once, with the room and fully serial
    cases.
smi_kK.csv : file
    ``nvidia-smi``'s samples of the card during level K (not with ``--smi-interval 0`` or the NumPy
    backend).
"""

import argparse
import csv
import hashlib
import json
import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

#: The fraction of the card's memory the processes' pools are held to together, as klip-tpe's
#: ``klip_tpe.parallel.CARD_MEMORY_FRACTION`` (read from the package when it has one).
CARD_MEMORY_FRACTION = 0.9

#: The largest card-against-CPU difference, in units of the CPU image's robust sigma, that passes.
PASS_SIGMA = 1e-3

#: What ``nvidia-smi`` logs of the card during each level.
SMI_FIELDS = ("timestamp", "index", "uuid", "name", "utilization.gpu", "utilization.memory",
              "memory.used", "memory.total", "power.draw", "clocks.sm", "temperature.gpu")

#: Seconds a process may take to warm up and make its untimed job, and the parent to wait for a level.
WARM_TIMEOUT = 1800.0


# ----------------------------------------------------------------------------- the job

def image_sha1(img):
    """Return the SHA-1 of an image's bytes as float32, NaN included.

    Parameters
    ----------
    img : ndarray
        The image.

    Returns
    -------
    str
        The hexadecimal digest.
    """
    return hashlib.sha1(np.ascontiguousarray(img, dtype=np.float32).tobytes()).hexdigest()


def partition_frames(inputs, names):
    """Return the number of frames of each partition's cube, from the FITS headers.

    Parameters
    ----------
    inputs : str
        The run's input folder, with ``manifest.json``.
    names : sequence of str
        The partitions.

    Returns
    -------
    dict
        Frames by partition name.
    """
    from astropy.io import fits
    man = json.load(open(os.path.join(inputs, "manifest.json")))
    cubes = {p["name"]: os.path.join(inputs, os.path.basename(p["cube"])) for p in man["partitions"]}
    return {n: int(fits.getheader(cubes[n])["NAXIS3"]) for n in names}


def build_job(a):
    """Rebuild the run's reducer for one partition and the request of its winner's job.

    Parameters
    ----------
    a : argparse.Namespace
        The parsed command line (``kt_src``, ``run_dir``, ``inputs``, ``annulus``, ``partition``,
        ``bin``, ``kind``, ``param``).

    Returns
    -------
    job : dict
        ``cpu`` (the partition's ``KLIPReducer``), ``card`` (its ``GPUKLIPReducer``), ``request``
        (the ``ReductionRequest``), ``partition``, ``winner`` (the evaluation's index), ``params``
        (the request's parameters), ``frames`` (the partition's frames), ``shape`` (the image's shape)
        and ``zone`` (the annulus' radii, px).

    Raises
    ------
    SystemExit
        If the partition is not one of the winner's, or the card reducer would not take the request.
    """
    sys.path.insert(0, a.kt_src)
    sys.path.insert(0, HERE)
    import edge_fix_prototype as efp
    from klip_tpe.gpu_reducer import GPUKLIPReducer
    from klip_tpe.reducer import ReductionRequest
    setup = efp.run_setup(a.run_dir)
    rec = efp.load_winner(a.run_dir, a.annulus)
    selected = list(rec["config"]["selected"])
    frames = partition_frames(a.inputs, selected)
    pid = a.partition or max(selected, key=lambda n: (frames[n], n))
    if pid not in selected:
        raise SystemExit(f"{pid} is not one of the winner's partitions ({', '.join(selected)})")
    pr = efp.build_reducer(a.inputs, setup, [pid], 1)
    extra = efp.parse_params(a.param)
    if a.bin:
        extra["bin"] = int(a.bin)
    cfg = efp.winner_config(rec, setup, [pid], extra)
    srcs = efp.sources_of(rec) if a.kind == "inj" else None
    req = ReductionRequest(cfg.params_for(pid), pr.scaled_sources(srcs, pid), False, f"card_bench_{pid}", threads=1)
    cpu = pr.reducers[pid]
    card = GPUKLIPReducer.from_cpu(cpu)
    if a.backend != "cupy":
        card.backend_name = a.backend
    why = card.refusal(req)
    if why is not None:
        raise SystemExit(f"the card reducer would send this request to the CPU ({why})")
    return {"cpu": cpu, "card": card, "request": req, "partition": pid, "winner": int(rec["index"]),
            "params": {k: v for k, v in sorted(dict(req.params).items())}, "frames": frames[pid],
            "shape": list(np.shape(cpu.data.cube)[1:]), "zone": [float(v) for v in rec["meta"]["zone"]]}


# ----------------------------------------------------------------------------- the card

def run_text(cmd):
    """Run a command and return its standard output, or None if it fails or is missing.

    Parameters
    ----------
    cmd : sequence of str
        The command and its arguments.

    Returns
    -------
    str or None
        The output.
    """
    try:
        return subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def card_state(device):
    """Return what ``nvidia-smi`` says of the card, the compute processes on it and whether MPS runs.

    Parameters
    ----------
    device : str
        The card, as ``nvidia-smi -i`` takes it.

    Returns
    -------
    dict
        ``uuid``, ``name``, ``compute_mode``, ``driver``, ``memory_total_mib`` (None where
        ``nvidia-smi`` gave nothing), ``processes`` (``[gpu_uuid, pid, name, used MiB]`` of each
        compute process on the card), ``mps`` (True when an ``nvidia-cuda-mps-control`` or ``-server``
        process runs; the bench's processes use it only if they share its ``CUDA_MPS_PIPE_DIRECTORY``)
        and ``mps_pipe`` (this environment's ``CUDA_MPS_PIPE_DIRECTORY``, or None).
    """
    out = {"uuid": None, "name": None, "compute_mode": None, "driver": None, "memory_total_mib": None,
           "processes": [], "mps": False, "mps_pipe": None}
    txt = run_text(["nvidia-smi", "-i", str(device), "--query-gpu=uuid,name,compute_mode,driver_version,memory.total",
                    "--format=csv,noheader,nounits"])
    if txt and txt.strip():
        f = [v.strip() for v in txt.strip().splitlines()[0].split(",")]
        out.update(uuid=f[0], name=f[1], compute_mode=f[2], driver=f[3], memory_total_mib=f[4])
    apps = run_text(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                     "--format=csv,noheader,nounits"])
    for line in (apps or "").splitlines():
        f = [v.strip() for v in line.split(",")]
        if len(f) >= 4 and out["uuid"] is not None and f[0] == out["uuid"]:
            out["processes"].append(f[:4])
    for name in ("nvidia-cuda-mps-control", "nvidia-cuda-mps-server"):
        if run_text(["pgrep", "-x", name]) is not None:
            out["mps"] = True
    out["mps_pipe"] = os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
    return out


class SmiLog:
    """``nvidia-smi`` logging the card to a CSV file while a level runs.

    Parameters
    ----------
    path : str
        The CSV file, written with a header line.
    device : str
        The card, as ``nvidia-smi -i`` takes it.
    interval : float
        Seconds between samples; 0 logs nothing.

    Attributes
    ----------
    proc : subprocess.Popen or None
        The ``nvidia-smi`` process while it runs.
    """

    def __init__(self, path, device, interval):
        self.path, self.device, self.interval = path, str(device), float(interval)
        self.proc = None
        self._f = None

    def __enter__(self):
        """Start ``nvidia-smi``, unless the interval is 0 or it is missing.

        Returns
        -------
        SmiLog
            Itself.
        """
        if self.interval > 0 and shutil.which("nvidia-smi"):
            self._f = open(self.path, "x")
            self._f.write(",".join(SMI_FIELDS) + "\n")
            self._f.flush()
            ms = max(int(round(self.interval * 1000)), 100)
            self.proc = subprocess.Popen(["nvidia-smi", "-i", self.device, f"--query-gpu={','.join(SMI_FIELDS)}",
                                          "--format=csv,noheader,nounits", f"--loop-ms={ms}"],
                                         stdout=self._f, stderr=subprocess.DEVNULL)
        return self

    def __exit__(self, *exc):
        """Stop ``nvidia-smi`` and close the file.

        Parameters
        ----------
        *exc : tuple
            The exception, if any (not suppressed).

        Returns
        -------
        bool
            False.
        """
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self._f is not None:
            self._f.close()
        return False


def smi_utilization(path):
    """Return the mean and the samples of ``utilization.gpu`` in an ``SmiLog`` file.

    Parameters
    ----------
    path : str
        The CSV file.

    Returns
    -------
    mean : float or None
        The mean utilization, percent; None without samples.
    n : int
        Number of samples.
    """
    if not os.path.exists(path):
        return None, 0
    vals = []
    with open(path) as f:
        for row in csv.DictReader(f, skipinitialspace=True):
            try:
                vals.append(float(row["utilization.gpu"]))
            except (KeyError, TypeError, ValueError):
                continue
    return (float(np.mean(vals)) if vals else None), len(vals)


# ----------------------------------------------------------------------------- the levels

def bench_worker(card, req, k, index, repeats, device, fraction, barrier, outq, send_image):
    """Run one process of a level: warm up as a card worker does, make one untimed job, then time jobs.

    Parameters
    ----------
    card : klip_tpe.gpu_reducer.GPUKLIPReducer
        The card reducer, built in the parent (no CUDA context yet).
    req : klip_tpe.reducer.ReductionRequest
        The job.
    k : int
        Number of processes in the level, which share the card's memory.
    index : int
        This process' index in the level.
    repeats : int
        Number of timed jobs.
    device : str or None
        ``CUDA_VISIBLE_DEVICES`` for this process; None leaves the environment's.
    fraction : float
        Fraction of the card's memory the level's pools are held to together.
    barrier : multiprocessing.Barrier
        Where the level's processes wait for each other before the timed jobs.
    outq : multiprocessing.Queue
        Queue of the messages to the parent.
    send_image : bool
        Whether to send the untimed job's image to the parent.

    Returns
    -------
    None
        Puts ``("ready", index, info, cap, seconds, sha1, image or None)`` after the untimed job, or
        ``("failed", index, why)``, then ``("done", index, jobs)`` with each timed job's
        ``(job, start epoch s, seconds, sha1)``.
    """
    try:
        from klip_tpe.parallel import pin_blas
        pin_blas()
    except Exception:  # noqa: BLE001 - older klip-tpe: BLAS left as it is
        pass
    if device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(device)   # this process only, before CUDA loads
    try:
        info = card.warm()
        cap = card.limit_memory(k, fraction)
        t = time.perf_counter()
        res = card.reduce(req)
        img = np.asarray(res.image)
        dt = time.perf_counter() - t
        card.after_job()
        if (res.meta or {}).get("device") == "cpu":
            raise RuntimeError("the card reducer made the job on the CPU")
        outq.put(("ready", index, info, cap, dt, image_sha1(img), img if send_image else None))
    except BaseException as exc:  # noqa: BLE001 - the parent reports it
        outq.put(("failed", index, f"{type(exc).__name__}: {exc}"))
        barrier.abort()
        return
    try:
        barrier.wait(timeout=WARM_TIMEOUT)
    except threading.BrokenBarrierError:
        return
    jobs = []
    try:
        for j in range(int(repeats)):
            t0 = time.time()
            p0 = time.perf_counter()
            img = np.asarray(card.reduce(req).image)
            card.after_job()
            jobs.append((j, t0, time.perf_counter() - p0, image_sha1(img)))
    except BaseException as exc:  # noqa: BLE001
        outq.put(("failed", index, f"{type(exc).__name__}: {exc}"))
        return
    outq.put(("done", index, jobs))


def run_level(job, k, repeats, device, fraction, send_image=False):
    """Run one level: k forked processes time the job together.

    Parameters
    ----------
    job : dict
        The job (`build_job`).
    k : int
        Number of processes.
    repeats : int
        Timed jobs in each process.
    device : str or None
        ``CUDA_VISIBLE_DEVICES`` for the processes.
    fraction : float
        Fraction of the card's memory the processes' pools are held to together.
    send_image : bool, default False
        Whether process 0 sends its untimed job's image back.

    Returns
    -------
    dict
        ``k``, ``ready`` (each process' ``info``, ``cap`` bytes, warm-up ``seconds`` and ``sha1``),
        ``jobs`` (``[process, job, start epoch s, seconds, sha1]`` rows), ``errors`` (messages) and
        ``image`` (process 0's untimed image, with ``send_image``, else None).
    """
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    outq = ctx.Queue()
    barrier = ctx.Barrier(k)
    procs = [ctx.Process(target=bench_worker, daemon=True,
                         args=(job["card"], job["request"], k, i, repeats, device, fraction, barrier, outq,
                               send_image and i == 0)) for i in range(k)]
    for p in procs:
        p.start()
    out = {"k": k, "ready": {}, "jobs": [], "errors": [], "image": None}
    pending = set(range(k))
    deadline = time.time() + WARM_TIMEOUT + 60.0 * max(repeats, 1) * k
    while pending and time.time() < deadline:
        try:
            msg = outq.get(timeout=5.0)
        except queue.Empty:
            if not any(p.is_alive() for p in procs):
                break
            continue
        kind, i = msg[0], msg[1]
        if kind == "ready":
            _, _, info, cap, dt, sha, img = msg
            out["ready"][i] = {"info": info, "cap": cap, "seconds": dt, "sha1": sha}
            if img is not None:
                out["image"] = img
        elif kind == "failed":
            out["errors"].append(f"process {i}: {msg[2]}")
            pending.discard(i)
        elif kind == "done":
            out["jobs"] += [[i, j, t0, dt, sha] for j, t0, dt, sha in msg[2]]
            pending.discard(i)
    if pending:
        out["errors"].append(f"no result from processes {sorted(pending)} (timed out or died)")
    for p in procs:
        p.join(timeout=30)
        if p.is_alive():
            p.terminate()
    return out


def summarize_level(rows, k):
    """Return a level's timing summary from its timed jobs.

    Parameters
    ----------
    rows : sequence of sequence
        The level's ``[process, job, start epoch s, seconds, sha1]`` rows.
    k : int
        Number of processes.

    Returns
    -------
    dict
        ``k``, ``jobs``, ``median_s``, ``p16_s`` and ``p84_s`` (seconds per job), ``span_s`` (first
        start to last end) and ``throughput`` (jobs a second over the span); the times are None
        without jobs.
    """
    if not rows:
        return {"k": k, "jobs": 0, "median_s": None, "p16_s": None, "p84_s": None, "span_s": None,
                "throughput": None}
    dt = np.array([r[3] for r in rows], float)
    t0 = np.array([r[2] for r in rows], float)
    span = float(np.max(t0 + dt) - np.min(t0))
    return {"k": k, "jobs": len(rows), "median_s": float(np.median(dt)), "p16_s": float(np.percentile(dt, 16)),
            "p84_s": float(np.percentile(dt, 84)), "span_s": span,
            "throughput": float(len(rows) / span) if span > 0 else None}


def serial_bound(levels):
    """Return the bound on the fraction of one job during which it holds the card.

    With g that fraction and t_1 one job's time alone, k processes reach at most min(k / t_1,
    1 / (g t_1)) jobs a second, so g <= 1 / (t_1 x the highest throughput measured).

    Parameters
    ----------
    levels : sequence of dict
        The levels' summaries (`summarize_level`), one of them with ``k`` 1.

    Returns
    -------
    g_max : float or None
        The bound, at most 1; None without a level of 1, without throughputs or with one level only.
    saturated : bool
        Whether the highest level's throughput is within 10 % of the level below it, so that the bound
        is close to g itself rather than only an upper limit.
    """
    by_k = {s["k"]: s for s in levels if s.get("throughput")}
    if 1 not in by_k or by_k[1]["median_s"] is None or len(by_k) < 2:
        return None, False
    t1 = by_k[1]["median_s"]
    best = max(s["throughput"] for s in by_k.values())
    ks = sorted(by_k)
    saturated = len(ks) >= 2 and by_k[ks[-1]]["throughput"] <= 1.1 * by_k[ks[-2]]["throughput"]
    return float(min(1.0 / (t1 * best), 1.0)), bool(saturated)


# ----------------------------------------------------------------------------- the CPU check

def robust_sigma(v):
    """Return 1.4826 times the median absolute deviation of the finite values.

    Parameters
    ----------
    v : ndarray
        The values.

    Returns
    -------
    float
        The robust sigma; NaN without finite values.
    """
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def compare_images(card_img, cpu_img):
    """Compare the card's image with the CPU's: NaN footprint and differences in sigma.

    Parameters
    ----------
    card_img : ndarray, shape (ny, nx)
        The card's image; ny and nx are the image's rows and columns.
    cpu_img : ndarray, shape (ny, nx)
        The CPU's image of the same request.

    Returns
    -------
    dict
        ``finite_cpu`` and ``finite_card`` (pixels finite in each), ``footprint_differs`` (pixels
        finite in one only), ``sigma`` (robust sigma of the CPU image), ``max_sigma`` and
        ``p999_sigma`` (largest and 99.9th-percentile difference over the pixels finite in both, in
        sigma) and ``max_abs`` (the largest difference).

    Raises
    ------
    ValueError
        If the shapes differ.
    """
    a = np.asarray(card_img, float)
    b = np.asarray(cpu_img, float)
    if a.shape != b.shape:
        raise ValueError(f"shapes {a.shape} and {b.shape}")
    fa, fb = np.isfinite(a), np.isfinite(b)
    both = fa & fb
    sig = robust_sigma(b)
    d = np.abs(a[both] - b[both])
    return {"finite_cpu": int(fb.sum()), "finite_card": int(fa.sum()), "footprint_differs": int((fa ^ fb).sum()),
            "sigma": sig, "max_abs": float(d.max()) if d.size else None,
            "max_sigma": float(d.max() / sig) if d.size and sig > 0 else None,
            "p999_sigma": float(np.percentile(d, 99.9) / sig) if d.size and sig > 0 else None}


# ----------------------------------------------------------------------------- the report

def kt_commit(kt_src):
    """Return the klip-tpe commit of the package directory, or None.

    A copy made with ``git archive`` carries its commit in a ``KLIP_TPE_COMMIT`` file; a checkout is
    asked with git, but only when ``kt_src`` is the repository's own top level, so a folder inside some
    other repository does not report that repository's commit.

    Parameters
    ----------
    kt_src : str
        The directory holding the ``klip_tpe`` package.

    Returns
    -------
    str or None
        The commit's hash: the file's first line, or git's, with "+dirty" when the checkout has
        changes to tracked files.
    """
    stamp = os.path.join(kt_src, "KLIP_TPE_COMMIT")
    if os.path.isfile(stamp):
        with open(stamp) as f:
            line = f.readline().strip()
        return line or None
    top = run_text(["git", "-C", kt_src, "rev-parse", "--show-toplevel"])
    if not top or os.path.realpath(top.strip()) != os.path.realpath(kt_src):
        return None
    sha = run_text(["git", "-C", kt_src, "rev-parse", "HEAD"])
    if not sha:
        return None
    dirty = run_text(["git", "--no-optional-locks", "-C", kt_src, "status", "--porcelain", "--untracked-files=no"])
    return sha.strip() + ("+dirty" if dirty and dirty.strip() else "")


def summary_lines(rep):
    """Return the report's summary as text lines.

    Parameters
    ----------
    rep : dict
        The report (`main`'s ``card_bench.json``).

    Returns
    -------
    list of str
        The lines.
    """
    j, c = rep["job"], rep["card"]
    if rep["backend"] == "cupy":
        mps = "an MPS daemon running" if c.get("mps") else "no MPS daemon"
        card = (f"card {c.get('name')} {c.get('uuid')}, driver {c.get('driver')}, compute mode {c.get('compute_mode')}, "
                f"{mps} (CUDA_MPS_PIPE_DIRECTORY {c.get('mps_pipe') or 'unset'})")
    else:
        card = f"no card: the card reducer's chain on the host ({rep['backend']} backend, a dry run)"
    lines = [f"card bench {rep['started']} on {rep['host']}: klip-tpe {rep['klip_tpe']}", card,
             f"job: annulus {j['annulus']} winner {j['winner']}, {j['partition']} ({j['frames']} frames, "
             f"image {j['shape'][0]}x{j['shape'][1]}), bin {j['params'].get('bin')}, k_klip {j['params'].get('k_klip')}, "
             f"n_ang {j['params'].get('n_ang')}, {j['kind']}, zone {j['zone'][0]:.1f}-{j['zone'][1]:.1f} px"]
    t1 = None
    for s in rep["levels"]:
        if s["k"] == 1:
            t1 = s["median_s"]
    for s, lv in zip(rep["levels"], rep["level_runs"]):
        if not s["jobs"]:
            lines.append(f"  {s['k']} at once: no timed jobs ({'; '.join(lv['errors']) or 'no result'})")
            continue
        speed = (f", x{s['throughput'] * t1:.2f} of one at a time" if t1 and s["throughput"] else "")
        util = f", nvidia-smi {lv['smi_mean']:.0f} % over {lv['smi_n']} samples" if lv.get("smi_mean") is not None else ""
        lines.append(f"  {s['k']} at once: {s['jobs']} job{'s' if s['jobs'] != 1 else ''}, {s['median_s']:.3f} s a job "
                     f"({s['p16_s']:.3f}-{s['p84_s']:.3f}), {s['throughput']:.3f} jobs/s{speed}{util}"
                     + (f"; errors: {'; '.join(lv['errors'])}" if lv["errors"] else ""))
    g, sat = rep["serial_bound"]
    if g is not None:
        lines.append(f"fraction of a job holding the card: g <= {g:.2f}"
                     + (" (throughput saturated: about g)" if sat else " (still rising: an upper limit)"))
    chk = rep.get("cpu_check")
    if chk:
        lines.append(f"CPU check: CPU {chk['cpu_s']:.1f} s with {chk['threads']} threads; footprint differs at "
                     f"{chk['footprint_differs']} pixels; max |card - CPU| {chk['max_sigma']:.2e} sigma "
                     f"(99.9 % {chk['p999_sigma']:.2e}); card images all the same: {chk['card_same']}; "
                     f"{'PASS' if chk['passed'] else 'FAIL'}")
    return lines


def plot_levels(path, rep):
    """Draw seconds per job and jobs per second against the jobs at once.

    Parameters
    ----------
    path : str
        The PNG file.
    rep : dict
        The report (`main`'s ``card_bench.json``).

    Returns
    -------
    None
        Writes ``path``.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lv = [s for s in rep["levels"] if s["jobs"]]
    one = [s for s in lv if s["k"] == 1]
    if not lv or not one:
        return
    t1 = one[0]["median_s"]
    ks = np.array([s["k"] for s in lv], float)
    kk = np.linspace(1, max(ks.max(), 2), 50)
    color = plt.get_cmap("viridis")(0.3)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), constrained_layout=True)
    med = np.array([s["median_s"] for s in lv])
    err = np.array([[s["median_s"] - s["p16_s"] for s in lv], [s["p84_s"] - s["median_s"] for s in lv]])
    ax = axes[0]
    ax.errorbar(ks, med, yerr=err, fmt="o-", color=color, ms=8, lw=2, capsize=4, label="Measured (16-84 %)")
    ax.plot(kk, np.full_like(kk, t1), "--", color="0.45", lw=1.5, label="Room on the Card")
    ax.plot(kk, kk * t1, ":", color="0.45", lw=1.5, label="Fully Serial")
    ax.set(title="Time per Job", xlabel="Jobs at Once", ylabel="Seconds per Job")
    ax.set_ylim(0, max(np.max(med + err[1]), ks.max() * t1) * 1.1)
    ax = axes[1]
    thr = np.array([s["throughput"] for s in lv])
    ax.plot(ks, thr, "o-", color=color, ms=8, lw=2, label="Measured")
    ax.plot(kk, kk / t1, "--", color="0.45", lw=1.5, label="Room on the Card")
    ax.plot(kk, np.full_like(kk, 1.0 / t1), ":", color="0.45", lw=1.5, label="Fully Serial")
    ax.set(title="Throughput", xlabel="Jobs at Once", ylabel="Jobs per Second")
    ax.set_ylim(0, max(thr.max(), max(ks) / t1) * 1.1)
    for ax in axes:
        ax.set_xticks(ks)
        for s in ax.spines.values():          # a closed box
            s.set_visible(True)
        ax.legend(loc="best", fontsize=9, frameon=False)
    j = rep["job"]
    where = rep["card"].get("name") or ("NumPy Dry Run" if rep["backend"] == "numpy" else rep["backend"])
    fig.suptitle(f"Card Jobs at Once: {j['partition']}, Bin {j['params'].get('bin')}, "
                 f"{'Injected' if j['kind'] == 'inj' else 'Clean'}, {where}")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def parse_args(argv=None):
    """Parse the command line.

    Parameters
    ----------
    argv : sequence of str or None, default None
        The arguments; None takes ``sys.argv[1:]``.

    Returns
    -------
    argparse.Namespace
        The parsed arguments.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kt-src", required=True, help="directory holding the klip_tpe package (da28d06 or later)")
    ap.add_argument("--run-dir", required=True, help="the finished run")
    ap.add_argument("--inputs", required=True, help="the run's input folder, with manifest.json")
    ap.add_argument("--annulus", type=int, required=True, help="annulus, counted from 1")
    ap.add_argument("--out", required=True, help="output folder (made; must not hold card_bench.json)")
    ap.add_argument("--device", default=None, help="the card's UUID, as CUDA_VISIBLE_DEVICES and nvidia-smi -i take it")
    ap.add_argument("--partition", default=None, help="the partition timed (default: the winner's with most frames)")
    ap.add_argument("--bin", type=int, default=1, help="the bin set on the job (0 keeps the winner's); default 1")
    ap.add_argument("--kind", choices=("inj", "clean"), default="inj", help="injected (the winner's sources) or clean")
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4, 6], help="processes at once, each level")
    ap.add_argument("--repeats", type=int, default=6, help="timed jobs in each process, each level")
    ap.add_argument("--smi-interval", type=float, default=1.0, help="seconds between nvidia-smi samples (0: none)")
    ap.add_argument("--cpu-threads", type=int, default=8, help="threads of the CPU reference job")
    ap.add_argument("--no-cpu-check", action="store_true", help="skip the CPU reference job")
    ap.add_argument("--param", action="append", default=[], help="reducer parameter KEY=VALUE on the job")
    ap.add_argument("--allow-busy", action="store_true", help="start even with compute processes on the card")
    ap.add_argument("--backend", choices=("cupy", "numpy"), default="cupy", help="numpy: a dry run on the host")
    a = ap.parse_args(argv)
    a.kt_src = os.path.abspath(a.kt_src)
    if not os.path.isfile(os.path.join(a.kt_src, "klip_tpe", "__init__.py")):
        ap.error(f"--kt-src {a.kt_src} holds no klip_tpe package (klip_tpe/__init__.py)")
    if a.backend == "cupy" and not a.device:
        ap.error("--device is required with the card: give its UUID (nvidia-smi -L lists them)")
    if 1 not in a.levels or any(k < 1 for k in a.levels):
        ap.error("--levels must hold 1 and positive numbers only")
    if a.repeats < 1:
        ap.error("--repeats must be at least 1")
    a.levels = sorted(set(a.levels))
    return a


def main(argv=None):
    """Run the bench: check the card is free, time the levels, check against the CPU, write the report.

    Parameters
    ----------
    argv : sequence of str or None, default None
        The command line; None takes ``sys.argv[1:]``.

    Returns
    -------
    int
        0 when every level timed its jobs and the CPU check passed (or was skipped), 1 otherwise.
    """
    a = parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    rep_path = os.path.join(a.out, "card_bench.json")
    if os.path.exists(rep_path):
        raise SystemExit(f"{rep_path} exists; give another --out")
    card = card_state(a.device) if a.backend == "cupy" else {"mps": None, "processes": []}
    if a.backend == "cupy":
        if card["uuid"] is None:
            raise SystemExit(f"nvidia-smi does not know the card {a.device!r}")
        if card["processes"] and not a.allow_busy:
            raise SystemExit(f"the card {card['name']} has compute processes: {card['processes']}; "
                             "wait until it is free, or give --allow-busy")
    job = build_job(a)
    fraction = CARD_MEMORY_FRACTION
    try:
        from klip_tpe.parallel import CARD_MEMORY_FRACTION as kt_fraction
        fraction = float(kt_fraction)
    except Exception:  # noqa: BLE001
        pass
    rep = {"command": [sys.executable, os.path.abspath(__file__)] + list(sys.argv[1:] if argv is None else argv),
           "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": socket.gethostname(),
           "klip_tpe": kt_commit(a.kt_src), "backend": a.backend, "card": card, "memory_fraction": fraction,
           "job": {"annulus": a.annulus, "winner": job["winner"], "partition": job["partition"], "kind": a.kind,
                   "frames": job["frames"], "shape": job["shape"], "zone": job["zone"],
                   "params": {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v))
                              for k, v in job["params"].items()}},
           "levels": [], "level_runs": []}
    print("\n".join(summary_lines(dict(rep, levels=[], level_runs=[], serial_bound=(None, False))) [:3]), flush=True)
    card_img = None
    for k in a.levels:
        with SmiLog(os.path.join(a.out, f"smi_k{k}.csv"), a.device, a.smi_interval if a.backend == "cupy" else 0):
            lv = run_level(job, k, a.repeats, a.device, fraction, send_image=(k == 1))
        if lv["image"] is not None:
            card_img = lv["image"]
        mean, n = smi_utilization(os.path.join(a.out, f"smi_k{k}.csv"))
        s = summarize_level(lv["jobs"], k)
        rep["levels"].append(s)
        rep["level_runs"].append({"k": k, "errors": lv["errors"], "smi_mean": mean, "smi_n": n,
                                  "ready": {str(i): r for i, r in sorted(lv["ready"].items())},
                                  "jobs": lv["jobs"]})
        print(f"  {k} at once: {s['jobs']} job{'s' if s['jobs'] != 1 else ''}"
              + (f", {s['median_s']:.3f} s a job, {s['throughput']:.3f} jobs/s" if s["jobs"] else "")
              + (f"; {lv['errors']}" if lv["errors"] else ""), flush=True)
    rep["serial_bound"] = serial_bound(rep["levels"])
    shas = {r[4] for lv in rep["level_runs"] for r in lv["jobs"]} | \
        {r["sha1"] for lv in rep["level_runs"] for r in lv["ready"].values()}
    ok = all(s["jobs"] == s["k"] * a.repeats for s in rep["levels"])
    if not a.no_cpu_check and card_img is not None:
        req = job["request"]
        req.threads = int(a.cpu_threads)
        t = time.perf_counter()
        cpu_img = np.asarray(job["cpu"].reduce(req).image)      # the partition's own CPU reducer
        cpu_s = time.perf_counter() - t
        chk = compare_images(card_img, cpu_img)
        chk.update(cpu_s=cpu_s, threads=int(a.cpu_threads), card_same=len(shas) == 1, card_images=len(shas))
        chk["passed"] = bool(chk["footprint_differs"] == 0 and chk["max_sigma"] is not None
                             and chk["max_sigma"] <= PASS_SIGMA and chk["card_same"])
        rep["cpu_check"] = chk
        ok = ok and chk["passed"]
    elif not a.no_cpu_check:
        rep["cpu_check"] = None
        ok = False
    rep["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with open(rep_path, "x") as f:
        json.dump(rep, f, indent=1)
    with open(os.path.join(a.out, "card_bench_jobs.csv"), "x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["level", "process", "job", "start_s", "seconds", "sha1"])
        for lv in rep["level_runs"]:
            t0 = min((r[2] for r in lv["jobs"]), default=0.0)
            for i, j, ts, dt, sha in sorted(lv["jobs"], key=lambda r: r[2]):
                w.writerow([lv["k"], i, j, f"{ts - t0:.4f}", f"{dt:.4f}", sha])
    lines = summary_lines(rep)
    with open(os.path.join(a.out, "card_bench.txt"), "x") as f:
        f.write("\n".join(lines) + "\n")
    plot_levels(os.path.join(a.out, "card_bench.png"), rep)
    print("\n".join(lines[3:]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
