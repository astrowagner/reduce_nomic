"""Build the short Procyon_4 pipeline-test report (AASTeX 7, two columns) as a PDF.

The short report keeps the manuscript's layout, figures and tables, written in the first
person, but has no author names, no discussion, no references and a three-sentence abstract.
Its numbers from the two final curves, and the final-curves table, come from
``make_manuscript.values``; the winning-parameters table comes from the CSV that
``winning_parameters.py`` writes; the other numbers are typed from the project's records and
recomputations, which ``check_manuscript_numbers.py`` checks.

Usage
-----
python3 make_short_report.py IDL_PORT_CURVE PYNOMIC_CURVE PARAMS_CSV FIG_DIR AASTEX_DIR OUT_DIR [--commit HASH]

Parameters
----------
IDL_PORT_CURVE, PYNOMIC_CURVE : str
    Final ``contrast_curve.txt`` of the run on the IDL port's frames and of the run on
    pyNOMIC's frames.
PARAMS_CSV : str
    Each annulus' winning parameters in both runs, from ``winning_parameters.py`` (runs
    labeled ``idl_port`` and ``pynomic``).
FIG_DIR : str
    Folder with the four PDF figures that ``plot_manuscript_figures.py`` writes.
AASTEX_DIR : str
    Folder with ``aastex701.cls`` (AASTeX 7.0.1, from github.com/AASJournals/AASTeX7).
OUT_DIR : str
    New folder for the build; it must not exist.
--commit : str, optional
    The reduce_nomic commit to name in the runs-and-code paragraph; without it none is named.

Returns
-------
None
    Writes ``report.tex``, copies of the figures and class, the LaTeX log and ``report.pdf`` to
    OUT_DIR, and prints the page count and LaTeX's warnings.
"""
import csv
import os
import re
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from make_manuscript import FIGURES, fill, run, values  # noqa: E402
from plot_final_curves import read_final_curve  # noqa: E402

TEX = r"""%% Procyon_4 pipeline test, short report: KLIP-TPE on the IDL port's and pyNOMIC's reductions of one LBTI/NOMIC night.
%% Written by reduce_nomic analysis/procyon4_pipeline_test_2026-12/report/make_short_report.py: change that script, not this file.
\documentclass[twocolumn,twocolappendix]{aastex701}
\usepackage{amsmath}

\begin{document}

\title{KLIP-TPE on Two Reductions of One NOMIC Night of Procyon: IDL Port and pyNOMIC}
\shorttitle{KLIP-TPE on Two NOMIC Reductions}
\shortauthors{Procyon\_4 Pipeline Test}

\begin{abstract}
We ran the same KLIP-TPE optimization on two reductions of one LBTI/NOMIC night of Procyon that share
their frames and temporal bins: reduce\_nomic, our Python port of the IDL reduction (the IDL port), and
pyNOMIC. Inside 1\farcs5 the IDL port's frames reach @@IN_LO@@--@@IN_HI@@ times deeper 5$\sigma$
contrast from @@IN_SEP_LO@@ to @@IN_SEP_HI@@; from 1\farcs5 out, pyNOMIC's are deeper by a median of
@@PCT_OUT@@\%. The search on the IDL port's frames took 3.07 times as long.
\end{abstract}

\section{Purpose}

KLIP-TPE searches the parameters of a KLIP reduction annulus by annulus with a tree-structured Parzen
estimator (TPE), scoring each trial by how well injected test sources are recovered. It starts from
frames that are already calibrated, chop-subtracted, aligned and centered, and two pipelines now do
those steps for NOMIC: the IDL port and pyNOMIC. Here we hold everything after centering fixed and
change only the pipeline.

\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{fig1_final_stitches.pdf}
\caption{Final stitched images of both runs, clean and with the 28 validation sources injected
(circled); north is up and east is left. (a) All four images divided by one radial profile, the
robust $\sigma$ of the IDL port's clean image, so that equal colors mean equal contrast in both runs.
(b) klip-tpe's S/N maps, each against its own noise. The injected contrasts differ by annulus
(Section~\ref{sec:images}).\label{fig:stitches}}
\end{figure*}

\section{Data and Reductions}\label{sec:data}

We use one night of NOMIC imaging of Procyon, 2021 December 20, with 81\fdg5 of field rotation for
angular differential imaging, and treat the chop-subtracted frames of the two chop positions, A and
B, as two streams. The IDL port's reduction has 38,803 chop~A and 38,804 chop~B frames; pyNOMIC's has
38,804 of each.

The IDL port does the calibration, chop subtraction, alignment and centering, then a pre-clean, peak
scaling, 100-frame median bins, and the IDL clean, which selects the bins for the PSF template. For
the pyNOMIC set, pyNOMIC's steps through centering stand and every later step is the IDL port's own
code.

We matched pyNOMIC's frames to the IDL port's by raw frame number and chop position: 77,606 of
77,607 frames matched. Both sets keep the same frames (all 37,975 in chop~A, and 37,952 of 37,953 in
chop~B, where pyNOMIC lacks the night's first frame), share the same 388 bins per chop, and use the
IDL clean's selection for their PSF templates (Table~\ref{tab:inputs}). One difference remains:
every pyNOMIC coadd holds two raw frames, while the IDL port's coadds follow the chop state. About
2\% of chop~B's frames therefore hold different raw data in the two sets, and the IDL port's chop~B
has 161~s (2.6\%) more exposure.

\begin{deluxetable}{lcc}
\tablecaption{The Two Input Sets\label{tab:inputs}}
\tablehead{\colhead{} & \colhead{IDL port} & \colhead{pyNOMIC}}
\startdata
Frames kept, chop A & 37,975 & 37,975 \\
Frames kept, chop B & 37,953 & 37,952 \\
Bins per chop & 388 & 388 \\
PSF-template bins, A / B & 317 / 347 & 317 / 347\tablenotemark{a} \\
PSF FWHM, A / B (px) & 16.19 / 16.02 & 16.06 / 15.89 \\
Exposure kept, chop A (s) & 6,255.6 & 6,256.7 \\
Exposure kept, chop B (s) & 6,414.0 & 6,252.9 \\
Raw frames per coadd & 1--11\tablenotemark{b} & 2 \\
\enddata
\tablenotetext{a}{The IDL clean's selection on the IDL port's bins.}
\tablenotetext{b}{Following the chop state.}
\end{deluxetable}

\section{KLIP-TPE Setup}\label{sec:search}

Both runs used klip-tpe commit e9123c2 with the same options. The search covers six annuli with
edges at 0, 0\farcs70, 1\farcs50, 2\farcs50, 3\farcs50, 4\farcs50 and 5\farcs50 (0\farcs0179 per
pixel), searched with 10,000, 10,000, 5,000, 2,500, 2,500 and 2,500 trials, the first 5\% random.
Annulus~1 injects at a fixed contrast of $5\times10^{-4}$ and the others calibrate their own, so
trial scores compare across the runs only in annuli 1, 2 and 5, where the two contrasts agree within
6\%. Chop~A and chop~B are separate partitions, each with its own KLIP parameters, sharing
\texttt{bin}, \texttt{filter}, \texttt{angsep} and \texttt{anglemax}. A final grid re-elects each
annulus' winner on the stitched image and measures the final contrast curve by injection and
recovery. The two runs shared one machine, each with 46 CPU threads and its own GPU.

\section{Results}\label{sec:results}

\subsection{Final Images}\label{sec:images}

Figure~\ref{fig:stitches} shows both runs' final images, clean and with the 28 validation sources
injected. On one common scale (row a), pyNOMIC's clean residuals are 1.2--1.7 times the IDL port's in
every annulus, most at 0\farcs7--1\farcs5 (1.72 times); the residual level alone does not set the
contrast (Section~\ref{sec:curves}). The injected contrasts differ by annulus, because each run
calibrates its own: pyNOMIC's are 0.94, 1.84, 0.77, 1.02 and 1.35 times the IDL port's in annuli
2--6, and both use $5\times10^{-4}$ in annulus~1. The S/N maps (row b) therefore show where each run
recovers its own sources, not which run recovers a given source better.

\subsection{Contrast Curves}\label{sec:curves}

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{fig2_final_curves.pdf}
\caption{(a) Final 5$\sigma$ contrast of both runs, from injection and recovery on each run's
stitched image: the median over @@NPA_IN@@ position angles per separation out to @@NPA_SEP@@ and over
@@NPA_LO@@--@@NPA_HI@@ beyond, the same positions in both runs. Dotted lines mark the annulus edges,
numbered along the top. (b) The ratio pyNOMIC / IDL port; above 1 the IDL port's frames reach
deeper.\label{fig:curves}}
\end{figure}

Figure~\ref{fig:curves} compares the two final 5$\sigma$ contrast curves. Inside 1\farcs5 the IDL
port's frames reach deeper: @@IN_LO@@--@@IN_HI@@ times deeper from @@IN_SEP_LO@@ to @@IN_SEP_HI@@, with
a median ratio (pyNOMIC over IDL port) of @@MED_IN@@ over the @@N_IN@@ separations inside 1\farcs5.
At @@SEP0@@ the two are about equal (@@R0@@). From 1\farcs5 out, pyNOMIC's frames are slightly
deeper: the median ratio is @@MED_OUT@@ over @@N_OUT@@ separations, from @@OUT_MIN@@ at @@OUT_MIN_SEP@@
to @@OUT_MAX@@ at @@OUT_MAX_SEP@@, and pyNOMIC is deeper at @@N_BELOW@@ of them. By annulus the
median ratios are @@BAND@@. Table~\ref{tab:curves}, in the appendix, lists every separation.


The final grids changed few winners. On the IDL port's frames annulus~1 took validation trial 9647
over the search's winner, trial 8445, which a held-out check on the curve's grid puts ahead by
$0.48\pm0.09$ in S/N. On pyNOMIC's frames annuli 3 and 6 took other validation trials (4644 over
1991, and 1855 over 843).

\subsection{Annulus by Annulus}\label{sec:annuli}

Before the final grid we compared each annulus' own winner three ways: the injection-recovery
5$\sigma$ contrast at the annulus' grid separations, the noise-calibrated contrast curve, and the
KLIP-FM cross-check (Table~\ref{tab:annuli}). Annulus~2 favors the IDL port on all three; annuli 4
and 6 favor pyNOMIC, by 10--30\% and 5--20\%; annulus~5 is even. Annulus~3 is mixed: the
injection-recovery grid puts pyNOMIC 12--18\% deeper, while the noise-calibrated curve and the
KLIP-FM check put the IDL port 1.4--2.3 times deeper. On the final image annulus~3 comes out even
(@@BAND3@@).

\begin{deluxetable*}{clccl}
\tablecaption{Each Annulus' Search Winner before the Final Grid\label{tab:annuli}}
\tablehead{\colhead{Annulus} & \colhead{Injection-recovery 5$\sigma$, IDL port / pyNOMIC} &
\colhead{Noise-calibrated curve} & \colhead{KLIP-FM check} & \colhead{Deeper}}
\startdata
1\tablenotemark{a} & 0\farcs35: $1.89$ / $3.14\times10^{-4}$ & 0.39; 0.95 (0\farcs40) & 0.98; 0.94 & mixed \\
2 & 1\farcs10: $7.55$ / $9.59\times10^{-5}$ & 1.49; 1.36 (1\farcs1) & 3.46; 2.23 & IDL port \\
3 & 1\farcs86: $4.39$ / $3.84$; 2\farcs14: $4.73$ / $3.86\times10^{-5}$ & 2.34; 1.47 (2\farcs0) & 1.53; 1.40 & mixed \\
4 & 2\farcs86: $3.08$ / $2.86$; 3\farcs14: $3.47$ / $2.45\times10^{-5}$ & 0.77; 0.92 (3\farcs0) & 0.88; 0.89 & pyNOMIC, 10--30\% \\
5 & 3\farcs86: $3.49$ / $3.78$; 4\farcs14: $3.36$ / $2.64\times10^{-5}$ & 0.99; 1.02 (4\farcs0) & 1.01; 1.02 & even \\
6 & 4\farcs86: $3.75$ / $2.93$; 5\farcs14: $3.69$ / $3.20\times10^{-5}$ & 0.94; 0.92 (5\farcs0) & 0.91; 0.83 & pyNOMIC, 5--20\% \\
\enddata
\tablecomments{The two right-hand ratios are pyNOMIC / IDL port: for the noise-calibrated curve,
inside and beyond the separation in parentheses; for the KLIP-FM check, inside and beyond the same
separation. Above 1 the IDL port's frames reach deeper.}
\tablenotetext{a}{pyNOMIC: 9 of 12 positions settled, $1.57\times10^{-4}$ for those 9.}
\end{deluxetable*}

\subsection{Run Time and Temporal Binning}\label{sec:time}

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{fig3_run_time.pdf}
\caption{Where the run time went. (a) Search time per annulus, with the temporal bin of each
annulus' search winner above its bar; a trial at bin $b$ reduces about $388/b$ frames per chop.
(b) Median reduction time per trial.\label{fig:time}}
\end{figure}

A trial at bin $b$ reduces about $388/b$ frames per chop, so unbinned trials are the slowest. The run
on the IDL port's frames took 34.73~h, against 11.33~h on pyNOMIC's (Figure~\ref{fig:time}). Almost
all of the difference is in annuli 2 and 5, whose searches on the IDL port's frames took 6.74 and
16.90~h and settled on unbinned frames. In annulus~2, 52\% of the IDL port's trials ran at bin~1,
against 0.2\% of pyNOMIC's, which ran 96\% at bin~10 or more; there the unbinned frames paid off
(median ratio @@BAND2@@). In annulus~5 the IDL port's search went back to bin~1, with reductions of
about 3~min each, and gained nothing: the final contrast there is even (@@BAND5@@). The final grids
took 4.2 and 1.0~h.

\subsection{Chop A near the Star}\label{sec:chopA}

\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{fig4_chops_binning.pdf}
\caption{What the searches learned about the frames. (a) Annulus~1's search trials, grouped by the
chops their reduction used: boxes span 25--75\%, whiskers 5--95\%, and triangles mark each group's
best trial. (b) Annulus~2's random warm-up trials, score against temporal bin, jittered in bin for
display; lines join the medians in six bin classes.\label{fig:chops}}
\end{figure}

In annulus~1 the search on the IDL port's frames left chop~A out of all of its 100 best trials,
which used chop~B alone; pyNOMIC's 100 best all used both chops. The searches sampled these groups
unevenly, so their medians are not like for like (Figure~\ref{fig:chops}a), but the IDL port's
chop~A never scored above S/N~1.6 alone, against 7.0 for pyNOMIC's, and adding it to chop~B lowered
the score. Earlier KLIP-TPE runs on the IDL port's frames of this night and of the night before also
chose chop~B alone in annulus~1. From annulus~2 out, both runs' winners use both chops. Since the
frames and bins are the same, the cause lies in a step that the two pipelines do differently for
chop~A: calibration, chop subtraction, alignment or centering.

\subsection{Binning near 1\arcsec}\label{sec:binning}

Annulus~2's random warm-up trials are drawn the same way in both runs, and the two runs' injected
contrasts there agree within 6\%, so their scores compare. At bin~4 or less, pyNOMIC's frames
trailed the IDL port's (median score 1.16 against 3.19, from 43 and 36 trials); at bin~10 or more
they nearly caught up (2.74 against 3.86, from 407 and 399 trials; Figure~\ref{fig:chops}b).
Averaging helps pyNOMIC's frames, which points to frame-to-frame noise or jitter that binning
suppresses. The samples at bin~4 or less are small.

\subsection{Winning Parameters}\label{sec:params}

Table~\ref{tab:params} gives the parameters of each annulus' winning trial, the ones the final
images use. Both runs settled on bin~1 in annulus~1, and the IDL port's also in annuli 2 and 5
(Section~\ref{sec:time}). All of the IDL port's winners use a 25~px high-pass and an
\texttt{angsep} of 0, so no minimum rotation between a frame and its references; pyNOMIC's use no
high-pass in annuli 2 and 3 and an \texttt{angsep} of at most 0.11~$\lambda/D$. In annuli 4 and 5
both runs cap that rotation at 22\arcdeg. Frame cuts appear only in annuli 1--3; in annulus~2
pyNOMIC's winner keeps only the frames that correlate with the median frame at 0.85 or more,
in both chops.

\begin{deluxetable*}{cclrcrcccccll}
\tabletypesize{\footnotesize}
\tabcolsep=0.045in
\tablecaption{Each Annulus' Winning Parameters after the Final Grid\label{tab:params}}
\tablehead{\colhead{Ann.} & \colhead{Radii} & \colhead{Run} & \colhead{Trial} & \colhead{Chops} &
\colhead{\texttt{bin}} & \colhead{\texttt{filter}} & \colhead{\texttt{angsep}} & \colhead{\texttt{anglemax}} &
\colhead{\texttt{k\_klip}} & \colhead{\texttt{n\_ang}} & \colhead{Frame cut, A} & \colhead{Frame cut, B} \\
\colhead{} & \colhead{(px)} & \colhead{} & \colhead{} & \colhead{} & \colhead{} & \colhead{(px)} &
\colhead{($\lambda/D$)} & \colhead{(deg)} & \colhead{A / B} & \colhead{A / B} & \colhead{} & \colhead{}}
\startdata
@@PARAM_ROWS@@
\enddata
\tablecomments{Radii: the annulus' inner and outer edge, in pixels of 0\farcs0179. Trials are
numbered from 1 in each annulus' search. The chops share \texttt{bin},
\texttt{filter}, \texttt{angsep} and \texttt{anglemax}, and each has its own \texttt{k\_klip},
\texttt{n\_ang} and frame cut (-- where the winner leaves the chop out). \texttt{bin}: input frames
per temporal bin. \texttt{filter}: width of the high-pass box. \texttt{angsep}, \texttt{anglemax}:
the least and the most field rotation between a frame and its references, the first in
$\lambda/D$ at the annulus' middle radius. \texttt{k\_klip}: KL modes. \texttt{n\_ang}: azimuthal
sectors. Frame cut: the least correlation with the median frame (\texttt{corr\_thresh}), and the
most scatter about the median frame (\texttt{noise\_max}) and near the star
(\texttt{coronoise\_max}), these two as multiples of their mean; none is the search's no-cut
setting (0, 3, 3), which klip-tpe records for any cut that would remove no frame.}
\tablenotetext{a}{@@PARAM_NOTE@@}
\end{deluxetable*}

\section{Summary and Next Steps}\label{sec:summary}

\begin{enumerate}
\item Inside 1\farcs5 the IDL port's frames reach deeper, by @@IN_LO@@--@@IN_HI@@ times from
@@IN_SEP_LO@@ to @@IN_SEP_HI@@. From 1\farcs5 out, pyNOMIC's are deeper by a median of @@PCT_OUT@@\%.
\item The search took 3.07 times as long on the IDL port's frames, almost all of it in the unbinned
searches of annuli 2 and 5. The extra time paid off in annulus~2 and not in annulus~5.
\item The IDL port's chop~A adds little near the star, and pyNOMIC's unbinned frames score low near
1\arcsec.
\item This is one night and one search per reduction. The scatter between searches was not measured,
so differences of 10--20\% at a single separation may not be significant.
\end{enumerate}
Next steps: look directly at the two input cubes (the IDL port's chop~A near the star, with its
frame-to-frame centering and its residuals after subtracting the median PSF, and pyNOMIC's
frame-to-frame noise near 1\arcsec); decide whether to equalize the coadd lengths in chop~B, which
would change the IDL port's side too; and repeat both searches with another seed.

{\raggedright
\textit{Runs and code.} Runs, in our NOMIC archive: \path{Procyon_20211220/klip_tpe/run_pipeline_test} (IDL port) and
\path{Procyon_20211220_pyNOMIC_sameframes/klip_tpe/run_pipeline_test} (pyNOMIC). Input sets:
reduce\_nomic commits de3202c and 2a3c969. Analysis, figures and this report: reduce\_nomic's
\path{analysis/procyon4_pipeline_test_2026-12/}@@COMMIT@@.\par}



\clearpage
\appendix

\begin{deluxetable}{cccccc}
\tabletypesize{\footnotesize}
\tablecaption{The Final Curves\label{tab:curves}}
\tablehead{\colhead{Sep.} & \colhead{Ann.} & \colhead{IDL port} & \colhead{pyNOMIC} & \colhead{Ratio} & \colhead{$N_{\rm PA}$} \\
\colhead{(arcsec)} & \colhead{} & \colhead{} & \colhead{} & \colhead{} & \colhead{}}
\startdata
@@ROWS@@
\enddata
\tablecomments{Final 5$\sigma$ contrast of each run's injection-recovery grid on its stitched image,
the median over the $N_{\rm PA}$ settled position angles (the same in both runs). Ratio is pyNOMIC /
IDL port.}
\end{deluxetable}

\end{document}
"""


#: The runs' labels in ``winning_parameters.py``'s CSV and their names in the report, in table order.
RUNS = (("idl_port", "IDL port"), ("pynomic", "pyNOMIC"))
#: The runs' names as possessives, for the table's note.
POSSESSIVE = {"IDL port": "the IDL port's", "pyNOMIC": "pyNOMIC's"}
#: Parameters both chops of a winner share (``link_params`` of the runs).
LINKED = ("bin", "filter", "angsep", "anglemax")
#: The frame-cut thresholds, in the order the table gives them.
CUTS = ("corr_thresh", "noise_max", "coronoise_max")


def fmt_radius(value):
    """Format an annulus edge as the parameters table gives it.

    Parameters
    ----------
    value : str or float
        The edge, in pixels.

    Returns
    -------
    str
        "0" for the star's position, else the edge to two decimals, as ``run_setup.txt`` gives
        the edges.
    """
    v = float(value)
    return "0" if v == 0 else "%.2f" % v


def fmt_param(name, value):
    """Format one winning parameter as the parameters table gives it.

    Parameters
    ----------
    name : str
        The parameter, as ``winning_parameters.PARAMS`` names it.
    value : str or float
        Its value.

    Returns
    -------
    str
        ``filter`` of 1 px or less as "none" (no high-pass); ``angsep`` of 0 as "0", else to two
        decimals; the frame-cut thresholds to two decimals; the other parameters as integers.
    """
    v = float(value)
    if name == "filter":
        return "none" if v <= 1 else "%d" % round(v)
    if name == "angsep":
        return "0" if v == 0 else "%.2f" % v
    if name in CUTS:
        return "%.2f" % v
    return "%d" % round(v)


def param_rows(csv_path):
    """Write the parameters table's rows from ``winning_parameters.py``'s CSV.

    Parameters
    ----------
    csv_path : str
        The CSV, one row per run, annulus and chop.

    Returns
    -------
    rows : str
        LaTeX rows, the IDL port's and then pyNOMIC's for each annulus, the annulus and its radii
        on the first.  A chop the winner leaves out shows "--", a frame cut at the search's no-cut
        values "none", and a trial the final grid chose over the search's winner carries note a.
    note : str
        Note a, naming the search's winners those trials replaced.

    Raises
    ------
    ValueError
        If a run, annulus or chop is missing, a winner keeps no chop, its chops disagree on the
        trial or on a linked parameter, or the runs disagree on an annulus' radii.
    """
    with open(csv_path, newline="", encoding="utf-8") as f:
        recs = list(csv.DictReader(f))
    table = {(r["run"], int(r["annulus"]), r["chop"]): r for r in recs}
    annuli = sorted({int(r["annulus"]) for r in recs})
    rows, replaced = [], []
    for a in annuli:
        radii = {(table[(label, a, c)]["inner_px"], table[(label, a, c)]["outer_px"])
                 for label, _ in RUNS for c in ("A", "B") if (label, a, c) in table}
        if len(radii) != 1:
            raise ValueError("annulus %d: the runs give different radii %s" % (a, sorted(radii)))
        inner, outer = radii.pop()
        for j, (label, name) in enumerate(RUNS):
            try:
                ch = {c: table[(label, a, c)] for c in ("A", "B")}
            except KeyError:
                raise ValueError("%s annulus %d lacks a chop" % (label, a))
            kept = [c for c in ("A", "B") if ch[c]["kept"] == "1"]
            if not kept:
                raise ValueError("%s annulus %d keeps no chop" % (label, a))
            if ch["A"]["trial"] != ch["B"]["trial"]:
                raise ValueError("%s annulus %d: the chops name different trials" % (label, a))
            for k in LINKED:
                if len({float(ch[c][k]) for c in kept}) != 1:
                    raise ValueError("%s annulus %d: the chops disagree on %s" % (label, a, k))
            first = ch[kept[0]]
            trial = first["trial"]
            if first["changed"] == "1":
                trial += r"\tablenotemark{a}"
                replaced.append("%s in %s annulus~%d" % (first["search_trial"], POSSESSIVE[name], a))

            def pair(k):
                return " / ".join(fmt_param(k, ch[c][k]) if c in kept else "--" for c in ("A", "B"))

            def cut(c):
                if c not in kept:
                    return "--"
                if ch[c]["no_cut"] == "1":
                    return "none"
                return ", ".join(fmt_param(k, ch[c][k]) for k in CUTS)

            cells = ["%d" % a if j == 0 else "", "%s--%s" % (fmt_radius(inner), fmt_radius(outer)) if j == 0 else "",
                     name, trial, ", ".join(kept)]
            cells += [fmt_param(k, first[k]) for k in LINKED]
            cells += [pair("k_klip"), pair("n_ang"), cut("A"), cut("B")]
            rows.append(" & ".join(cells) + r" \\")
    if len(replaced) > 1:
        listed = ", ".join(replaced[:-1]) + " and " + replaced[-1]
    else:
        listed = "".join(replaced)
    note = "A validation trial that the final grid chose over the search's winner, trial %s." % listed
    return "\n".join(rows), note


def build(idl_curve, pyn_curve, params_csv, fig_dir, aastex_dir, out_dir, commit=None):
    """Write the short report's source and build its PDF.

    Parameters
    ----------
    idl_curve, pyn_curve : str
        The two final ``contrast_curve.txt`` files.
    params_csv : str
        Each annulus' winning parameters, from ``winning_parameters.py``.
    fig_dir : str
        Folder with the four figure PDFs.
    aastex_dir : str
        Folder with ``aastex701.cls``.
    out_dir : str
        New folder for the build; it must not exist.
    commit : str, optional
        reduce_nomic commit named in the runs-and-code paragraph.

    Returns
    -------
    pages : int
        Pages of ``report.pdf`` [all files are written to ``out_dir``].
    warnings : list of str
        LaTeX's warnings from the last pass, and any overfull box.
    """
    if os.path.exists(out_dir):
        raise FileExistsError(out_dir)
    c_idl, settled = read_final_curve(idl_curve)
    c_pyn, settled_p = read_final_curve(pyn_curve)
    if c_idl.shape != c_pyn.shape or not np.array_equal(c_idl[:, 0], c_pyn[:, 0]):
        raise ValueError("the two curves do not share their separations")
    if {k: n[0] for k, n in settled.items()} != {k: n[0] for k, n in settled_p.items()}:
        raise ValueError("the two curves settled different position angles")
    v = values(c_idl, c_pyn, settled)
    v["COMMIT"] = " at commit %s" % commit if commit else ""
    v["PARAM_ROWS"], v["PARAM_NOTE"] = param_rows(params_csv)
    tex = fill(TEX, v)
    if re.search(r"\\author|\\cite|Wagner|Vijayakumar", tex):
        raise ValueError("the short report must carry no names or citations")
    os.makedirs(out_dir)
    with open(os.path.join(out_dir, "report.tex"), "w", encoding="utf-8") as f:
        f.write(tex)
    for name in FIGURES:
        shutil.copy2(os.path.join(fig_dir, name), out_dir)
    shutil.copy2(os.path.join(aastex_dir, "aastex701.cls"), out_dir)
    cmd = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"]
    for _ in range(2):
        run(cmd, out_dir)
    with open(os.path.join(out_dir, "report.log"), encoding="utf-8", errors="replace") as f:
        log = f.read()
    warnings = [l.strip() for l in log.splitlines() if "Warning" in l or l.startswith("Overfull")]
    m = re.search(r"Output written on report\.pdf \((\d+) pages?", log)
    return int(m.group(1)) if m else 0, warnings


def main(argv=None):
    """Build the short report from the command line.

    Parameters
    ----------
    argv : list of str, optional
        IDL_PORT_CURVE, PYNOMIC_CURVE, PARAMS_CSV, FIG_DIR, AASTEX_DIR, OUT_DIR and an optional
        ``--commit HASH``; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Builds ``report.pdf`` and prints its page count and LaTeX's warnings.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    commit = None
    if "--commit" in argv:
        i = argv.index("--commit")
        commit = argv[i + 1]
        del argv[i:i + 2]
    if len(argv) != 6:
        sys.exit(__doc__)
    pages, warnings = build(*argv, commit=commit)
    print("report.pdf: %d pages; %d warnings" % (pages, len(warnings)))
    for w in warnings:
        print("  " + w)


if __name__ == "__main__":
    main()
