"""Build the Procyon_4 pipeline-test manuscript (AASTeX 7, two columns) as a PDF.

The text is Kevin Wagner's account of the test, in the first person. Every number taken from
the two final curves (ratios, medians, ranges, settled position angles and Table 3) is
computed here from the curve files. The others are typed from the project's records and
recomputations; ``check_manuscript_numbers.py`` checks them against those records.

Usage
-----
python3 make_manuscript.py IDL_PORT_CURVE PYNOMIC_CURVE FIG_DIR AASTEX_DIR OUT_DIR [--commit HASH]

Parameters
----------
IDL_PORT_CURVE, PYNOMIC_CURVE : str
    Final ``contrast_curve.txt`` of the run on the IDL port's frames and of the run on
    pyNOMIC's frames.
FIG_DIR : str
    Folder with the four PDF figures that ``plot_manuscript_figures.py`` writes.
AASTEX_DIR : str
    Folder with ``aastex701.cls`` and ``aasjournalv7.bst`` (AASTeX 7.0.1, from
    github.com/AASJournals/AASTeX7).
OUT_DIR : str
    New folder for the build; it must not exist.
--commit : str, optional
    The reduce_nomic commit to name in Appendix B; without it Appendix B names none.

Returns
-------
None
    Writes ``ms.tex``, ``ms.bib``, copies of the figures, class and style, the LaTeX logs and
    ``ms.pdf`` to OUT_DIR, and prints the page count and LaTeX's warnings.
"""
import os
import re
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from plot_final_curves import read_final_curve  # noqa: E402
from plot_report_v2_figures import EDGES  # noqa: E402

#: Figure files, Figures 1 to 4.
FIGURES = ("fig1_final_stitches.pdf", "fig2_final_curves.pdf", "fig3_run_time.pdf", "fig4_chops_binning.pdf")

BIB = r"""@ARTICLE{Soummer2012,
  author = {{Soummer}, R{\'e}mi and {Pueyo}, Laurent and {Larkin}, James},
  title = "{Detection and Characterization of Exoplanets and Disks Using Projections on Karhunen-Lo{\`e}ve Eigenimages}",
  journal = {\apjl}, year = 2012, volume = {755}, number = {2}, eid = {L28}, pages = {L28},
  doi = {10.1088/2041-8205/755/2/L28}
}
@INPROCEEDINGS{Bergstra2011,
  author = {{Bergstra}, James and {Bardenet}, R{\'e}mi and {Bengio}, Yoshua and {K{\'e}gl}, Bal{\'a}zs},
  title = "{Algorithms for Hyper-Parameter Optimization}",
  booktitle = {Advances in Neural Information Processing Systems 24}, year = 2011, pages = {2546--2554}
}
@ARTICLE{Marois2006,
  author = {{Marois}, Christian and {Lafreni{\`e}re}, David and {Doyon}, Ren{\'e} and {Macintosh}, Bruce and {Nadeau}, Daniel},
  title = "{Angular Differential Imaging: A Powerful High-Contrast Imaging Technique}",
  journal = {\apj}, year = 2006, volume = {641}, number = {1}, pages = {556--564},
  doi = {10.1086/500401}
}
@ARTICLE{Hinz2016,
  author = {{Hinz}, P.~M. and {Defr{\`e}re}, D. and {Skemer}, A. and {Bailey}, V. and {Stone}, J. and others},
  title = "{Overview of LBTI: a multipurpose facility for high spatial resolution observations}",
  journal = {Proc.~SPIE}, year = 2016, volume = {9907}, eid = {990704}, pages = {990704},
  doi = {10.1117/12.2233795}
}
@ARTICLE{Hoffmann2014,
  author = {{Hoffmann}, William F. and {Hinz}, Philip M. and {Defr{\`e}re}, Denis and {Leisenring}, Jarron M. and {Skemer}, Andrew J. and others},
  title = "{Operation and performance of the mid-infrared camera, NOMIC, on the Large Binocular Telescope}",
  journal = {Proc.~SPIE}, year = 2014, volume = {9147}, eid = {91471O}, pages = {91471O},
  doi = {10.1117/12.2057252}
}
@ARTICLE{Harris2020,
  author = {{Harris}, Charles R. and {Millman}, K. Jarrod and {van der Walt}, St{\'e}fan J. and others},
  title = "{Array programming with NumPy}",
  journal = {\nat}, year = 2020, volume = {585}, number = {7825}, pages = {357--362},
  doi = {10.1038/s41586-020-2649-2}
}
@ARTICLE{Hunter2007,
  author = {{Hunter}, John D.},
  title = "{Matplotlib: A 2D Graphics Environment}",
  journal = {Computing in Science \& Engineering}, year = 2007, volume = {9}, number = {3}, pages = {90--95},
  doi = {10.1109/MCSE.2007.55}
}
"""

TEX = r"""%% Procyon_4 pipeline test: KLIP-TPE on the IDL port's and pyNOMIC's reductions of one LBTI/NOMIC night.
%% Written by reduce_nomic analysis/procyon4_pipeline_test_2026-12/report/make_manuscript.py: change that script, not this file.
\documentclass[twocolumn,twocolappendix]{aastex701}
\usepackage{amsmath}

\begin{document}

\title{Does the Pipeline Matter? KLIP-TPE on Two Reductions of One LBTI/NOMIC Night of Procyon}
\shorttitle{KLIP-TPE on Two NOMIC Reductions}
\shortauthors{Wagner}

\author[orcid=0000-0002-4309-6343,gname=Kevin,sname=Wagner]{Kevin Wagner}
\affiliation{Steward Observatory, University of Arizona, 933 North Cherry Avenue, Tucson, AZ 85721, USA}
\email[show]{kevinwagner@arizona.edu}

\begin{abstract}
We tested whether the reduction pipeline changes what KLIP-TPE finds in LBTI/NOMIC data. We ran
the same KLIP-TPE optimization on two reductions of one night of NOMIC imaging of Procyon:
reduce\_nomic, our Python port of the IDL reduction (hereafter the IDL port), and pyNOMIC. Both
reductions use the same raw frames in the same 388 temporal bins per chop position, with the same
frame rejections and the same bins for the PSF template. They differ in calibration, chop
subtraction, alignment and centering. Inside 1\farcs5 the IDL port's frames reach deeper: the final
5$\sigma$ contrast is @@IN_LO@@--@@IN_HI@@ times deeper from @@IN_SEP_LO@@ to @@IN_SEP_HI@@ (median
ratio @@MED_IN@@), and the two are about equal at @@SEP0@@. From 1\farcs5 out, pyNOMIC's frames are
slightly deeper, by a median of @@PCT_OUT@@\%. The search on the IDL port's frames took 3.07 times
as long (34.7~h against 11.3~h), almost all of the difference in two annuli where it settled on
unbinned frames.
Two features of the frames stand out: the IDL port's chop~A adds little near the star, and pyNOMIC's
unbinned frames score low near 1\arcsec\ but catch up when binned. With one night and one search per
reduction, differences of 10--20\% at a single separation may not be significant.
\end{abstract}

\keywords{\uat{Direct imaging}{387} --- \uat{Exoplanet detection methods}{489} --- \uat{Astronomy data analysis}{1858}}

\section{Introduction}

KLIP-TPE (K.~Wagner et al., in preparation) searches the parameters of a KLIP reduction
\citep{Soummer2012} annulus by annulus with a tree-structured Parzen estimator \citep[TPE;][]{Bergstra2011}.
Each trial injects test sources, reduces the frames and scores how well the sources are recovered.
The search starts from frames that have already been calibrated, chop-subtracted, aligned and
centered. For NOMIC, the mid-infrared camera of the Large Binocular Telescope Interferometer
\citep[LBTI;][]{Hoffmann2014, Hinz2016}, two pipelines now do those steps: reduce\_nomic, our Python
port of the IDL reduction, and Vivek Vijayakumar's pyNOMIC. KLIP-TPE will be run on frames from
either one, so we want to know whether the choice matters.

Here we hold everything after centering fixed and change only the pipeline. We ran the same
KLIP-TPE search on both reductions of one night of Procyon, with the same frames and temporal bins,
and compare the final images, the contrast curves, the run time, and what the two searches learned
about the frames.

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
angular differential imaging \citep[ADI;][]{Marois2006}. NOMIC chops for background subtraction,
and we treat the chop-subtracted frames of the two chop positions, A and B, as two streams. The IDL
port's reduction has 38,803 chop~A and 38,804 chop~B frames; pyNOMIC's has 38,804 of each.

\textit{The two pipelines.} The IDL port does the calibration, chop subtraction, alignment and
centering, then a pre-clean, peak scaling, 100-frame median bins, and the IDL clean, which selects
the bins for the PSF template. For the pyNOMIC set, pyNOMIC's calibration, chop subtraction,
alignment and centering stand, and every step after centering is the IDL port's own code.

\textit{Same frames, same bins.} We matched pyNOMIC's frames to the IDL port's by raw frame number
and chop position. The first raw frame of each coadd matched 77,606 of the IDL port's 77,607 frames.
All 37,975 chop~A frames that the IDL port's pre-clean kept were found, and 37,952 of 37,953 in
chop~B; the missing frame is the night's first, which pyNOMIC's list lacks. We then built each of
the 388 bins per chop from the same frames (the median after peak scaling), and the IDL clean's
selection built both sets' PSF templates. Both sets passed the same checks, with the star within
0.01~px of the array center and the first and last parallactic angles agreeing within 0\fdg001.
Table~\ref{tab:inputs} compares them.

\textit{Coadd length.} One difference remains. Every pyNOMIC coadd holds two raw frames. The IDL
port's coadds follow the chop state, as the IDL reduction does: a coadd closes when a kept frame
arrives in the other chop state. In chop~B, 704 of the IDL port's kept frames hold four or more raw
frames, so about 2\% of chop~B's frames do not hold the same raw data in the two sets, and the IDL
port's chop~B has 161~s (2.6\%) more exposure. Chop~A agrees within 1.1~s.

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

\section{The KLIP-TPE Search}\label{sec:search}

We used klip-tpe commit e9123c2 with the same options for both runs. The search covers six annuli
with edges at 0, 0\farcs70, 1\farcs50, 2\farcs50, 3\farcs50, 4\farcs50 and 5\farcs50 (0\farcs0179 per
pixel), searched one after another with 10,000, 10,000, 5,000, 2,500, 2,500 and 2,500 trials; the
first 5\% of each annulus' trials are random. Annulus~1 injects its test sources at a fixed contrast
of $5\times10^{-4}$, and the other annuli calibrate their own injected contrast. Trial scores
therefore compare across the two runs only where the two contrasts agree: in annulus~1, and in
annuli 2 and 5, whose contrasts agree within 6\%.

Chop~A and chop~B are separate partitions, each with its own KLIP parameters. The temporal bin, the
high-pass filter and the limits on which frames serve as references (\texttt{bin}, \texttt{filter},
\texttt{angsep} and \texttt{anglemax}) are shared between them. The best candidates of each annulus
are validated on fresh injections. A final grid then re-elects each annulus' winner on the stitched
image and measures the final contrast curve by injection and recovery on a grid of separations and
position angles. The two runs shared one machine, each with 46 CPU threads and its own GPU, and
started together on 2026 December 11.

\section{Results}\label{sec:results}

\subsection{Final Images}\label{sec:images}

Figure~\ref{fig:stitches} shows both runs' final stitched images, clean and with the 28 validation
sources injected. On one common scale (row a), pyNOMIC's clean residuals are 1.2--1.7 times the IDL
port's in every annulus, most at 0\farcs7--1\farcs5 (1.72 times). The residual level alone does not
set the contrast, because each run's winners trade noise against the throughput of a source
differently; the final contrast curves (Section~\ref{sec:curves}) include both. The injected
contrasts also differ by annulus, because each run calibrates its own: pyNOMIC's are 0.94, 1.84,
0.77, 1.02 and 1.35 times the IDL port's in annuli 2--6, and both use $5\times10^{-4}$ in annulus~1.
The S/N maps (row b) therefore show where each run recovers its own sources, not which run recovers a
given source better.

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
median ratios are @@BAND@@. Table~\ref{tab:curves} in Appendix~\ref{sec:table} lists every
separation.

The final grids changed few winners. On the IDL port's frames, annulus~1 took validation trial 9647
over the search's winner, trial 8445; a held-out check on the curve's grid puts it ahead by
$0.48\pm0.09$ in S/N. On pyNOMIC's frames, annuli 3 and 6 took other validation trials (4644 over
1991, and 1855 over 843).

\subsection{Annulus by Annulus}\label{sec:annuli}

Before the final grid we compared each annulus' own winner three ways: the injection-recovery
5$\sigma$ contrast at the annulus' grid separations, the noise-calibrated contrast curve, and the
KLIP-FM cross-check (Table~\ref{tab:annuli}). Annulus~2 favors the IDL port on all three. Annuli 4
and 6 favor pyNOMIC, by 10--30\% and 5--20\%, and annulus~5 is even. Annulus~3 is mixed: the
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

A KLIP reduction's cost grows with the number of frames it uses. The search's \texttt{bin} parameter
first averages $b$ consecutive frames, so a trial at bin $b$ reduces about $388/b$ frames per chop.
The run on the IDL port's frames took 34.73~h, against 11.33~h on pyNOMIC's (Figure~\ref{fig:time}).
Almost all of the difference is in annuli 2 and 5, whose searches on the IDL port's frames took 6.74
and 16.90~h and settled on unbinned frames. In annulus~2, 52\% of the IDL port's trials ran at
bin~1, against 0.2\% of pyNOMIC's, which ran 96\% at bin~10 or more; there the unbinned frames paid
off (median ratio @@BAND2@@). In annulus~5 the IDL port's search went back to bin~1, with reductions
of about 3~min each, and gained nothing: the final contrast there is even (@@BAND5@@). The final grids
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
unevenly, so their medians are not like for like (Figure~\ref{fig:chops}a). But the IDL port's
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

\section{Discussion}\label{sec:discussion}

Neither pipeline wins everywhere. Inside 1\farcs5 the IDL port's frames reach deeper, by up to
@@IN_HI@@ times near @@IN_HI_SEP@@, and beyond 1\farcs5 pyNOMIC's frames are deeper at most
separations, by up to @@OUT_PCT_MAX@@\%. The two features that the searches found point to where the
pipelines differ. The IDL port's chop~A adds little near the star, which points to one of the four
steps that the two pipelines do differently. pyNOMIC's frames need binning near 1\arcsec, which
points to frame-to-frame noise or jitter. The difference in run time follows from the searches' choices: on
the IDL port's frames they found that unbinned frames score best in annuli 2 and 5, and paid for it
in run time. In annulus~2 that paid off; in annulus~5 it bought nothing.

This test has limits. It covers one night, and each reduction was searched once. TPE searches are
stochastic, and we did not measure the scatter between repeated searches, so differences of
10--20\% at a single separation may not be significant. Each final curve uses its own run's winners,
so its differences mix the frames with the searches' outcomes. We do not compare validated scores in
annuli 3, 4 and 6, whose injected contrasts differ by 30\% or more; we compare contrast limits
instead. The coadd-length difference in chop~B (about 2\% of the frames, 2.6\% of the exposure)
remains. Beyond @@NPA_SEP@@ the final curves rest on @@NPA_LO@@--@@NPA_HI@@ position angles per
separation.

\section{Conclusions}\label{sec:conclusions}

We ran the same KLIP-TPE search on two reductions of one NOMIC night of Procyon that share their
frames and temporal bins and differ only in calibration, chop subtraction, alignment and centering.
\begin{enumerate}
\item Inside 1\farcs5 the IDL port's frames reach deeper, by @@IN_LO@@--@@IN_HI@@ times from
@@IN_SEP_LO@@ to @@IN_SEP_HI@@. From 1\farcs5 out, pyNOMIC's are deeper by a median of @@PCT_OUT@@\%.
\item The search took 3.07 times as long on the IDL port's frames, almost all of it in the unbinned
searches of annuli 2 and 5. The extra time paid off in annulus~2 and not in annulus~5.
\item The IDL port's chop~A adds little near the star, and pyNOMIC's unbinned frames score low near
1\arcsec.
\end{enumerate}
Three steps would settle what remains: a direct look at the two input cubes (the IDL port's chop~A
near the star, with its frame-to-frame centering and its residuals after subtracting the median PSF,
and pyNOMIC's frame-to-frame noise near 1\arcsec); a decision on whether to equalize the coadd
lengths in chop~B, which would change the IDL port's side too; and a repeat of both searches with
another seed, to measure the scatter between searches.

\begin{acknowledgments}
We thank Vivek Vijayakumar for pyNOMIC and for his reduction of this night. We used Claude
(Anthropic) to prepare the input sets, write the analysis and plotting scripts, draw the figures and
draft this text. Its numbers were checked against the run records (Appendix~\ref{sec:provenance}).
\end{acknowledgments}

\facilities{LBT(LBTI/NOMIC)}

\software{klip-tpe (K.~Wagner et al., in preparation; \url{https://github.com/astrowagner/KLIP-TPE}),
pyNOMIC (\url{https://github.com/vivekv7323/pyNOMIC}), NumPy \citep{Harris2020},
Matplotlib \citep{Hunter2007}}

\appendix

\section{The Final Curves}\label{sec:table}

Table~\ref{tab:curves} lists both final curves at every separation, with their ratio and the
number of settled position angles.

\section{Provenance}\label{sec:provenance}

{\raggedright
The runs are in our NOMIC archive, in \path{Procyon_20211220/klip_tpe/run_pipeline_test} (IDL port)
and \path{Procyon_20211220_pyNOMIC_sameframes/klip_tpe/run_pipeline_test} (pyNOMIC). The input sets
come from reduce\_nomic commits de3202c (per-frame record) and 2a3c969 (same-frames conversion). The
comparisons come from reduce\_nomic's \path{analysis/procyon4_pipeline_test_2026-12/}
(\path{compare_final_curves.py}, \path{compare_annulus.py}, \path{trial_costs.py} and
\path{report/extract_trials.py}), and the figures and this text from its \path{report/} folder
(\path{plot_manuscript_figures.py} and \path{make_manuscript.py})@@COMMIT@@. The final curves were
cross-checked by an independent reading of both \path{contrast_curve.txt} files; the trial statistics
and the residual and injected-contrast ratios were recomputed from the run files.\par}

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

\bibliography{ms}{}
\bibliographystyle{aasjournalv7}

\end{document}
"""


def arcsec(x, fmt="%.2f"):
    """Write an angle in arcseconds with AASTeX's ``\\farcs``.

    Parameters
    ----------
    x : float
        Angle, arcsec.
    fmt : str, default "%.2f"
        Number format, with a decimal point.

    Returns
    -------
    str
        The LaTeX, such as ``0\\farcs58``.
    """
    whole, frac = (fmt % x).split(".")
    return "%s\\farcs%s" % (whole, frac)


def sci_tex(x):
    """Write a number to three significant figures as LaTeX scientific notation.

    Parameters
    ----------
    x : float
        A positive number.

    Returns
    -------
    str
        Math-mode LaTeX without dollar signs, such as ``2.65\\times10^{-4}``.
    """
    mant, exp = ("%.2e" % x).split("e")
    return "%s\\times10^{%d}" % (mant, int(exp))


def count_word(n):
    """Write a count of ten or less as a word, as the text does.

    Parameters
    ----------
    n : int
        The count.

    Returns
    -------
    str
        "zero" to "ten", or the digits for larger counts.
    """
    words = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
    return words[n] if 0 <= n <= 10 else "%d" % n


def values(c_idl, c_pyn, settled):
    """Compute every manuscript number that comes from the two final curves.

    Parameters
    ----------
    c_idl, c_pyn : ndarray, shape (n, 2)
        Separation (arcsec) and 5σ contrast of the IDL port's and pyNOMIC's final curves, at
        the same n separations.
    settled : dict
        Separation to (settled, tested, laid out) position angles, from either curve file.

    Returns
    -------
    dict
        Placeholder name to its LaTeX text.
    """
    sep, ratio = c_idl[:, 0], c_pyn[:, 1] / c_idl[:, 1]
    inner, outer = sep < 1.5, sep > 1.5
    mid = inner & (sep > 0.5)
    i_lo, i_hi = np.argmin(np.where(mid, ratio, np.inf)), np.argmax(np.where(mid, ratio, -np.inf))
    o_lo, o_hi = np.argmin(np.where(outer, ratio, np.inf)), np.argmax(np.where(outer, ratio, -np.inf))
    band = [np.median(ratio[(sep >= EDGES[i]) & (sep < EDGES[i + 1])]) for i in range(6)]
    n_pa = np.array([settled[round(s, 3)][0] for s in sep])
    full = n_pa == n_pa.max()
    last_full = sep[np.argmin(full)] if not full.all() else sep[-1]
    npa_sep = sep[sep < last_full].max()
    beyond = n_pa[sep > npa_sep]
    med_out = np.median(ratio[outer])
    rows = []
    for s, a, b, r, n in zip(sep, c_idl[:, 1], c_pyn[:, 1], ratio, n_pa):
        ann = int(np.searchsorted(EDGES, s, side="right"))
        rows.append("%.3f & %d & $%s$ & $%s$ & %.2f & %d \\\\" % (s, ann, sci_tex(a), sci_tex(b), r, n))
    v = {
        "IN_LO": "%.1f" % ratio[i_lo], "IN_HI": "%.1f" % ratio[i_hi],
        "IN_SEP_LO": arcsec(sep[mid].min()), "IN_SEP_HI": arcsec(sep[mid].max()),
        "IN_HI_SEP": arcsec(sep[i_hi], "%.1f"),
        "SEP0": arcsec(sep[0]), "R0": "%.2f" % ratio[0],
        "MED_IN": "%.2f" % np.median(ratio[inner]), "N_IN": count_word(int(inner.sum())),
        "MED_OUT": "%.2f" % med_out, "N_OUT": "%d" % outer.sum(), "PCT_OUT": "%d" % round(100 * (1 - med_out)),
        "OUT_MIN": "%.2f" % ratio[o_lo], "OUT_MIN_SEP": arcsec(sep[o_lo], "%.1f"),
        "OUT_MAX": "%.2f" % ratio[o_hi], "OUT_MAX_SEP": arcsec(sep[o_hi], "%.1f"),
        "OUT_PCT_MAX": "%d" % round(100 * (1 - ratio[o_lo])),
        "N_BELOW": "%d" % (ratio[outer] < 1).sum(),
        "BAND": ", ".join("%.2f" % b for b in band[:-1]) + " and %.2f" % band[-1],
        "BAND2": "%.2f" % band[1], "BAND3": "%.2f" % band[2], "BAND5": "%.2f" % band[4],
        "NPA_IN": "%d" % n_pa.max(), "NPA_SEP": arcsec(npa_sep, "%.1f"),
        "NPA_LO": "%d" % beyond.min(), "NPA_HI": "%d" % beyond.max(),
        "ROWS": "\n".join(rows),
    }
    return v


def fill(template, v):
    """Replace each ``@@NAME@@`` in a template and refuse to leave any behind.

    Parameters
    ----------
    template : str
        Text with ``@@NAME@@`` placeholders.
    v : dict
        Placeholder name to text.

    Returns
    -------
    str
        The filled text.
    """
    out = template
    for k, t in v.items():
        out = out.replace("@@%s@@" % k, t)
    left = sorted(set(re.findall(r"@@[A-Z0-9_]+@@", out)))
    if left:
        raise ValueError("unfilled placeholders: %s" % ", ".join(left))
    return out


def run(cmd, cwd):
    """Run one LaTeX or BibTeX step and stop on failure.

    Parameters
    ----------
    cmd : list of str
        The command.
    cwd : str
        The build folder.

    Returns
    -------
    None
        Raises RuntimeError with the output's tail if the step fails.
    """
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        raise RuntimeError("%s failed:\n%s" % (" ".join(cmd), p.stdout[-3000:]))


def build(idl_curve, pyn_curve, fig_dir, aastex_dir, out_dir, commit=None):
    """Write the manuscript's source and build its PDF.

    Parameters
    ----------
    idl_curve, pyn_curve : str
        The two final ``contrast_curve.txt`` files.
    fig_dir : str
        Folder with the four figure PDFs.
    aastex_dir : str
        Folder with ``aastex701.cls`` and ``aasjournalv7.bst``.
    out_dir : str
        New folder for the build; it must not exist.
    commit : str, optional
        reduce_nomic commit named in Appendix B.

    Returns
    -------
    pages : int
        Pages of ``ms.pdf`` [all files are written to ``out_dir``].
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
    os.makedirs(out_dir)
    with open(os.path.join(out_dir, "ms.tex"), "w", encoding="utf-8") as f:
        f.write(fill(TEX, v))
    with open(os.path.join(out_dir, "ms.bib"), "w", encoding="utf-8") as f:
        f.write(BIB)
    for name in FIGURES:
        shutil.copy2(os.path.join(fig_dir, name), out_dir)
    for name in ("aastex701.cls", "aasjournalv7.bst"):
        shutil.copy2(os.path.join(aastex_dir, name), out_dir)
    tex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "ms.tex"]
    for cmd in (tex, ["bibtex", "ms"], tex, tex):
        run(cmd, out_dir)
    with open(os.path.join(out_dir, "ms.log"), encoding="utf-8", errors="replace") as f:
        log = f.read()
    warnings = [l.strip() for l in log.splitlines() if "Warning" in l or l.startswith("Overfull")]
    m = re.search(r"Output written on ms\.pdf \((\d+) pages?", log)
    return int(m.group(1)) if m else 0, warnings


def main(argv=None):
    """Build the manuscript from the command line.

    Parameters
    ----------
    argv : list of str, optional
        IDL_PORT_CURVE, PYNOMIC_CURVE, FIG_DIR, AASTEX_DIR, OUT_DIR and an optional
        ``--commit HASH``; defaults to ``sys.argv[1:]``.

    Returns
    -------
    None
        Builds ``ms.pdf`` and prints its page count and LaTeX's warnings.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    commit = None
    if "--commit" in argv:
        i = argv.index("--commit")
        commit = argv[i + 1]
        del argv[i:i + 2]
    if len(argv) != 5:
        sys.exit(__doc__)
    pages, warnings = build(*argv, commit=commit)
    print("ms.pdf: %d pages; %d warnings" % (pages, len(warnings)))
    for w in warnings:
        print("  " + w)


if __name__ == "__main__":
    main()
