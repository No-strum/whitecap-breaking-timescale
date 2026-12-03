# Data and figure code for *Defining the Breaking Wave Timescale to Link Whitecap Coverage and Phillips' Breaking Crest Length Distribution*

This archive contains the processed whitecap statistics and the Python code that
produce every figure in the paper and its supporting information, submitted to
*JGR: Oceans*.

Everything needed to redraw the figures is here. Running

```
pip install -r requirements.txt
python make_figures.py
```

from the repository root rebuilds the figures into `figures/`. The versions
published with the paper are kept in `figures/published/` so the two can be
compared directly. To rerun a single script and re-tile, name it:
`python make_figures.py W_acq.py`.

The figures are regenerated from the archived data, not copied, so the panel
content is reproduced exactly; the surrounding whitespace can differ by a few
percent with a different Matplotlib version, because the panels are saved with
`bbox_inches='tight'`.

## What produces what

| Figure | File | Script |
|---|---|---|
| 1 | `fig_ctauL.pdf` | `pipeline/breaking_ex.py` (observed panels, see below) + `breaking_shape.py` (schematics) |
| 2 | `Lambda_Distribution_all_acq.pdf` | `W_acq.py` |
| 3 | `fig_cov_pdf.pdf` | `W_PDF_assembly.py` |
| 4 | `fig_shape_factor_validation.pdf` | `W_scatter_assemble.py` (a) + `W_cov_tau_lambda.py` (b) |
| 5 | `fig_cdf_assembly.pdf` | `W_CDF_assembly.py` |
| 6 | `fig_parameter_distributions.pdf` | `W_scatter_assemble.py` |
| 7 | `fig_int_timescale_closure.pdf` | `W_acq.py` |
| 8 | `fig_element_tau_comparison.pdf` | `W_acq.py` |
| 9 | `fig_ct_ctau.pdf` | `W_acq.py` |
| S1 | `scatter_assembly_cltauR.pdf` | `W_scatter_assemble.py` |
| S2 | `fig_si_cdf_assembly.pdf` | `W_CDF_assembly.py` |
| S3 | `tau_lambda_covariance.pdf` | `W_cov_tau_lambda.py` |

The plotting scripts save one file per panel. `figure_panel_frames.py` then tiles
the panels of a multi-part figure into the single file per figure that AGU
requires at revision; `make_figures.py` runs both stages in order.

**One panel cannot be rebuilt from this archive.** The observed concave and
convex examples in Figure 1 are drawn from the raw stereo imagery of the AWDAT
campaign, which is of the order of tens of terabytes and is not redistributable
here. `pipeline/breaking_ex.py` is the code that produced it, and the panel
itself ships in `figures/panels/breaking_shape_examples.pdf` so that Figure 1
still tiles. Everything else is reproduced from the data in this archive.

## The data

`W_stat/acq_data/<acquisition>/` holds the per-acquisition MATLAB v5 `.mat`
files for the eleven acquisitions analysed in the paper. Acquisition folders are
named `AA_<date>_<time>_12Hz`; `12Hz` is the stereo acquisition rate. Each
contains:

| File | Contents |
|---|---|
| `At_cb.mat` | per-whitecap area time series, breaking duration, and the acquisition's wind and wave parameters (`U10`, `c_p`, `T_p`) |
| `LpC595.mat`, `LpC595_T.mat` | projected crest length per whitecap, over the growth phase and over the extended window |
| `tau_cb.mat`, `tau_cb_sigma.mat` | the breaking timescale per speed bin and its uncertainty |
| `CT.mat`, `CT_w.mat` | crest-length distribution $\Lambda(c)$ products, unweighted and weighted |
| `whitecap_stat_PDF_1D_*.mat` | one-dimensional probability densities of each whitecap property, with the raw per-event values |
| `whitecap_stat_CDF_*.mat` | cumulative distributions by event count and by whitecap area |
| `BetaC.mat`, `cltauC.mat`, `Ta0Beta_ll.mat`, `Ta0cltau_l.mat`, `cltauCov.mat`, `cltauR.mat` | binned scatter products for the flocculence factor $\bar\beta$ and the shape factor $\mathcal{C}_{L\tau}$ |

`W_stat/acq_data/Lambda/` holds the digitised $\Lambda(c)$ distributions from the
published studies that Figure 2 compares against, as CSV; the source of each is
given in the figure caption and in the paper's reference list.

## The upstream pipeline

`pipeline/` contains the code that produced those `.mat` files from the raw
stereo reconstructions: `W_stat.py` (whitecap statistics), `load_mat.py` and
`functions.py` (reconstruction loading and geometry), `interface.py`, and
`breaking_ex.py`. It is archived for transparency and cannot be run from this
repository, because it reads the raw imagery and WASS output described above.

## Requirements

Python 3.11 with the packages pinned in `requirements.txt`. PyMuPDF is needed
only for the panel tiling in `figure_panel_frames.py`; the plotting scripts
themselves need only NumPy, SciPy, Matplotlib and pandas.

## License and citation

The code is released under the MIT License (`LICENSE`). Please cite both the
paper and this archive; `CITATION.cff` holds the metadata, and the archived
version carries its own DOI.
