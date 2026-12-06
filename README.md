# Data and figure code for *Defining the Breaking Wave Timescale to Link Whitecap Coverage and Phillips' Breaking Crest Length Distribution*

This archive holds the data plotted in every figure of the paper (submitted to
*JGR: Oceans*) and its supporting information, and one Python script per figure
that draws it.

```
pip install -r requirements.txt
python Figure07.py
```

Each script reads its data from `data/` and writes `figures/FigureXX.pdf` (and
`.png`). The scripts are independent of each other; run them from any folder.

## Contents

| Figure | Script | Data in `data/` |
|---|---|---|
| 1 | `Figure01.py` | `Figure01_<example>_frame<k>.png`, `Figure01_outlines.csv`, `Figure01_crest_length.csv` |
| 2 | `Figure02.py` | `Figure02_Lambda.csv`, `Figure02_literature.csv` |
| 3 | `Figure03.py` | `Figure03_covariance_pdfs.csv` |
| 4 | `Figure04.py` | `Figure04a_shape_factor_vs_sigma.csv`, `Figure04b_covariance_ratio.csv` |
| 5 | `Figure05.py` | `Figure05_cdfs.csv` |
| 6 | `Figure06.py` | `Figure06_parameter_bins.csv` |
| 7 | `Figure07.py` | `Figure07_integrals.csv` |
| 8 | `Figure08.py` | `Figure08_zeta.csv` |
| 9 | `Figure09.py` | `Figure09_timescales.csv` |
| S1 | `FigureS1.py` | `FigureS1_R_bins.csv` |
| S2 | `FigureS2.py` | `Figure05_cdfs.csv` (the curves of Figure 5, normalised by `c_p` and `T_p`) |
| S3 | `FigureS3.py` | `FigureS3_covariance_share.csv` |

All figures except Figure 1 also read `data/acquisitions.csv`.

## The data

The measurements come from eleven stereo-video acquisitions at the Acqua Alta
oceanographic tower in the northern Adriatic Sea. Each acquisition is named
`AA_<date>_<time>_12Hz`; `12Hz` is the frame rate. Speeds are in m/s, times in s,
lengths in m. Symbols follow the paper.

**`acquisitions.csv`**: one row per acquisition, with the 10-m wind speed
`U10_m_s`, the peak phase speed `c_p_m_s` and the peak period `T_p_s`
(= 2π c_p / g). The figures colour each acquisition by `U10_m_s`, or by
c_p/U10 in Figure S2.

**Figure 1.** For the concave and convex example whitecaps, the files hold:
- the four growth-phase frames, as 8-bit greyscale image crops, contrast-stretched as shown;
- the whitecap boundary and the swept-out-area outline in each frame, in pixel coordinates of the crop (`outline` = `boundary` or `swept_out`; empty rows separate unconnected segments);
- the crest length `L_m` at every frame of the growth phase, against normalised time `t_over_tA0`. `shown` marks the four frames displayed.

Panels (e)–(j) are analytic and are computed in the script.

**Figure 2.** `Figure02_Lambda.csv` holds Λ(c) of each acquisition, in m⁻² s, on
0.6 m/s speed bins (`c_m_s` = geometric bin centre). `Figure02_literature.csv`
holds the published distributions drawn for comparison, digitised from the
papers cited in the caption: G08 points, and the K20, KM10 and ST14 regions.

**Figure 3.** The probability density (`pdf`) of each dimensionless covariance per
acquisition. The bins are 0.03 wide and are shared by all acquisitions; `x` is the bin centre.
`quantity` is `sigma_ctau`, `sigma_Ltau`, `sigma_cL` or `mu_cLtau` (panels a–d).

**Figure 4.**
- (a) For each acquisition, the mean shape factor C_Lτ of the whitecaps in each σ̃_Lτ bin, at the bin centre `x`, with its standard error (`err_lower` = `err_upper`).
- (b) 1 + σ̃_(τ̄L)(L̄tAo) per 0.6 m/s speed bin. `log10_se` is the bootstrap standard deviation of its log10, drawn as a multiplicative error bar.

**Figure 5.** The empirical cumulative distribution of each acquisition, as the
corners of the step curve (`x`, `cumulative_fraction`):
- (a) fraction of breaking events against breaking speed c;
- (b) fraction of whitecap area against c;
- (c) fraction of breaking events against breaking duration t_Ao;
- (d) fraction of whitecap area against t_Ao.

Panels (a) and (c) step once per breaking event.

**Figure 6.** Bin means and standard errors of the whitecaps of each acquisition:
- (a) flocculence factor β̄ against c;
- (b) shape factor C_Lτ against c;
- (c) β̄ against t_Ao;
- (d) C_Lτ against t_Ao.

The c bins are 0.6 m/s wide. The t_Ao bins are whole numbers of frames, with `x` the geometric centre.

**Figure 7.** Per acquisition:
- `Wg_integral`, the measured growth-phase whitecap coverage, ∫W_g(c)Δc;
- `model_integral_<timescale>`, the coverage predicted from Λ(c) with that timescale, ∫τ\*(c)Λ(c)cΔc.

`tauLL`, `v2`, `v3` and `v4` are ⟨τ̄_L⟩_L and its three approximations. `Kleiss` is ⟨t_Ao/2⟩(c), and `Romero` is γ2πc/g with γ = 0.14. The figure plots the ratio of the two integrals against the measured one.

**Figure 8.** The closure ratio ζ(c) = τ\*(c)Λ(c)cΔc / W_g(c)Δc and its propagated
standard error, per acquisition and 0.6 m/s speed bin, for the six timescales
of Figure 7 (panels a–f). Bins holding a single whitecap have no standard error
and are omitted.

**Figure 9.** Per acquisition and 0.6 m/s speed bin, the mean breaking duration
⟨t_Ao⟩(c) (`tA0`, plain mean) and the timescale ⟨τ̄_L⟩_L(c) (`tauLL`,
crest-length-weighted mean), each with its standard error.

**Figure S1.** Bin means and standard errors of R = σ̃_Lτ − C_Lτ against c.

**Figure S3.** The share of the covariance term in the timescale,
σ / (⟨τ_L⟩⟨Lt_Ao⟩ + σ), per acquisition and 0.6 m/s speed bin.

The values are those plotted in the paper. They were produced from the
whitecap-by-whitecap statistics of the stereo reconstructions. The raw stereo
imagery, of the order of tens of terabytes, is not included.

## License and citation

The code is released under the MIT License (`LICENSE`). Please cite the paper
and this archive; `CITATION.cff` holds the metadata, and each archived version
carries its own DOI.
