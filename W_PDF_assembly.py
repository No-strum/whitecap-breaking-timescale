import os
import glob
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker

from figure_panel_frames import panel_label

base_dir = r"W_stat/acq_data"
# panel labels of the paper figures (Figure 3: dimensionless covariances, ZT 2026-11-26)
PAPER_PANELS = {
    'int_0_1_fracctaubarcbartau_d_t_t_A_0': '(a)',
    'int_0_1_fractauLbartaubarL_d_t_t_A_0': '(b)',
    'int_0_1_fraccLbarcbarL_d_t_t_A_0': '(c)',
    'int_0_1_fraccLtaubarcbarLbartau_d_t_t_A_0': '(d)',
}

# Publication font sizes, matching W_scatter_assemble.py so the panels of one
# paper figure (and neighbouring figures) carry the same type size after the
# figures are tiled and reduced to the journal column (ZT 2026-12-03). These
# were 24/20 before, noticeably smaller than every other paper figure.
PDF_LABEL_FONTSIZE = 32
PDF_TICK_FONTSIZE = 24
PDF_COLORBAR_LABELSIZE = 28
PDF_COLORBAR_TICKSIZE = 24

# save_label -> x-axis label for the PDF assemblies (ZT 2026-12-02).
# The paper's symbols are used wherever the paper defines one, so the figures
# read with the text: the four covariance integrals are exactly the
# dimensionless moments of equation (CLTcova), t_{A_o}/A_o carry the letter-o
# subscript used throughout main.tex, and the projected crest length is \bar{L}
# (equation Lbar). Labels not listed here fall back to the `name` W_stat stored.
# mathtext only (no usetex), so every entry below was test-rendered.
PDF_X_LABELS = {
    # --- Figure 3 of the paper: dimensionless covariances -------------------
    'int_0_1_fracctaubarcbartau_d_t_t_A_0': r'$\widetilde{\sigma}_{c\tau}$',
    'int_0_1_fractauLbartaubarL_d_t_t_A_0': r'$\widetilde{\sigma}_{L\tau}$',
    'int_0_1_fraccLbarcbarL_d_t_t_A_0': r'$\widetilde{\sigma}_{cL}$',
    'int_0_1_fraccLtaubarcbarLbartau_d_t_t_A_0': r'$\widetilde{\mu}_{cL\tau}$',
    # --- shape and flocculence factors --------------------------------------
    'mathcalC_Ltau': r'$\mathcal{C}_{L\tau}$',
    'Shape_Factor_mathcalC_Ltau': r'$\mathcal{C}_{L\tau}$',   # older save_label
    'mathcalC_Ltau_widetildesigma_Ltau': r'$\mathcal{C}_{L\tau}-\widetilde{\sigma}_{L\tau}$',
    'barbeta': r'$\bar{\beta}$',
    # --- event timing, area, energetics -------------------------------------
    'Breaking_Duration_s': r'$t_{A_o}$ (s)',
    'Maximum_Area_m_2': r'$A_o$ (m$^2$)',
    'Tau_Growth_s': r'$\tau_\mathrm{growth}$ (s)',
    'Tau_Decay_s': r'$\tau_\mathrm{decay}$ (s)',
    'Tau_Degas_s': r'$\tau_\mathrm{degas}$ (s)',
    'Energy_J': r'$E$ (J)',
    'Breaking_Strength_b': r'$b$',
    # --- crest length: the three measures compared in W_stat ----------------
    'crest_length_proj': r'$\bar{L}$ (m)',
    'crest_length_arc': r'$\bar{L}_\mathrm{arc}$ (m)',
    'crest_length_feret': r'$\bar{L}_\mathrm{Feret}$ (m)',
    # --- wave-front slope ---------------------------------------------------
    'Wave_front_Slope_S_wf': r'$S_\mathrm{wf}$',
    'S_wf_mwl': r'$S_\mathrm{wf}$ (mean water level)',
    'S_wf_crest_to_trough': r'$S_\mathrm{wf}$ (crest to trough)',
    # --- breaking speed: four candidate definitions of \bar{c}_b, and each
    #     normalised by the peak phase speed c_p. The 5-95% pixelwise mean is
    #     the one the paper adopts (equation speed_EV), so it gets the bare
    #     symbol; the others are tagged by their definition. Note that
    #     barc_i_s_i_5text_95 pools every frame's speed rather than one value
    #     per event, so it is an instantaneous speed, not an event mean.
    'barc_i_operatornamemean_left_s_i_5text_95_right': r'$\bar{c}_b$ (m/s)',
    'barc_i_operatornamemean_left_s_i_5text_95_right___c_p': r'$\bar{c}_b / c_p$',
    'barc_i_operatornamemean_left_s_i_67text_100_right': r'$\bar{c}_b^{\,67-100\%}$ (m/s)',
    'barc_i_operatornamemean_left_s_i_67text_100_right___c_p': r'$\bar{c}_b^{\,67-100\%} / c_p$',
    'barc_i_s_i_5text_95': r'$s_i^{\,5-95\%}$ (m/s)',
    'barc_i_s_i_5text_95___c_p': r'$s_i^{\,5-95\%} / c_p$',
    'barc_i_fracint_0_t_A_0_c_t_dtt_A_0':
        r'$\bar{c}_b = \int_0^{t_{A_o}}\! c\,\mathrm{d}t / t_{A_o}$ (m/s)',
    'barc_i_fracint_0_t_A_0_c_t_dtt_A_0___c_p':
        r'$\bar{c}_b = \int_0^{t_{A_o}}\! c\,\mathrm{d}t / t_{A_o} / c_p$',
}

pdf_prefix = "whitecap_stat_PDF_1D_"

# Explicit x_lim values passed to plot_whitecap_PDF_1D(...) in W_stat.py, keyed by
# the safe_filename'd save_label. Fallback for .mat files saved before x_lim was
# persisted (see plot_whitecap_PDF_1D's x_lim= arguments in W_stat.py).
EXPLICIT_X_LIM = {
    'beta_ori': (0, 1),
    'beta_physical': (0, 1),
    'beta_pixel': (0, 1),
    'beta_tail': (0, 1),
    'crest_length_arc': (0, 10),
    'crest_length_feret': (0, 10),
    'crest_length_proj': (0, 10),
    'barc_i_s_i_5text_95': (0, 10),
    'barc_i_operatornamemean_left_s_i_67text_100_right': (0, 10),
    'barc_i_fracint_0_t_A_0_c_t_dtt_A_0': (0, 10),
    'barc_i_operatornamemean_left_s_i_5text_95_right': (0, 10),
    'barc_i_s_i_5text_95___c_p': (0, 1),
    'barc_i_operatornamemean_left_s_i_67text_100_right___c_p': (0, 1),
    'barc_i_fracint_0_t_A_0_c_t_dtt_A_0___c_p': (0, 1),
    'barc_i_operatornamemean_left_s_i_5text_95_right___c_p': (0, 1),
    'int_0_1_fraccLbarcbarL_d_t_t_A_0': (-0.6, 0.6),
    'int_0_1_fracctaubarcbartau_d_t_t_A_0': (-0.6, 0.6),
    'int_0_1_fractauLbartaubarL_d_t_t_A_0': (-0.6, 0.6),
    'int_0_1_fraccLtaubarcbarLbartau_d_t_t_A_0': (-0.6, 0.6),
    'Shape_Factor_mathcalC_Ltau': (-0.6, 0.6),
    'mathcalC_Ltau': (-0.6, 0.6),
    # C_Ltau - sigma_Ltau (W_stat; same safe_filename as the former ratio C/sigma)
    'mathcalC_Ltau_widetildesigma_Ltau': (-0.3, 0.3),
    # breaking strength: the range used by the lab/field compilations
    'Breaking_Strength_b': (1e-5, 1e-1),
    # beta_bar (W_stat, ZT 2026-11-19); ~1 % of events lie above 1.2
    'barbeta': (0, 1.2),
}

# Labels whose assembly is always drawn on the EXPLICIT_X_LIM range, even when
# the per-acquisition .mat saved an automatic (peak +/- 3 std) x_lim. Keeps the
# covariance and shape-factor PDFs on a common -0.6 .. 0.6 axis.
FORCE_EXPLICIT_X_LIM = {
    'int_0_1_fraccLbarcbarL_d_t_t_A_0',
    'int_0_1_fracctaubarcbartau_d_t_t_A_0',
    'int_0_1_fractauLbartaubarL_d_t_t_A_0',
    'int_0_1_fraccLtaubarcbarLbartau_d_t_t_A_0',
    'mathcalC_Ltau',
    'mathcalC_Ltau_widetildesigma_Ltau',
    'Shape_Factor_mathcalC_Ltau',
    'Breaking_Strength_b',
    'barbeta',
}

# PDFs drawn per unit log10(x) rather than per unit x (see rebinned_pdf).
PDF_IN_LOG10 = {'Breaking_Strength_b'}

# Every PDF is re-histogrammed from the saved per-event values (`props`) on one
# grid shared by all acquisitions (see common_edges). The saved W_stat bins are
# 100 per acquisition over that acquisition's own min..max, so their width
# differs between acquisitions; they are used only for .mat files without props.
FIXED_BIN_WIDTH = {   # save_label -> bin width, grid anchored at 0
    'int_0_1_fraccLbarcbarL_d_t_t_A_0': 0.03,
    'int_0_1_fracctaubarcbartau_d_t_t_A_0': 0.03,
    'int_0_1_fractauLbartaubarL_d_t_t_A_0': 0.03,
    'int_0_1_fraccLtaubarcbarLbartau_d_t_t_A_0': 0.03,
    'mathcalC_Ltau': 0.03,
    'Shape_Factor_mathcalC_Ltau': 0.03,
    'mathcalC_Ltau_widetildesigma_Ltau': 0.01,
    'barbeta': 0.03,
}
# Assemblies drawn on an x range symmetric about 0, with a dashed line at 0.
ZERO_CENTRED = {'mathcalC_Ltau_widetildesigma_Ltau'}
# Bins across the plotted x range for the remaining labels (~ the old 100 / 3).
COMMON_BINS_IN_VIEW = 34
FRAME_RATE = 12
# Whole-frame t_A0 bins, identical to W_scatter_assemble.FRAME_BIN_EDGES.
FRAME_BIN_STARTS = np.unique(np.round(np.geomspace(1, 121, 22)).astype(int))
FRAME_QUANTISED_PDF = {'Breaking_Duration_s'}

# Fallback only (records without props): pool this many adjacent saved bins.
PDF_BIN_GROUP = {
    # The c PDF has sparse tail bins; pool three adjacent bins before plotting.
    'barc_i_operatornamemean_left_s_i_5text_95_right': 3,
    # t_A0 is frame-quantised (12 Hz), so use a wider pool to reduce empty
    # gaps between attainable duration values.
    'Breaking_Duration_s': 6,
    'int_0_1_fraccLbarcbarL_d_t_t_A_0': 3,
    'int_0_1_fracctaubarcbartau_d_t_t_A_0': 3,
    'int_0_1_fractauLbartaubarL_d_t_t_A_0': 3,
    'int_0_1_fraccLtaubarcbarLbartau_d_t_t_A_0': 3,
    'mathcalC_Ltau': 3,
    'Shape_Factor_mathcalC_Ltau': 3,   # older save_label of the same PDF
}

# For these two PDFs, stop each acquisition curve after its first invalid
# pooled bin. Leading empty bins are retained as gaps so the curve can start
# at its first valid value.
PDF_TRUNCATE_AFTER_INVALID = {
    'barc_i_operatornamemean_left_s_i_5text_95_right',
    'Breaking_Duration_s',
}


def pool_pdf_bins(bin_centers, pdf, bin_edges, group, x_log):
    """Merge `group` adjacent histogram bins into one wider bin.

    The pooled density is the width-weighted mean of the member densities
    (i.e. the probability mass of the members divided by the pooled width),
    so the PDF still integrates to one. The pooled centre is the midpoint of
    the pooled bin (geometric midpoint on a log x-axis).
    """
    if group <= 1 or bin_centers.size == 0:
        return bin_centers, pdf
    if bin_edges is None or bin_edges.size != bin_centers.size + 1:
        step = np.diff(bin_centers)
        bin_edges = np.concatenate([[bin_centers[0] - step[0] / 2],
                                    bin_centers[:-1] + step / 2,
                                    [bin_centers[-1] + step[-1] / 2]])
    widths = np.diff(bin_edges)
    pooled_x = []
    pooled_pdf = []
    for start in range(0, bin_centers.size, group):
        stop = min(start + group, bin_centers.size)
        lo, hi = bin_edges[start], bin_edges[stop]
        w = widths[start:stop]
        pooled_pdf.append(np.sum(pdf[start:stop] * w) / np.sum(w))
        pooled_x.append(np.sqrt(lo * hi) if x_log else 0.5 * (lo + hi))
    return np.asarray(pooled_x), np.asarray(pooled_pdf)


def common_edges(save_label, records, x_lim, x_log):
    """One set of bin edges for every acquisition of `save_label`, covering all events.

    Fixed-width labels use a grid anchored at 0; frame-quantised t_A0 uses the
    whole-frame bins of the scatter figures (extended geometrically past 121
    frames if needed); the rest use COMMON_BINS_IN_VIEW bins across `x_lim`,
    continued with the same step until the pooled data range is covered.
    """
    pooled = np.concatenate([r['props'] for r in records])
    pooled = pooled[np.isfinite(pooled) & ((pooled > 0) if x_log else True)]
    lo, hi = pooled.min(), pooled.max()
    if save_label in FIXED_BIN_WIDTH:
        w = FIXED_BIN_WIDTH[save_label]
        return np.arange(np.floor(lo / w), np.ceil(hi / w) + 1) * w
    if save_label in FRAME_QUANTISED_PDF:
        starts = FRAME_BIN_STARTS
        ratio = starts[-1] / starts[-2]
        while (starts[-1] - 0.5) / FRAME_RATE <= hi:
            starts = np.append(starts, int(np.ceil(starts[-1] * ratio)))
        return (starts - 0.5) / FRAME_RATE
    view = x_lim if x_lim is not None else (lo, hi)
    if x_log:
        view = (view[0] if view[0] > 0 else lo, view[1])
        step = np.log10(view[1] / view[0]) / COMMON_BINS_IN_VIEW
        k = np.arange(np.floor(np.log10(lo / view[0]) / step),
                      np.ceil(np.log10(hi / view[0]) / step) + 1)
        return view[0] * 10 ** (k * step)
    step = (view[1] - view[0]) / COMMON_BINS_IN_VIEW
    k = np.arange(np.floor((lo - view[0]) / step), np.ceil((hi - view[0]) / step) + 1)
    return view[0] + k * step


def rebinned_pdf(values, edges, x_log, in_log10=False):
    """Density of one acquisition's events on the shared edges (integrates to one).

    in_log10 gives the density per unit log10(x) instead of per unit x. Use it
    for quantities that span decades (b): their per-unit-x density rises without
    bound towards small x on a log axis, so it cannot be compared with published
    compilations, which are drawn per decade.
    """
    values = values[np.isfinite(values) & ((values > 0) if x_log else True)]
    if in_log10:
        pdf, _ = np.histogram(np.log10(values), bins=np.log10(edges), density=True)
    else:
        pdf, _ = np.histogram(values, bins=edges, density=True)
    centers = np.sqrt(edges[:-1] * edges[1:]) if x_log else 0.5 * (edges[:-1] + edges[1:])
    return centers, pdf


def trim_counts_around_peak(bin_centers, counts):
    """Keep the contiguous non-empty run that contains the busiest bin.

    trim_pdf_after_first_invalid anchors on the FIRST valid bin, which is right
    for the PDFs because their saved x_lim already brackets the peak. A count
    histogram here is binned over the full pooled data range, so a lone
    single-event bin out in the sparse low-c tail would truncate the curve
    before its body ever starts. Anchoring on the peak and applying the same
    stop-at-the-first-gap rule outwards in both directions avoids that.
    """
    finite = np.isfinite(bin_centers) & np.isfinite(counts) & (counts > 0)
    if not np.any(finite):
        return bin_centers[:0], counts[:0]
    peak = int(np.argmax(np.where(finite, counts, -np.inf)))
    fwd_x, fwd_y = trim_pdf_after_first_invalid(bin_centers[peak:], counts[peak:])
    back_x, back_y = trim_pdf_after_first_invalid(
        bin_centers[:peak + 1][::-1], counts[:peak + 1][::-1])
    return (np.concatenate([back_x[::-1][:-1], fwd_x]),
            np.concatenate([back_y[::-1][:-1], fwd_y]))


def trim_pdf_after_first_invalid(bin_centers, pdf):
    """Keep a curve through its first valid run and stop at the first gap."""
    valid = np.isfinite(bin_centers) & np.isfinite(pdf) & (pdf > 0)
    valid_indices = np.flatnonzero(valid)
    if valid_indices.size == 0:
        return bin_centers[:0], pdf[:0]

    start = valid_indices[0]
    invalid_after_start = np.flatnonzero(~valid & (np.arange(valid.size) > start))
    stop = invalid_after_start[0] if invalid_after_start.size else valid.size
    return bin_centers[:stop], pdf[:stop]


# Collect every saved PDF, grouped by save_label (the safe_filename'd `name`), tagged with the acquisition U10.
records_by_label = {}
for pdf_path in glob.glob(os.path.join(base_dir, '**', pdf_prefix + '*.mat'), recursive=True):
    acq_dir = os.path.dirname(pdf_path)
    fname = os.path.basename(pdf_path)
    save_label = fname[len(pdf_prefix):-len('.mat')]

    # U10 lives in At_cb.mat alongside the PDF (same convention as W_acq.py)
    u10 = np.nan
    at_path = os.path.join(acq_dir, 'At_cb.mat')
    if os.path.exists(at_path):
        try:
            at_mat = sio.loadmat(at_path, squeeze_me=True, struct_as_record=False)
            u10 = float(at_mat.get('U10', np.nan))
        except Exception as exc:
            print(f"Could not read U10 in {acq_dir}: {exc}")

    try:
        mat = sio.loadmat(pdf_path, squeeze_me=True)
    except Exception as exc:
        print(f"Error loading {pdf_path}: {exc}")
        continue

    # x_lim is the zoomed view range each acquisition's own PDF PNG was rendered
    # with (peak +/- 3 std, clipped to data). Older .mat files predate this field,
    # so fall back to the literal x_lim passed at the W_stat.py call site.
    x_lim = None
    if save_label in FORCE_EXPLICIT_X_LIM:
        x_lim = EXPLICIT_X_LIM[save_label]
    elif 'x_lim' in mat:
        x_lim_arr = np.asarray(mat['x_lim'], dtype=float).ravel()
        if x_lim_arr.size == 2 and np.all(np.isfinite(x_lim_arr)):
            x_lim = (float(x_lim_arr[0]), float(x_lim_arr[1]))
    if x_lim is None:
        x_lim = EXPLICIT_X_LIM.get(save_label)

    records_by_label.setdefault(save_label, []).append({
        'path': acq_dir,
        'u10': u10,
        'bin_centers': np.asarray(mat['bin_centers'], dtype=float).ravel(),
        'pdf': np.asarray(mat['pdf'], dtype=float).ravel(),
        'bin_edges': (np.asarray(mat['bin_edges'], dtype=float).ravel()
                      if 'bin_edges' in mat else None),
        # raw per-event values, so counts can be rebinned without touching W_stat
        'props': (np.asarray(mat['props'], dtype=float).ravel()
                  if 'props' in mat else None),
        'if_x_log': bool(np.ravel(mat['if_x_log'])[0]),
        'if_y_log': bool(np.ravel(mat['if_y_log'])[0]),
        'name': str(mat['name']),
        'x_lim': x_lim,
    })

if not records_by_label:
    raise RuntimeError(f"No {pdf_prefix}*.mat files found under {base_dir}.")

# Shared U10 colour scale across all assembly figures.
all_u10 = [r['u10'] for recs in records_by_label.values() for r in recs
           if not np.isnan(r['u10'])]
norm_u10 = mcolors.Normalize(vmin=min(all_u10), vmax=max(all_u10)) if all_u10 else None
cmap = cm.jet

for save_label, records in records_by_label.items():
    records.sort(key=lambda d: (np.isnan(d['u10']), d['u10']))
    meta = records[0]
    x_lims = [r['x_lim'] for r in records if r['x_lim'] is not None]
    view = (min(lo for lo, hi in x_lims), max(hi for lo, hi in x_lims)) if x_lims else None
    have_props = all(r['props'] is not None and r['props'].size for r in records)
    edges = common_edges(save_label, records, view, meta['if_x_log']) if have_props else None

    fig, ax = plt.subplots(figsize=(12, 9))
    for r in records:
        if norm_u10 is not None and not np.isnan(r['u10']):
            color = cmap(norm_u10(r['u10']))
        else:
            color = 'gray'
        if edges is not None:
            plot_x, plot_pdf = rebinned_pdf(r['props'], edges, r['if_x_log'],
                                            in_log10=save_label in PDF_IN_LOG10)
        else:
            plot_x, plot_pdf = pool_pdf_bins(
                r['bin_centers'], r['pdf'], r['bin_edges'],
                PDF_BIN_GROUP.get(save_label, 1), r['if_x_log']
            )
        if save_label in PDF_TRUNCATE_AFTER_INVALID:
            plot_x, plot_pdf = trim_pdf_after_first_invalid(plot_x, plot_pdf)
        ax.plot(plot_x, plot_pdf, color=color, linewidth=4, alpha=0.6)

    if norm_u10 is not None:
        cbar = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm_u10), ax=ax)
        cbar.set_label('U10 [m/s]', fontsize=PDF_COLORBAR_LABELSIZE)
        cbar.ax.tick_params(labelsize=PDF_COLORBAR_TICKSIZE)

    ax.set_ylabel("PDF", fontsize=PDF_LABEL_FONTSIZE)
    x_label = PDF_X_LABELS.get(save_label)
    if x_label is None:
        x_label = meta['name']
        print(f"Note: '{save_label}' has no PDF_X_LABELS entry; labelling the x axis "
              f"with the name W_stat saved ({x_label}).")
    ax.set_xlabel(x_label, fontsize=PDF_LABEL_FONTSIZE)
    # ax.set_title(f"PDF of Whitecap {meta['name']} (all acquisitions)", fontsize=28)
    if meta['if_x_log']:
        ax.set_xscale('log')
        ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    if meta['if_y_log']:
        ax.set_yscale('log')

    # Match the zoomed range each acquisition's own PDF plot used, rather than
    # autoscaling to the full histogram domain (which can be dominated by a
    # single acquisition's long tail and span many more decades than any
    # individual acquisition plot ever showed).
    if view is not None:
        if save_label in ZERO_CENTRED:
            half = max(abs(view[0]), abs(view[1]))
            view = (-half, half)
            ax.axvline(0, color='black', linestyle='--', linewidth=2, zorder=1)
        ax.set_xlim(view)
    else:
        print(f"Warning: no x_lim saved for '{save_label}' (regenerate acq_data with the "
              f"updated W_stat.py to get a properly zoomed assembly plot).")

    ax.grid(True, which='both', linestyle='--', linewidth=0.7, alpha=0.7)
    ax.tick_params(axis='both', labelsize=PDF_TICK_FONTSIZE)
    if save_label in PAPER_PANELS:
        panel_label(ax, PAPER_PANELS[save_label])
    fig.tight_layout()

    output_path = os.path.join(base_dir, f'PDF_assembly_{save_label}.png')
    fig.savefig(output_path, dpi=600, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved assembly of {len(records)} PDFs to {output_path}"
          + ("" if edges is not None else "  [no props: pooled saved bins]"))

# ---------------------------------------------------------------------------
# Event-count histograms, rendered from the same records as the PDFs above.
#
# plot_whitecap_PDF_1D saves `props` (the raw per-event values) alongside the
# density, so counts need no extra source and no W_stat rerun: just rebin props.
#
# Rebinning rather than reusing the saved `bin_edges` matters for frame
# quantised quantities. t_A0 is a multiple of 1/f and takes ~45 distinct values,
# but W_stat saves 100 log-spaced edges, so ~60% of bins land between attainable
# values and come out empty - the saved density is a comb of spikes separated by
# zeros. Labels listed in FRAME_QUANTISED get one bin per frame instead.
# ---------------------------------------------------------------------------
COUNT_BIN_WIDTH = 0.2        # m/s; the velocity grid W_stat.py bins Lambda on

# save_label -> axis label for the count figures. Add a label here to get one.
COUNT_LABELS = {
    'barc_i_operatornamemean_left_s_i_5text_95_right': r'$c$ (m/s)',
    # letter-o subscript, matching the paper (see PDF_X_LABELS); the Python
    # attribute stays w.t_A0.
    'Breaking_Duration_s': r'$t_{A_o}$ (s)',
}
FRAME_QUANTISED = {'Breaking_Duration_s'}

for save_label, x_label in COUNT_LABELS.items():
    records = records_by_label.get(save_label)
    if not records:
        print(f"No {pdf_prefix}{save_label}.mat records; skipping its count histogram.")
        continue
    if any(r['props'] is None for r in records):
        print(f"'{save_label}' has records without saved props; skipping its "
              f"count histogram (regenerate acq_data with the updated W_stat.py).")
        continue

    records.sort(key=lambda d: (np.isnan(d['u10']), d['u10']))
    pooled = np.concatenate([r['props'] for r in records])
    pooled = pooled[np.isfinite(pooled) & (pooled > 0)]

    # Bin edges shared by every acquisition so the curves are comparable, and
    # uniform in width so the counts stay proportional to the density: with
    # log-spaced bins the count per bin is p(x)*dx with dx growing as x, so the
    # curve traces p(x)*x and its peak sits above the PDF's.
    if save_label in FRAME_QUANTISED:
        k_max = int(round(pooled.max() * FRAME_RATE))
        edges = (np.arange(1, k_max + 2) - 0.5) / FRAME_RATE
    else:
        edges = np.arange(0.0, pooled.max() + COUNT_BIN_WIDTH, COUNT_BIN_WIDTH)
    centers = 0.5 * (edges[:-1] + edges[1:])

    fig, ax = plt.subplots(figsize=(12, 9))
    plot_x_max = 0.0
    for r in records:
        if norm_u10 is not None and not np.isnan(r['u10']):
            color = cmap(norm_u10(r['u10']))
        else:
            color = 'gray'
        values = r['props']
        counts, _ = np.histogram(values[np.isfinite(values) & (values > 0)], bins=edges)
        plot_x, plot_counts = centers, counts.astype(float)
        if save_label in PDF_TRUNCATE_AFTER_INVALID:
            # Same stop-at-the-first-gap rule as the PDFs, anchored on the peak
            # rather than the first valid bin (see trim_counts_around_peak).
            plot_x, plot_counts = trim_counts_around_peak(plot_x, plot_counts)
        else:
            # Zero counts cannot sit on a log y-axis; break the line so empty
            # bins read as gaps rather than being silently bridged.
            plot_counts = np.where(plot_counts > 0, plot_counts, np.nan)
        ax.plot(plot_x, plot_counts, color=color, linewidth=4, alpha=0.6)
        if plot_x.size:
            plot_x_max = max(plot_x_max, float(plot_x[-1]))

    if norm_u10 is not None:
        cbar = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm_u10), ax=ax)
        cbar.set_label('U10 [m/s]', fontsize=PDF_COLORBAR_LABELSIZE)
        cbar.ax.tick_params(labelsize=PDF_COLORBAR_TICKSIZE)

    # Keep the original uniform count bins; duration is displayed on log x.
    # Log y accommodates the several-decade range in counts.
    ax.set_yscale('log')
    if save_label == 'Breaking_Duration_s':
        ax.set_xscale('log')
        ax.set_xlim(edges[0], plot_x_max * 1.03)
    else:
        ax.set_xlim(0, plot_x_max * 1.03)
    ax.set_xlabel(x_label, fontsize=PDF_LABEL_FONTSIZE)
    ax.set_ylabel('Number of events', fontsize=PDF_LABEL_FONTSIZE)
    ax.grid(True, which='both', linestyle='--', linewidth=0.7, alpha=0.7)
    ax.tick_params(axis='both', labelsize=PDF_TICK_FONTSIZE)
    fig.tight_layout()

    output_path = os.path.join(base_dir, f'PDF_assembly_counts_{save_label}.png')
    fig.savefig(output_path, dpi=600, bbox_inches='tight')
    if save_label == 'Breaking_Duration_s':
        fig.savefig(os.path.splitext(output_path)[0] + '.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f"Saved event-count histogram of {len(records)} acquisitions "
          f"({pooled.size} events) to {output_path}")
