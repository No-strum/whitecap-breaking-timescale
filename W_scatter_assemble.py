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
# panel labels of the paper figures (Figure 4a, Figure 6, ZT 2026-11-26)
PAPER_PANELS = {'cltauCov': '(a)', 'BetaC': '(a)', 'cltauC': '(b)', 'Ta0Beta_ll': '(c)',
                'Ta0cltau_l': '(d)'}
# Wide-bin averages are taken over the individual events (x, y saved by W_stat.py) in
# bins shared by all acquisitions of a figure, with the bin centre as the plotted x.
# Breaking-speed axes use three of W_stat.py's 0.2 m/s bins per wide bin, t_A0 axes the
# whole-frame bins below, and other axes WIDE_BINS_OTHER bins over the pooled data range
# (W_stat.py saves 49 bins for those, so about the same as three saved bins per wide bin).
VELOCITY_EDGES = np.arange(0.4, 10, 0.2)[::3]
VELOCITY_EDGES = np.append(VELOCITY_EDGES, np.arange(0.4, 10, 0.2)[-1])
WIDE_BINS_OTHER = 17

# Large-format publication styling, following the 12 x 9 inch acquisition
# overlays in W_acq.py. Tick and spine weights are strengthened here as well
# so the saved 600 dpi figures remain legible after journal-page reduction.
PAPER_FIGSIZE = (12, 9)
PAPER_LINEWIDTH = 4.0
PAPER_LINE_ALPHA = 0.60
PAPER_MARKER_SIZE = 60
PAPER_MARKER_ALPHA = 0.90
PAPER_ERROR_LINEWIDTH = 2.0
PAPER_ERROR_CAPSIZE = 5
PAPER_LABEL_FONTSIZE = 32
PAPER_TICK_FONTSIZE = 24
PAPER_COLORBAR_LABELSIZE = 28
PAPER_COLORBAR_TICKSIZE = 24
PAPER_LEGEND_FONTSIZE = 26
PAPER_SPINE_WIDTH = 1.8
PAPER_MAJOR_TICK_WIDTH = 1.8
PAPER_MINOR_TICK_WIDTH = 1.3
MINIMUM_MAJOR_TICKS = 4

# save_label of every scatter whose per-acquisition binned-average line (+ SE
# error bars) we want to overlay. These are the names passed as save_label= to
# plot_whitecap_scatter(...) in W_stat.py; each acquisition writes them to
# {base_dir}/{acq_dir}/{save_label}.mat.
SCATTER_LABELS = [
    'BetaC',
    'BetaTau',
    'BetaL',
    'cltauC',
    'cltauCov',
    'cltauR',
    'cltauL',
    'cltauTau',
    'A0_vs_tA0',
    'A0_vs_Tg',
    'CT',
    'CwinT',
    'Betacltau',
    'Ta0cltau',
    'Ta0Beta_ll',
    'Ta0cltau_l',
    'BetaZp',
    # breaking strength b (W_stat section 7)
    'A0_vs_b',
    'tA0_vs_b',
    'L_vs_b',
    'c_vs_b',
    'Swf_vs_b',
    # wave-front slope vs speed (W_stat section 8)
    'CwinSwf',
    'c_vs_Swf',
]

# Major-tick subdivisions per decade for log x axes whose default labels overlap.
LOG_X_SUBS = {'BetaZp': (1.0, 3.0), 'Swf_vs_b': (1.0,)}   # Swf_vs_b: decades only (1-2-5 labels overlapped)

# Fixed y-axis range for these assemblies (applied after all other axis handling).
Y_LIM = {
    'BetaC': (0, 1),
    'Ta0Beta_ll': (0, 1),
    # the 1e-5..1e-1 b axis shared by every b figure (W_stat.B_YLIM)
    'A0_vs_b': (1e-5, 1e-1),
    'tA0_vs_b': (1e-5, 1e-1),
    'L_vs_b': (1e-5, 1e-1),
    'c_vs_b': (1e-5, 1e-1),
    'Swf_vs_b': (1e-5, 1e-1),
}
MATCHED_LINEAR_Y = {'BetaC', 'Ta0Beta_ll', 'cltauC', 'Ta0cltau_l'}

# x_log / y_log fallbacks for .mat files saved before those flags were persisted
# (they mirror the x_log=/y_log= arguments at the W_stat.py call sites). Labels
# not listed here default to linear on both axes.
AXIS_LOG_FALLBACK = {
    'BetaC':      (True,  False),
    'BetaTau':    (True,  True),
    'BetaL':      (True,  False),
    'cltauC':     (True,  False),
    'cltauCov':   (False, False),
    'cltauR':     (True,  False),
    'cltauL':     (True,  False),
    'cltauTau':   (True,  True),
    'A0_vs_tA0':  (True,  True),
    'A0_vs_Tg':   (True,  True),
    'CT':         (True,  True),
    'CwinT':      (True,  True),
    'Betacltau':  (False, False),
    'Ta0Beta':    (False, False),
    'Ta0cltau':   (False, False),
    'Ta0Beta_ll':  (True, True),
    'Ta0cltau_l': (True, False),
    'BetaZp':     (True,  False),
    'A0_vs_b':    (True,  True),
    'tA0_vs_b':   (True,  True),
    'L_vs_b':     (True,  True),
    'c_vs_b':     (True,  True),
    'Swf_vs_b':   (True,  True),
    'CwinSwf':    (True,  True),
    'c_vs_Swf':   (True,  True),
}


def format_yerr(line_y, se, y_log):
    """Shape a symmetric SE array into a matplotlib yerr, keeping bars positive
    on a log y-axis (same asymmetric treatment as plot_whitecap_scatter)."""
    se = np.asarray(se, dtype=float)
    if y_log:
        with np.errstate(divide='ignore', invalid='ignore'):
            factor = np.where(line_y > 0, se / line_y, 0.0)
        upper = line_y * (1 + factor) - line_y
        lower = line_y - line_y / (1 + factor)
        return np.vstack([np.nan_to_num(lower), np.nan_to_num(upper)])
    return se


def is_velocity_axis(label):
    """Identify breaking-velocity axes from their saved MATLAB label."""
    label_lower = str(label).lower()
    return 'velocity' in label_lower or '(m/s)' in label_lower


def decimal_log_tick(value, _position):
    """Render a positive log tick as a plain decimal, never scientific form."""
    if not np.isfinite(value) or value <= 0:
        return ''
    return np.format_float_positional(
        value, precision=4, unique=False, fractional=False, trim='-'
    )


def style_decimal_log_axis(axis):
    """Use at least four readable decimal labels on a logarithmic axis."""
    limits = (axis.axes.get_xlim() if axis.axis_name == 'x'
              else axis.axes.get_ylim())
    low, high = sorted(limits)
    if not (np.isfinite(low) and np.isfinite(high) and 0 < low < high):
        return

    # Start with the sparsest conventional log grid and add subdivisions only
    # until four labels fall inside the visible limits. This preserves clean
    # decade ticks on wide axes while preventing sparse narrow-range axes.
    subdivision_options = (
        (1.0,),
        (1.0, 2.0, 5.0),
        (1.0, 2.0, 3.0, 5.0),
        (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0),
    )
    major_locator = None
    major_subs = subdivision_options[-1]
    for candidate_subs in subdivision_options:
        candidate_locator = ticker.LogLocator(
            base=10.0, subs=candidate_subs, numticks=100
        )
        candidate_ticks = np.asarray(
            candidate_locator.tick_values(low, high), dtype=float
        )
        visible_count = np.count_nonzero(
            np.isfinite(candidate_ticks)
            & (candidate_ticks >= low)
            & (candidate_ticks <= high)
        )
        if visible_count >= MINIMUM_MAJOR_TICKS:
            major_locator = candidate_locator
            major_subs = candidate_subs
            break

    if major_locator is None:
        # Extremely narrow log ranges may contain fewer than four conventional
        # positions, so fall back to four geometrically spaced decimal labels.
        major_locator = ticker.FixedLocator(
            np.geomspace(low, high, MINIMUM_MAJOR_TICKS)
        )

    minor_subs = tuple(
        float(value) for value in range(2, 10)
        if not any(np.isclose(value, major) for major in major_subs)
    )
    axis.set_major_locator(major_locator)
    axis.set_major_formatter(ticker.FuncFormatter(decimal_log_tick))
    axis.set_minor_locator(
        ticker.LogLocator(base=10.0, subs=minor_subs, numticks=100)
    )
    axis.set_minor_formatter(ticker.NullFormatter())


def style_linear_axis(axis):
    """Keep four or more labelled ticks on a linear paper axis."""
    limits = (axis.axes.get_xlim() if axis.axis_name == 'x'
              else axis.axes.get_ylim())
    low, high = sorted(limits)
    locator = ticker.MaxNLocator(nbins=6, min_n_ticks=MINIMUM_MAJOR_TICKS)
    axis.set_major_locator(locator)
    axis.set_minor_locator(ticker.AutoMinorLocator(2))

    visible_ticks = np.asarray(locator.tick_values(low, high), dtype=float)
    visible_count = np.count_nonzero(
        np.isfinite(visible_ticks)
        & (visible_ticks >= low)
        & (visible_ticks <= high)
    )
    if visible_count < MINIMUM_MAJOR_TICKS:
        axis.set_major_locator(
            ticker.FixedLocator(np.linspace(low, high, MINIMUM_MAJOR_TICKS))
        )


def apply_paper_axis_style(ax):
    """Apply the shared axis hierarchy used by every assembled scatter."""
    for axis in (ax.xaxis, ax.yaxis):
        if axis.get_scale() == 'linear':
            style_linear_axis(axis)
    for spine in ax.spines.values():
        spine.set_linewidth(PAPER_SPINE_WIDTH)
    ax.tick_params(
        axis='both', which='major', labelsize=PAPER_TICK_FONTSIZE,
        length=8, width=PAPER_MAJOR_TICK_WIDTH, direction='in',
        top=True, right=True
    )
    ax.tick_params(
        axis='both', which='minor', length=5, width=PAPER_MINOR_TICK_WIDTH,
        direction='in', top=True, right=True
    )


# t_A0 is a whole number of frames (k / FRAME_RATE). W_stat bins the t_A0 scatters
# with 50 log bins over each acquisition's own range, so the bins differ between
# acquisitions and many fall between attainable values. These labels are rebinned
# here from the raw points on one shared grid of whole-frame bins: one frame per
# bin up to 5 frames, then wider bins growing roughly geometrically.
FRAME_RATE = 12
FRAME_BINNED_LABELS = {'Ta0cltau_l', 'Ta0Beta_ll', 'Ta0cltau', 'Ta0Beta'}
FRAME_BIN_STARTS = np.unique(np.round(np.geomspace(1, 121, 22)).astype(int))   # in frames
FRAME_BIN_EDGES = (FRAME_BIN_STARTS - 0.5) / FRAME_RATE                        # in seconds


def wide_edges(save_label, records):
    """Bin edges shared by every acquisition of one scatter figure."""
    if save_label in FRAME_BINNED_LABELS:
        return FRAME_BIN_EDGES
    if is_velocity_axis(records[0]['x_label']):
        return VELOCITY_EDGES
    x_log = records[0]['x_log']
    pooled = np.concatenate([r['raw_x'] for r in records])
    pooled = pooled[np.isfinite(pooled) & ((pooled > 0) if x_log else True)]
    space = np.geomspace if x_log else np.linspace
    return space(pooled.min(), pooled.max(), WIDE_BINS_OTHER + 1)


def wide_bin_average(record, edges):
    """Plain event mean and SE of y in each wide bin (bins with < 2 events dropped)."""
    x = np.asarray(record['raw_x'], dtype=float)
    y = np.asarray(record['raw_y'], dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if record['x_log']:
        ok &= x > 0
    if record['y_log']:
        ok &= y > 0
    x, y = x[ok], y[ok]
    out_x, out_y, out_se = [], [], []
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (x >= lo) & ((x <= hi) if k == len(edges) - 2 else (x < hi))
        if m.sum() < 2:
            continue
        out_x.append(np.sqrt(lo * hi) if record['x_log'] else 0.5 * (lo + hi))
        out_y.append(np.mean(y[m]))
        out_se.append(np.std(y[m], ddof=1) / np.sqrt(m.sum()))
    out_x, out_y, out_se = (np.asarray(v, dtype=float) for v in (out_x, out_y, out_se))
    return out_x, out_y, format_yerr(out_y, out_se, record['y_log'])


# Collect every saved scatter, grouped by save_label, tagged with the acquisition
# U10 (stored inside the scatter .mat itself, unlike the CDF/PDF assemblies which
# read U10 from a neighbouring At_cb.mat).
records_by_label = {}
for save_label in SCATTER_LABELS:
    x_log_fb, y_log_fb = AXIS_LOG_FALLBACK.get(save_label, (False, False))
    for mat_path in glob.glob(os.path.join(base_dir, '**', save_label + '.mat'), recursive=True):
        acq_dir = os.path.dirname(mat_path)
        try:
            mat = sio.loadmat(mat_path, squeeze_me=True)
        except Exception as exc:
            print(f"Error loading {mat_path}: {exc}")
            continue

        # We only assemble the binned average; skip scatters saved without one
        # (e.g. hist_mode=None or if_fit-only plots reusing the same save_label).
        if 'line_x' not in mat or 'line_y' not in mat or 'x' not in mat or 'y' not in mat:
            continue

        x_log = bool(np.ravel(mat['x_log'])[0]) if 'x_log' in mat else x_log_fb
        y_log = bool(np.ravel(mat['y_log'])[0]) if 'y_log' in mat else y_log_fb

        raw_x = np.atleast_1d(np.asarray(mat['x'], dtype=float)).ravel()
        raw_y = np.atleast_1d(np.asarray(mat['y'], dtype=float)).ravel()

        records_by_label.setdefault(save_label, []).append({
            'path': acq_dir,
            'u10': float(mat['U10']) if 'U10' in mat else np.nan,
            'raw_x': raw_x,
            'raw_y': raw_y,
            'x_label': str(mat.get('x_label', '')),
            'y_label': str(mat.get('y_label', '')),
            'x_log': x_log,
            'y_log': y_log,
        })

if not records_by_label:
    raise RuntimeError(f"No scatter .mat files with a binned-average line found under {base_dir} "
                       f"for labels {SCATTER_LABELS}.")

# Shared U10 colour scale across all assembly figures.
all_u10 = [r['u10'] for recs in records_by_label.values() for r in recs
           if not np.isnan(r['u10'])]
norm_u10 = mcolors.Normalize(vmin=min(all_u10), vmax=max(all_u10)) if all_u10 else None
cmap = cm.jet

# Panels (b, d) share the full plotted range, including their error bars and
# shape-factor reference lines. Derive it before either figure is exported.
shape_bounds = [-0.33, 0.0]
for label in ('cltauC', 'Ta0cltau_l'):
    label_records = records_by_label.get(label, [])
    for record in label_records:
        _, means, errors = wide_bin_average(record, wide_edges(label, label_records))
        errors = np.asarray(errors)
        lower, upper = errors if errors.ndim == 2 else (errors, errors)
        for values in (means, means - lower, means + upper):
            shape_bounds.extend(values[np.isfinite(values)])
shape_low, shape_high = min(shape_bounds), max(shape_bounds)
shape_span = shape_high - shape_low
for label in ('cltauC', 'Ta0cltau_l'):
    Y_LIM[label] = (shape_low - 0.08 * shape_span,
                    shape_high + 0.12 * shape_span)

for save_label, records in records_by_label.items():
    records.sort(key=lambda d: (np.isnan(d['u10']), d['u10']))
    meta = records[0]

    fig, ax = plt.subplots(figsize=PAPER_FIGSIZE)
    edges = wide_edges(save_label, records)
    for r in records:
        if norm_u10 is not None and not np.isnan(r['u10']):
            color = cmap(norm_u10(r['u10']))
        else:
            color = 'gray'
        plot_x, plot_y, plot_yerr = wide_bin_average(r, edges)
        ax.plot(
            plot_x, plot_y, color=color, linewidth=PAPER_LINEWIDTH,
            alpha=PAPER_LINE_ALPHA, zorder=2
        )
        if np.any(np.isfinite(plot_yerr)):
            ax.errorbar(plot_x, plot_y, yerr=plot_yerr, fmt='none',
                        ecolor=color, elinewidth=PAPER_ERROR_LINEWIDTH,
                        capsize=PAPER_ERROR_CAPSIZE,
                        capthick=PAPER_ERROR_LINEWIDTH, alpha=0.78,
                        zorder=1)
        ax.scatter(
            plot_x, plot_y, color=color, marker='s', s=PAPER_MARKER_SIZE,
            alpha=PAPER_MARKER_ALPHA, edgecolors=color, linewidths=1.0,
            zorder=3
        )

    if norm_u10 is not None:
        cbar = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm_u10), ax=ax)
        cbar.set_label(r'$U_{10}$ [m/s]', fontsize=PAPER_COLORBAR_LABELSIZE)
        cbar.ax.tick_params(
            labelsize=PAPER_COLORBAR_TICKSIZE, length=7,
            width=PAPER_MAJOR_TICK_WIDTH, direction='in'
        )
        cbar.outline.set_linewidth(PAPER_SPINE_WIDTH)

    if save_label == 'cltauCov':
        x_label = r'$\widetilde{\sigma}_{L\tau}$'
    elif 'velocity' in str(meta['x_label']).lower():
        x_label = r'$c$ (m/s)'
    else:
        x_label = meta['x_label']
    ax.set_xlabel(x_label, fontsize=PAPER_LABEL_FONTSIZE)
    if save_label == 'Ta0cltau_l':
        y_label = r'$\mathcal{C}_{L\tau}$'
    elif save_label == 'cltauR':
        y_label = r'$R=\widetilde{\sigma}_{L\tau}-\mathcal{C}_{L\tau}$'
    else:
        y_label = meta['y_label']
    ax.set_ylabel(y_label, fontsize=PAPER_LABEL_FONTSIZE)
    # Velocity should be displayed on a linear axis even when older .mat files
    # persist x_log/y_log=True (BetaC, cltauC, CT, and future velocity plots).
    if meta['x_log'] and not is_velocity_axis(meta['x_label']):
        ax.set_xscale('log')
        style_decimal_log_axis(ax.xaxis)
        if save_label in LOG_X_SUBS:
            # wide log axes where the 1-2-5 labels of style_decimal_log_axis overlap
            ax.xaxis.set_major_locator(ticker.LogLocator(base=10.0, subs=LOG_X_SUBS[save_label], numticks=100))
            ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    compact_y_label = ''.join(str(y_label).split()).lower()
    shape_factor_y = save_label != 'cltauR' and (
        'shapefactor' in compact_y_label
        or 'shape_factor' in compact_y_label
        or r'\mathcal{c}_{l\tau}' in compact_y_label)
    if (meta['y_log'] and not is_velocity_axis(meta['y_label'])
            and not shape_factor_y and save_label not in MATCHED_LINEAR_Y):
        ax.set_yscale('log')
        style_decimal_log_axis(ax.yaxis)

    if shape_factor_y:
        ax.set_yscale('linear')
        low, high = sorted(ax.get_ylim())
        span = max(high, 0.0) - min(low, -0.33)
        # Keep both reference lines and their labels inside the visible range.
        ax.set_ylim(min(low, -0.33 - 0.08 * span),
                    max(high, 0.0 + 0.12 * span))
        # three distinct line styles: long dash (L ~ t), dotted (L const),
        # dash-dot (the 1:1 line of cltauCov below)
        for value, equation, linestyle, width in (
            (-0.33, r'$L(t) \propto t$', (0, (9, 4)), 2.0),
            (0.0, r'$L(t) = \mathrm{const}$', (0, (1, 2.5)), 2.6),
        ):
            ax.axhline(value, color='0.2', linewidth=width,
                       linestyle=linestyle, zorder=4, label='_nolegend_')
            ax.annotate(
                equation, xy=(0.97, value), xycoords=ax.get_yaxis_transform(),
                xytext=(0, 7), textcoords='offset points',
                ha='right', va='bottom', fontsize=PAPER_LEGEND_FONTSIZE,
                color='0.15',
                bbox=dict(facecolor='white', edgecolor='none', alpha=0.9, pad=2),
                zorder=6,
            )

    if save_label == 'cltauCov':
        # Dimensionless quantities on both axes: draw the equality reference
        # only across their shared visible range, without changing the limits.
        x_limits = ax.get_xlim()
        y_limits = ax.get_ylim()
        equality_min = max(x_limits[0], y_limits[0])
        equality_max = min(x_limits[1], y_limits[1])
        if equality_min < equality_max:
            ax.plot(
                [equality_min, equality_max],
                [equality_min, equality_max],
                color='black', linewidth=2.2, linestyle=(0, (8, 3, 1.5, 3)),
                alpha=0.85, zorder=1
            )
            ax.set_xlim(x_limits)
            ax.set_ylim(y_limits)
            equality_point = equality_min + 0.75 * (equality_max - equality_min)
            ax.annotate(
                '1:1 line', xy=(equality_point, equality_point),
                xytext=(-60, 45), textcoords='offset points',
                fontsize=PAPER_LEGEND_FONTSIZE, color='black',
                ha='right', va='bottom',
                arrowprops=dict(arrowstyle='->', color='black', lw=1.6,
                                shrinkA=5, shrinkB=0),
                zorder=6
            )

    if save_label == 'cltauR':
        # R = 0 is where the shape factor C_Ltau equals sigma_Ltau exactly
        ax.axhline(0.0, color='0.2', linewidth=2.0, linestyle=(0, (6, 3)),
                   zorder=4, label='_nolegend_')

    if save_label in Y_LIM:
        if save_label in MATCHED_LINEAR_Y:
            ax.set_yscale('linear')
        ax.set_ylim(*Y_LIM[save_label])

    ax.grid(True, which='both', linestyle='--', linewidth=0.8, alpha=0.5)
    apply_paper_axis_style(ax)
    if save_label in PAPER_PANELS:
        panel_label(ax, PAPER_PANELS[save_label])
    fig.tight_layout()

    output_path = os.path.join(base_dir, f'scatter_assembly_{save_label}.png')
    fig.savefig(output_path, dpi=600, bbox_inches='tight')
    if shape_factor_y or save_label in MATCHED_LINEAR_Y:
        fig.savefig(os.path.splitext(output_path)[0] + '.pdf', bbox_inches='tight')
    plt.close(fig)
    print(f"Saved assembly of {len(records)} binned-average lines to {output_path}")
