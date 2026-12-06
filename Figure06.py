"""Figure 6: bin-averaged flocculence factor beta_bar (a, c) and shape factor
C_Ltau (b, d) against breaking speed c (a, b) and breaking duration t_A0 (c, d).

Data (data/):
    Figure06_parameter_bins.csv  per panel and acquisition: bin centre x, mean of the
                                 whitecaps in the bin and its standard error (lower and
                                 upper bar); c bins are 0.6 m/s wide, t_A0 bins are
                                 whole numbers of 12 Hz frames
    acquisitions.csv             U10 of each acquisition (colour)
"""
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
OUT = os.path.join(HERE, 'figures')

acq = pd.read_csv(os.path.join(DATA, 'acquisitions.csv')).sort_values('U10_m_s')
bins = pd.read_csv(os.path.join(DATA, 'Figure06_parameter_bins.csv'))
norm = mcolors.Normalize(vmin=acq.U10_m_s.min(), vmax=acq.U10_m_s.max())
cmap = cm.jet

# panel: (x label, y label, log x, shape-factor panel)
PANELS = {'a': (r'$c$ (m/s)', r'$\bar{\beta}$', False, False),
          'b': (r'$c$ (m/s)', r'$\mathcal{C}_{L\tau}$', False, True),
          'c': (r'$t_{A_0}$ [s]', r'$\bar{\beta}$', True, False),
          'd': (r'$t_{A_0}$ [s]', r'$\mathcal{C}_{L\tau}$', True, True)}

# panels b and d share one y range covering every mean, its error bar and both reference lines
shape = bins[bins.panel.isin(['b', 'd'])]
values = np.r_[shape['mean'], shape['mean'] - shape.err_lower, shape['mean'] + shape.err_upper, -0.33, 0.0]
shape_low, shape_high = np.nanmin(values), np.nanmax(values)
shape_span = shape_high - shape_low
SHAPE_YLIM = (shape_low - 0.08 * shape_span, shape_high + 0.12 * shape_span)


def panel_label(ax, text):
    ax.annotate(text, xy=(0, 1), xycoords='axes fraction', xytext=(10, -8), textcoords='offset points',
                ha='left', va='top', fontsize=30, fontweight='bold', zorder=10)


def decimal_log_axis(axis):
    """Log axis with at least four plain-decimal labels."""
    low, high = sorted(axis.axes.get_xlim() if axis.axis_name == 'x' else axis.axes.get_ylim())
    options = ((1.0,), (1.0, 2.0, 5.0), (1.0, 2.0, 3.0, 5.0), (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0))
    locator, subs = None, options[-1]
    for cand in options:
        loc = ticker.LogLocator(base=10.0, subs=cand, numticks=100)
        t = np.asarray(loc.tick_values(low, high), float)
        if np.count_nonzero((t >= low) & (t <= high)) >= 4:
            locator, subs = loc, cand
            break
    if locator is None:
        locator = ticker.FixedLocator(np.geomspace(low, high, 4))
    axis.set_major_locator(locator)
    axis.set_major_formatter(ticker.FuncFormatter(
        lambda v, p: np.format_float_positional(v, precision=4, unique=False, fractional=False, trim='-')
        if np.isfinite(v) and v > 0 else ''))
    axis.set_minor_locator(ticker.LogLocator(
        base=10.0, subs=tuple(float(v) for v in range(2, 10) if not any(np.isclose(v, m) for m in subs)),
        numticks=100))
    axis.set_minor_formatter(ticker.NullFormatter())


def paper_axis_style(ax):
    for axis in (ax.xaxis, ax.yaxis):
        if axis.get_scale() == 'linear':
            axis.set_major_locator(ticker.MaxNLocator(nbins=6, min_n_ticks=4))
            axis.set_minor_locator(ticker.AutoMinorLocator(2))
    for spine in ax.spines.values():
        spine.set_linewidth(1.8)
    ax.tick_params(axis='both', which='major', labelsize=24, length=8, width=1.8,
                   direction='in', top=True, right=True)
    ax.tick_params(axis='both', which='minor', length=5, width=1.3, direction='in', top=True, right=True)


fig, axes = plt.subplots(2, 2, figsize=(24, 18))
for ax, (letter, (xlabel, ylabel, log_x, shape_panel)) in zip(axes.flat, PANELS.items()):
    d = bins[bins.panel == letter]
    for name, u10 in zip(acq.acquisition, acq.U10_m_s):
        a = d[d.acquisition == name]
        color = cmap(norm(u10))
        ax.plot(a.x, a['mean'], color=color, linewidth=4.0, alpha=0.6, zorder=2)
        ax.errorbar(a.x, a['mean'], yerr=[a.err_lower, a.err_upper], fmt='none', ecolor=color,
                    elinewidth=2.0, capsize=5, capthick=2.0, alpha=0.78, zorder=1)
        ax.scatter(a.x, a['mean'], color=color, marker='s', s=60, alpha=0.9, edgecolors=color,
                   linewidths=1.0, zorder=3)
    cbar = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax)
    cbar.set_label(r'$U_{10}$ [m/s]', fontsize=28)
    cbar.ax.tick_params(labelsize=24, length=7, width=1.8, direction='in')
    cbar.outline.set_linewidth(1.8)
    ax.set_xlabel(xlabel, fontsize=32)
    ax.set_ylabel(ylabel, fontsize=32)
    if log_x:
        ax.set_xscale('log')
        decimal_log_axis(ax.xaxis)
    if shape_panel:
        for value, text, ls, lw in ((-0.33, r'$L(t) \propto t$', (0, (9, 4)), 2.0),
                                    (0.0, r'$L(t) = \mathrm{const}$', (0, (1, 2.5)), 2.6)):
            ax.axhline(value, color='0.2', linewidth=lw, linestyle=ls, zorder=4)
            ax.annotate(text, xy=(0.97, value), xycoords=ax.get_yaxis_transform(), xytext=(0, 7),
                        textcoords='offset points', ha='right', va='bottom', fontsize=26, color='0.15',
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.9, pad=2), zorder=6)
        ax.set_ylim(*SHAPE_YLIM)
    else:
        ax.set_ylim(0, 1)
    ax.grid(True, which='both', linestyle='--', linewidth=0.8, alpha=0.5)
    paper_axis_style(ax)
    panel_label(ax, f'({letter})')
fig.tight_layout(w_pad=4, h_pad=3)

os.makedirs(OUT, exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'Figure06.{ext}'), dpi=300, bbox_inches='tight')
print('saved figures/Figure06.pdf')
