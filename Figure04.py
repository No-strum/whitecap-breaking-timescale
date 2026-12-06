"""Figure 4: (a) the shape factor C_Ltau against the dimensionless covariance
sigma_Ltau, and (b) the bracket 1 + sigma_(tau_L)(L t_A0) against breaking speed c.

Data (data/):
    Figure04a_shape_factor_vs_sigma.csv  per acquisition, mean C_Ltau of the whitecaps in
                                         each sigma_Ltau bin and its standard error
    Figure04b_covariance_ratio.csv       per acquisition and 0.6 m/s speed bin, 1 + sigma and
                                         the bootstrap standard deviation of its log10
    acquisitions.csv                     U10 of each acquisition (colour)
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
norm = mcolors.Normalize(vmin=acq.U10_m_s.min(), vmax=acq.U10_m_s.max())
cmap = cm.jet


def panel_label(ax, text):
    ax.annotate(text, xy=(0, 1), xycoords='axes fraction', xytext=(10, -8), textcoords='offset points',
                ha='left', va='top', fontsize=30, fontweight='bold', zorder=10)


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


def colorbar(fig, ax):
    cbar = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax)
    cbar.set_label(r'$U_{10}$ [m/s]', fontsize=28)
    cbar.ax.tick_params(labelsize=24, length=7, width=1.8, direction='in')
    cbar.outline.set_linewidth(1.8)


fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(24, 9))

# (a) bin averages of C_Ltau against sigma_Ltau, +- 1 SE
d = pd.read_csv(os.path.join(DATA, 'Figure04a_shape_factor_vs_sigma.csv'))
for name, u10 in zip(acq.acquisition, acq.U10_m_s):
    a = d[d.acquisition == name]
    color = cmap(norm(u10))
    ax_a.plot(a.x, a['mean'], color=color, linewidth=4.0, alpha=0.6, zorder=2)
    ax_a.errorbar(a.x, a['mean'], yerr=[a.err_lower, a.err_upper], fmt='none', ecolor=color,
                  elinewidth=2.0, capsize=5, capthick=2.0, alpha=0.78, zorder=1)
    ax_a.scatter(a.x, a['mean'], color=color, marker='s', s=60, alpha=0.9, edgecolors=color,
                 linewidths=1.0, zorder=3)
colorbar(fig, ax_a)
ax_a.set_xlabel(r'$\widetilde{\sigma}_{L\tau}$', fontsize=32)
ax_a.set_ylabel(r'$\mathcal{C}_{L\tau}$', fontsize=32)
low, high = sorted(ax_a.get_ylim())
span = max(high, 0.0) - min(low, -0.33)
ax_a.set_ylim(min(low, -0.33 - 0.08 * span), max(high, 0.0 + 0.12 * span))
# the two limiting shapes: L growing linearly in time, and constant L
for value, text, ls, lw in ((-0.33, r'$L(t) \propto t$', (0, (9, 4)), 2.0),
                            (0.0, r'$L(t) = \mathrm{const}$', (0, (1, 2.5)), 2.6)):
    ax_a.axhline(value, color='0.2', linewidth=lw, linestyle=ls, zorder=4)
    ax_a.annotate(text, xy=(0.97, value), xycoords=ax_a.get_yaxis_transform(), xytext=(0, 7),
                  textcoords='offset points', ha='right', va='bottom', fontsize=26, color='0.15',
                  bbox=dict(facecolor='white', edgecolor='none', alpha=0.9, pad=2), zorder=6)
xl, yl = ax_a.get_xlim(), ax_a.get_ylim()
lo, hi = max(xl[0], yl[0]), min(xl[1], yl[1])
ax_a.plot([lo, hi], [lo, hi], color='black', linewidth=2.2, linestyle=(0, (8, 3, 1.5, 3)), alpha=0.85, zorder=1)
ax_a.set_xlim(xl)
ax_a.set_ylim(yl)
p = lo + 0.75 * (hi - lo)
ax_a.annotate('1:1 line', xy=(p, p), xytext=(-60, 45), textcoords='offset points', fontsize=26,
              color='black', ha='right', va='bottom',
              arrowprops=dict(arrowstyle='->', color='black', lw=1.6, shrinkA=5, shrinkB=0), zorder=6)
ax_a.grid(True, which='both', linestyle='--', linewidth=0.8, alpha=0.5)
paper_axis_style(ax_a)
panel_label(ax_a, '(a)')

# (b) 1 + sigma per speed bin, error bars = x/÷ 10^(bootstrap SD of log10)
d = pd.read_csv(os.path.join(DATA, 'Figure04b_covariance_ratio.csv'))
for name, u10 in zip(acq.acquisition, acq.U10_m_s):
    a = d[d.acquisition == name]
    color = cmap(norm(u10))
    y, s = a.one_plus_sigma.values, a.log10_se.values
    ax_b.plot(a.c_m_s, y, color=color, lw=4, alpha=0.6, zorder=2)
    ax_b.errorbar(a.c_m_s, y, yerr=[y * (1 - 10 ** -s), y * (10 ** s - 1)], fmt='none', ecolor=color,
                  elinewidth=2, capsize=5, capthick=2, alpha=0.8, zorder=3)
    ax_b.scatter(a.c_m_s, y, color=color, marker='s', s=60, alpha=0.9, edgecolors=color, linewidths=1.0, zorder=4)
ax_b.axhline(1, color='black', linestyle='--', linewidth=2, zorder=1)
ax_b.set_yscale('log')
ax_b.set_yticks([v for v in (0.5, 1, 2, 5, 10, 20) if 0.8 <= v <= 1.3 * max(d.one_plus_sigma.max(), 1)])
ax_b.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, p: f'{v:g}'))
ax_b.yaxis.set_minor_formatter(ticker.NullFormatter())
ax_b.set_ylabel(r'$1+\widetilde{\sigma}_{(\bar{\tau}_L)(\bar{L}t_{A_0})}(c)$', fontsize=32)
colorbar(fig, ax_b)
ax_b.set_xlim(0, 10)
ax_b.set_xlabel(r'$c$ (m/s)', fontsize=32)
ax_b.grid(True, which='both', ls='--', lw=0.8, alpha=0.5)
for sp in ax_b.spines.values():
    sp.set_linewidth(1.8)
ax_b.tick_params(axis='both', which='major', labelsize=24, length=8, width=1.8, direction='in', top=True, right=True)
ax_b.tick_params(axis='both', which='minor', length=5, width=1.3, direction='in', top=True, right=True)
panel_label(ax_b, '(b)')

fig.tight_layout(w_pad=4)
os.makedirs(OUT, exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'Figure04.{ext}'), dpi=300, bbox_inches='tight')
print('saved figures/Figure04.pdf')
