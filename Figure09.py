"""Figure 9: (a) mean breaking duration <t_A0>(c) and (b) the timescale
<tau_L>_L(c) against breaking speed c, one curve per acquisition, +- 1 SE, with
the linear-dispersion scaling gamma 2 pi c / g (gamma = 0.224) for reference.

Data (data/):
    Figure09_timescales.csv  per quantity, acquisition and 0.6 m/s speed bin: the mean
                             (plain for t_A0, crest-length weighted for tau_L) and its SE
    acquisitions.csv         U10 of each acquisition (colour)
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
ts = pd.read_csv(os.path.join(DATA, 'Figure09_timescales.csv'))
norm = mcolors.Normalize(vmin=acq.U10_m_s.min(), vmax=acq.U10_m_s.max())
cmap = cm.jet
GAMMA = 0.56 * 0.4          # reference line only
x_ref = np.linspace(0.01, 10, 200)

PANELS = [('(a)', 'tA0', r'$\left\langle t_{A_0} \right\rangle(c)$ [s]'),
          ('(b)', 'tauLL', r'$\left\langle \bar{\tau}_L\right\rangle_L(c)[s]$')]


def panel_label(ax, text):
    ax.annotate(text, xy=(0, 1), xycoords='axes fraction', xytext=(10, -8), textcoords='offset points',
                ha='left', va='top', fontsize=30, fontweight='bold', zorder=10)


fig, axes = plt.subplots(1, 2, figsize=(24, 9))
for ax, (letter, quantity, ylabel) in zip(axes, PANELS):
    d = ts[ts.quantity == quantity]
    for name, u10 in zip(acq.acquisition, acq.U10_m_s):
        a = d[d.acquisition == name]
        color = cmap(norm(u10))
        x, m, se = a.c_m_s.values, a.mean_s.values, a.se_s.values
        ax.plot(x, m, color=color, linewidth=4, alpha=0.6, zorder=2)
        ax.scatter(x, m, color=color, marker='s', s=60, alpha=0.9, edgecolors=color, linewidths=1, zorder=3)
        lower = np.divide(m * se, m + se, out=np.zeros_like(se), where=(m + se) > 0)
        ax.errorbar(x, m, yerr=np.vstack([lower, se]), fmt='none', ecolor=color, elinewidth=2,
                    capsize=5, capthick=2, alpha=0.78, zorder=1)
    cbar = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax)
    ax.plot(x_ref, GAMMA * 2 * np.pi / 9.81 * x_ref, linestyle='--', color='black', linewidth=2,
            label=r'$\gamma \frac{ c 2\pi }{g}$')
    ax.set_ylim(0.04, 2)
    ax.set_xlim(0, 10)
    ax.set_xlabel(r'$c$ (m/s)', fontsize=32)
    ax.set_ylabel(ylabel, fontsize=32)
    ax.set_yscale('log')
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=6, min_n_ticks=4))
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(2))
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    ax.yaxis.set_minor_locator(ticker.LogLocator(base=10, subs=(3, 4, 6, 7, 8, 9)))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    for spine in ax.spines.values():
        spine.set_linewidth(1.8)
    ax.tick_params(axis='both', which='major', labelsize=24, length=8, width=1.8, direction='in',
                   top=True, right=True)
    ax.tick_params(axis='both', which='minor', length=5, width=1.3, direction='in', top=True, right=True)
    ax.grid(True, which='both', linestyle='--', linewidth=0.8, alpha=0.5)
    cbar.set_label(r'$U_{10}$ [m/s]', fontsize=28)
    cbar.ax.tick_params(labelsize=24, length=7, width=1.8, direction='in')
    cbar.outline.set_linewidth(1.8)
    ax.legend(loc='best', fontsize=34, handlelength=2.8, borderpad=0.6, labelspacing=0.5)
    panel_label(ax, letter)
fig.tight_layout(w_pad=4)

os.makedirs(OUT, exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'Figure09.{ext}'), dpi=300, bbox_inches='tight')
print('saved figures/Figure09.pdf')
