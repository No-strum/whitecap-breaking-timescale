"""Figure 7: integrated closure. For each acquisition, the whitecap coverage
predicted from Lambda(c) with a timescale tau*(c), int tau* Lambda c dc, divided by
the measured growth-phase coverage int W_g dc, against the measured coverage.
(a) this paper's timescale <tau_L>_L and its approximations v2-v4; (b) the
Kleiss et al. (2010) and Romero (2019) timescales.

Data (data/):
    Figure07_integrals.csv  per acquisition: Wg_integral (int W_g dc) and
                            model_integral_<timescale> (int tau* Lambda c dc)
    acquisitions.csv        U10 of each acquisition (colour)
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

acq = pd.read_csv(os.path.join(DATA, 'acquisitions.csv'))
d = pd.read_csv(os.path.join(DATA, 'Figure07_integrals.csv')).merge(acq, on='acquisition')
d = d.sort_values('U10_m_s').reset_index(drop=True)
norm = mcolors.Normalize(vmin=acq.U10_m_s.min(), vmax=acq.U10_m_s.max())
cmap = cm.jet

V = r'\left\langle \bar{\tau}_L\right\rangle_L'
SETS = {
    '(a)': [('tauLL', dict(marker='o', linewidth=1.5, zorder=7), rf'$\tau^*(c) = {V}$'),
            ('v2', dict(marker='D', linewidth=1.5, zorder=5), rf'$\tau^*(c)={V}\vert_{{v2}}$'),
            ('v3', dict(marker='v', linewidth=1.5, zorder=5), rf'$\tau^*(c)={V}\vert_{{v3}}$'),
            ('v4', dict(marker='*', linewidth=1.0, zorder=5), rf'$\tau^*(c)={V}\vert_{{v4}}$')],
    '(b)': [('Kleiss', dict(marker='s', linewidth=1.5, zorder=5),
             r'$\tau^*(c) = \left\langle \frac{t_{A_0}}{2} \right\rangle(c)$'),
            ('Romero', dict(marker='^', linewidth=1.5, zorder=5), r'$\tau^*(c) = \gamma\,2\pi c/g$')],
}

wg = d.Wg_integral.values
ratios = np.concatenate([d['model_integral_' + k].values / wg for s in SETS.values() for k, _, _ in s])
ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
ylim = (min(0.5, 0.8 * ratios.min()), max(5.0, 1.2 * ratios.max()))
xlim = (0.8 * wg.min(), 1.25 * wg.max())


def panel_label(ax, text):
    ax.annotate(text, xy=(0, 1), xycoords='axes fraction', xytext=(10, -8), textcoords='offset points',
                ha='left', va='top', fontsize=30, fontweight='bold', zorder=10)


fig, axes = plt.subplots(1, 2, figsize=(24, 9))
for ax, (letter, entries) in zip(axes, SETS.items()):
    for i, u10 in enumerate(d.U10_m_s):
        for key, style, _ in entries:
            ax.scatter(wg[i], d['model_integral_' + key][i] / wg[i], color=cmap(norm(u10)),
                       s=420 if style['marker'] == '*' else 300, edgecolors='k', **style)
    for _, style, label in entries:
        ax.scatter([], [], color='white', edgecolors='k', label=label,
                   s=420 if style['marker'] == '*' else 300, **style)
    ax.axhline(1, linestyle='--', color='black', linewidth=3, zorder=1)
    ax.annotate('ratio = 1', xy=(0.08, 1), xycoords=ax.get_yaxis_transform(), xytext=(0, 8),
                textcoords='offset points', ha='left', va='bottom', fontsize=21, color='black', zorder=6)
    cbar = fig.colorbar(cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax)
    cbar.set_label('U10 [m/s]', fontsize=24)
    cbar.ax.tick_params(labelsize=20)
    ax.set_xlabel(r'$\int W_g(c)\Delta c$ [-]', fontsize=28)
    ax.set_ylabel(r'$\int \tau^*(c) \Lambda(c) c \Delta c \,/ \int W_g(c)\Delta c$ [-]', fontsize=28)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%g'))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_ylim(ylim)
    ax.set_xlim(xlim)
    ax.grid(True, which='both', linestyle='--', alpha=0.5)
    ax.tick_params(axis='both', labelsize=20)
    ax.legend(loc='upper right', fontsize=21, frameon=False, handlelength=1.4, handletextpad=0.6,
              borderaxespad=0.6, labelspacing=0.7, markerscale=1.6, scatterpoints=1)
    panel_label(ax, letter)
fig.tight_layout(w_pad=4)

os.makedirs(OUT, exist_ok=True)
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(OUT, f'Figure07.{ext}'), dpi=300, bbox_inches='tight')
print('saved figures/Figure07.pdf')
